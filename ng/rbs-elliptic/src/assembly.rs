//! Residual / Jacobian assembly over the grid — the SAN-62 port of
//! `src/rhs.c` (residual sweep) and `src/csr.c` + `src/csr_grid_fill.c` +
//! `src/csr_symmetry.c` + `src/csr_robin.c` + `src/csr_exp_decay.c` +
//! `src/csr_omega_constraint.c` (Jacobian pattern and values).
//!
//! # Residual (`src/rhs.c`)
//!
//! The driver's `rescale = -1` multiplies every row. The sweep is:
//!
//! * physical derivative grids for all six fields (`ex_diff1r/2r`,
//!   `ex_diff1z/2z` at the configured order, all parities `EVEN`);
//! * the regularization auxiliaries at `order + 2` (6th order for the
//!   4th-order slice): `u6 = alpha * Dr(log alpha) / r`,
//!   `u7 = 2H * Dr(log h) / r`, then their radial derivatives — the
//!   `REGULARIZATION_AUXILIARIES` block of `src/rhs.c`;
//! * `rhs_vars` at every non-ghost point short of the outer boundary
//!   (including the semi-onesided `cs`/`sc`/`ss` positions, exactly like
//!   the C interior loop `i < NrTotal - 1`, `j < NzTotal - 1`);
//! * `rhs_bdry` Robin/decay rows on the outer boundary (top row, right
//!   column, and the corner);
//! * the omega row `f[w_idx] = 0` (the eigenvalue normalization).
//!
//! # Jacobian (`src/csr*.c`)
//!
//! The pattern is position-classified once per solve and reused; only the
//! values are refreshed per Newton iteration, mirroring the C's
//! `csr_allocate` once + `csr_gen_jacobian` per iterate. Row order is the
//! C fill order: field-major, then row-major within each field, which
//! reproduces the oracle's `ia`/`ja` exactly (verified against the
//! `nnz_jacobian` counting formulas of `src/csr.c`).
//!
//! Interior-family rows call
//! [`crate::generated::kernels::jacobian_physical`] with the physical jets
//! and scatter per emitted stencil point the transpose of the physical-jet
//! chain rule (the `_emit_csr` rule of `tools/generate_kernels.py`, with
//! the physical weights of `rbs_core::stencil::Stencils`), plus the omega
//! column `dw/dxi * dF/dw`. The lambda rows add the exact derivative of
//! the `order + 2` regularization chain (NR-24, see
//! [`RegularizationChain`]), so J is the derivative of F in every row; the
//! C folds that chain at order `p` instead, so J differs from the C oracle
//! in the lambda rows only. Boundary rows are the direct
//! Robin/decay formulas of `src/csr_robin.c` / `src/csr_exp_decay.c`; ghost
//! rows are the symmetry conditions of `src/csr_symmetry.c`; the closing
//! row is the omega constraint of `src/csr_omega_constraint.c`.

use std::collections::{BTreeMap, BTreeSet};

use rbs_core::derivative::{mirror, DerivativeError, Derivatives, Direction, JetComponent, Jets};
use rbs_core::field::{Field, FieldError, FieldSet, Parities, Parity};
use rbs_core::mesh::{Axis, Grid2d, GridError, Map as CoreMap};
use rbs_core::stencil::{Derivative, Order, Stencil1d, StencilError, Stencils};
use rbs_linalg::CsrMatrix;

use crate::generated::kernels::{
    jacobian_aux_physical, jacobian_physical, residual_boundary, residual_physical, BoundaryPoint,
    JetPoint, AUX_COLS, AUX_STRUCTURE, GNUM, JACOBIAN_STRUCTURE, JAC_COLS,
};

/// The C driver's residual sign convention (`rescale = -1` from
/// `src/main.c`).
pub const DRIVER_RESCALE: f64 = -1.0;

/// One regularization auxiliary of the lambda equation:
/// `aux = factor * exp(exponent * L) * d_rho(L) / rho` for the source
/// field `L`, whose `order + 2` radial derivative the residual kernel
/// takes as `Dr_u6` / `Dr_u7` (the `REGULARIZATION_AUXILIARIES` block of
/// `src/rhs.c`).
#[derive(Debug, Clone, Copy)]
struct Auxiliary {
    /// The source field `L` (a log-field).
    field: Field,
    /// The constant factor in front.
    factor: f64,
    /// The exponent of `exp(exponent * L)`.
    exponent: f64,
}

/// The two auxiliaries, in the kernels' `aux` order: `u6 = alpha *
/// Dr(log alpha) / r` and `u7 = 2 H * Dr(log h) / r` with `H = h^2`.
const AUXILIARIES: [Auxiliary; AUX_COLS] = [
    Auxiliary {
        field: Field::LogAlpha,
        factor: 1.0,
        exponent: 1.0,
    },
    Auxiliary {
        field: Field::LogH,
        factor: 2.0,
        exponent: 2.0,
    },
];

/// The parity of an auxiliary as a grid function: even in both
/// directions (an odd derivative times the odd `1/r`).
const AUX_PARITIES: Parities = Parities {
    rho: Parity::Even,
    z: Parity::Even,
};

/// Compute the regularization auxiliaries of `fields` into `aux` and
/// their radial derivatives into `aux_d_rho` (both field-major,
/// [`AUX_COLS`] grid functions): `order + 2` radial derivatives of the
/// log-fields, rescaled into `Dr(alpha)/r` and `Dr(H)/r`, then
/// differentiated again at `order + 2` (the `REGULARIZATION_AUXILIARIES`
/// block of `src/rhs.c`). Only the real cells of `aux` are written (the
/// C loop covers the ghosts too); the derivative sweeps never read
/// auxiliary ghosts. `scratch` is one grid function of workspace.
///
/// # Errors
///
/// The errors of [`Derivatives::derivative_into`].
fn regularization_auxiliaries(
    derivatives: &Derivatives,
    fields: &FieldSet,
    scratch: &mut [f64],
    aux: &mut [f64],
    aux_d_rho: &mut [f64],
) -> Result<(), AssemblyError> {
    let grid = derivatives.grid();
    let dim = grid.dim();
    let (nr, nz, g) = (grid.nr_total(), grid.nz_total(), grid.ghost());
    let raised = grid.order().accuracy().raised_by(2)?;
    for (a, spec) in AUXILIARIES.iter().enumerate() {
        derivatives.derivative_into(
            Direction::Rho,
            Derivative::First,
            raised,
            spec.field.parities(),
            &fields[spec.field],
            scratch,
        )?;
        let source = &fields[spec.field];
        for i in g..nr {
            let r = grid.rho().coordinate()[i];
            for j in g..nz {
                let idx = grid.idx(i, j);
                // factor * exp(exponent * L) * Dr(L) / r, in the C's
                // association order (bit-identical to it).
                aux[a * dim + idx] =
                    scratch[idx] * spec.factor * (spec.exponent * source[idx]).exp() / r;
            }
        }
    }
    for a in 0..AUX_COLS {
        derivatives.derivative_into(
            Direction::Rho,
            Derivative::First,
            raised,
            AUX_PARITIES,
            &aux[a * dim..(a + 1) * dim],
            &mut aux_d_rho[a * dim..(a + 1) * dim],
        )?;
    }
    Ok(())
}

/// Physical + discretization parameters of one elliptic solve.
#[derive(Debug, Clone, PartialEq)]
pub struct ProblemParams {
    /// Azimuthal number `l` (1..=6 in the oracle campaigns).
    pub l: i64,
    /// Scalar-field mass `m`.
    pub m: f64,
    /// Stored frequency parameter (the eigenvalue unknown actually solved
    /// for; the physical frequency is [`ProblemParams::omega`]).
    pub xi: f64,
    /// Regularization coefficient of the lambda equation (`Q1`; the C
    /// kernels hard-code `#define Q1 1.0`).
    pub q1: f64,
    /// Regularization coefficient (`Q2`; `#define Q2 1.0` in C).
    pub q2: f64,
    /// The omega-constraint row (`src/csr_omega_constraint.c`):
    /// `None` pins the frequency (`fixedOmega`, column `w_idx`);
    /// `Some((i, j))` pins the scalar field at integer grid point
    /// `(i, j)` (`fixedPhi`, column `4*dim + IDX(i, j)`), leaving the
    /// frequency free.
    pub fixed_phi: Option<(usize, usize)>,
}

impl ProblemParams {
    /// The physical frequency `w = omega_calc(xi, m)`.
    #[must_use]
    pub fn omega(&self) -> f64 {
        crate::omega::omega_calc(self.xi, self.m)
    }

    /// The omega-chain-rule factor `dw/dxi` used by the Jacobian's omega
    /// column.
    #[must_use]
    pub fn dw_dxi(&self) -> f64 {
        crate::omega::dw_dxi(self.xi, self.m)
    }
}

/// Everything that can go wrong in the residual and Jacobian assembly.
#[derive(Debug, thiserror::Error)]
pub enum AssemblyError {
    /// A derivative sweep failed.
    #[error(transparent)]
    Derivative(#[from] DerivativeError),
    /// The field set does not match the grid.
    #[error(transparent)]
    Field(#[from] FieldError),
    /// The grid itself is not representable.
    #[error(transparent)]
    Grid(#[from] GridError),
    /// A stencil could not be built.
    #[error(transparent)]
    Stencil(#[from] StencilError),
    /// The assembler currently supports fourth order only.
    #[error("assembly supports order 4 only, got {0}")]
    UnsupportedOrder(Order),
    /// The fixed-phi anchor is not an interior grid point.
    #[error("fixed-phi anchor ({i}, {j}) lies outside the interior grid")]
    FixedPhiOutsideInterior {
        /// Radial index of the anchor.
        i: usize,
        /// Axial index of the anchor.
        j: usize,
    },
    /// The Jacobian's boundary rows support uniform axes only (mapped boundary rows are A5/D11).
    #[error("jacobian boundary rows support uniform axes only")]
    NonUniformBoundary,
    /// The pattern was built for another grid.
    #[error("jacobian pattern was built for grid {pattern:?}, assembler has grid {grid:?}")]
    PatternMismatch {
        /// `(nr_total, nz_total, ghost)` the pattern was built for.
        pattern: (usize, usize, usize),
        /// `(nr_total, nz_total, ghost)` of the assembler's grid.
        grid: (usize, usize, usize),
    },
    /// A flat buffer has the wrong length.
    #[error("{what}: expected {expected} values, got {actual}")]
    Length {
        /// What the buffer was meant to hold.
        what: &'static str,
        /// The length it should have had.
        expected: usize,
        /// The length it actually had.
        actual: usize,
    },
}

/// The residual and Jacobian assembler: [`Derivatives::jets_into`] for the
/// physical jets, the `order + 2` regularization auxiliaries through
/// [`Derivatives::derivative_into`], and the physical residual kernel
/// scaled by the local cell area ([`DRIVER_RESCALE`] times
/// `cell_area * R`, design doc D8).
#[derive(Debug, Clone)]
pub struct Assembler {
    /// The grid the assembler (and its derivative operator) was built for.
    grid: Grid2d,
    /// The physical derivative operator on `grid` (closure accuracy equal
    /// to the grid order, `q = p`, as the C).
    derivatives: Derivatives,
    /// Reusable jet storage filled by each residual evaluation.
    jets: Jets,
    /// The regularization auxiliaries `u6` and `u7`, field-major.
    aux: Vec<f64>,
    /// Radial derivatives of the auxiliaries, field-major.
    aux_d_rho: Vec<f64>,
    /// Scratch grid function for the `order + 2` log-derivative pass.
    scratch: Vec<f64>,
}

impl Assembler {
    /// Build an assembler for `grid`.
    ///
    /// # Errors
    ///
    /// [`AssemblyError::UnsupportedOrder`] unless the grid is fourth
    /// order (the `order + 2` auxiliaries, boundary rows and the C
    /// pattern logic are order-4/C-parity in NR-21), and the errors of
    /// [`Derivatives::new`] otherwise.
    pub fn new(grid: &Grid2d) -> Result<Self, AssemblyError> {
        if grid.order() != Order::Four {
            return Err(AssemblyError::UnsupportedOrder(grid.order()));
        }
        let derivatives = Derivatives::new(grid)?;
        let dim = grid.dim();
        Ok(Self {
            grid: grid.clone(),
            derivatives,
            jets: Jets::new(grid),
            aux: vec![0.0; 2 * dim],
            aux_d_rho: vec![0.0; 2 * dim],
            scratch: vec![0.0; dim],
        })
    }

    /// The grid this assembler was built for.
    #[must_use]
    pub fn grid(&self) -> &Grid2d {
        &self.grid
    }

    /// Gather the jets at flat index `idx` (row `i`) into a
    /// [`JetPoint`] for the physical kernels.
    fn jet_point(&self, idx: usize, i: usize, params: &ProblemParams, w: f64) -> JetPoint {
        let mut u = [0.0; GNUM];
        let mut d_rho = [0.0; GNUM];
        let mut d_z = [0.0; GNUM];
        let mut d_rho_rho = [0.0; GNUM];
        let mut d_zz = [0.0; GNUM];
        for (k, field) in Field::ALL.into_iter().enumerate() {
            u[k] = self.jets[(field, JetComponent::Value)][idx];
            d_rho[k] = self.jets[(field, JetComponent::DRho)][idx];
            d_z[k] = self.jets[(field, JetComponent::DZ)][idx];
            d_rho_rho[k] = self.jets[(field, JetComponent::DRhoRho)][idx];
            d_zz[k] = self.jets[(field, JetComponent::DZZ)][idx];
        }
        JetPoint {
            u,
            d_rho,
            d_z,
            d_rho_rho,
            d_zz,
            rho: self.grid.rho().coordinate()[i],
            l: params.l as f64,
            m: params.m,
            w,
            q1: params.q1,
            q2: params.q2,
        }
    }

    /// Fill `self.aux` and `self.aux_d_rho` from `fields` (see
    /// [`regularization_auxiliaries`]). Uses `self.scratch`.
    fn auxiliaries_into(&mut self, fields: &FieldSet) -> Result<(), AssemblyError> {
        regularization_auxiliaries(
            &self.derivatives,
            fields,
            &mut self.scratch,
            &mut self.aux,
            &mut self.aux_d_rho,
        )
    }

    /// Assemble the residual of `fields` into `f` (field-major, length
    /// `GNUM * dim + 1`, the omega slot last), using the physical jets
    /// on the real cells, the `order + 2` auxiliaries for the lambda
    /// equation, and the Robin/decay boundary rows -- the port of the
    /// C `rhs` sweep.
    ///
    /// # Errors
    ///
    /// [`AssemblyError::Length`] if `f` does not have `GNUM * dim + 1`
    /// values, and the errors of the derivative sweeps otherwise.
    pub fn residual_into(
        &mut self,
        fields: &FieldSet,
        params: &ProblemParams,
        f: &mut [f64],
    ) -> Result<(), AssemblyError> {
        let dim = self.grid.dim();
        let expected = GNUM * dim + 1;
        if f.len() != expected {
            return Err(AssemblyError::Length {
                what: "residual",
                expected,
                actual: f.len(),
            });
        }
        self.derivatives.jets_into(fields, &mut self.jets)?;

        self.auxiliaries_into(fields)?;
        let (nr, nz, g) = (
            self.grid.nr_total(),
            self.grid.nz_total(),
            self.grid.ghost(),
        );

        let w = params.omega();

        // Interior rows: every non-ghost point short of the outer
        // boundary (the ss/cs/sc positions included, like the C sweep).
        for i in g..nr - 1 {
            for j in g..nz - 1 {
                let idx = self.grid.idx(i, j);
                let point = self.jet_point(idx, i, params, w);
                let aux = [self.aux_d_rho[idx], self.aux_d_rho[dim + idx]];
                let rows = residual_physical(&point, aux);
                let cell_area = self.grid.cell_area(i, j);
                for k in 0..GNUM {
                    f[k * dim + idx] = DRIVER_RESCALE * (cell_area * rows[k]);
                }
            }
        }

        // Outer-boundary Robin/decay rows: top row, right column, corner
        // (the C order).
        for i in g..nr - 1 {
            self.boundary_row(params, w, f, i, nz - 1);
        }
        for j in g..nz - 1 {
            self.boundary_row(params, w, f, nr - 1, j);
        }
        self.boundary_row(params, w, f, nr - 1, nz - 1);

        // Omega constraint row: identically zero (its Jacobian row is
        // the normalization condition).
        f[GNUM * dim] = 0.0;
        Ok(())
    }

    /// Allocate and assemble the residual of `fields` (see
    /// [`Assembler::residual_into`]).
    ///
    /// # Errors
    ///
    /// As [`Assembler::residual_into`].
    pub fn residual(
        &mut self,
        fields: &FieldSet,
        params: &ProblemParams,
    ) -> Result<Vec<f64>, AssemblyError> {
        let mut f = vec![0.0; GNUM * self.grid.dim() + 1];
        self.residual_into(fields, params, &mut f)?;
        Ok(f)
    }

    /// Assemble the Jacobian values for `fields` into `vals` (parallel
    /// to `pattern.col_inds`), the port of `csr_gen_jacobian`:
    /// physical jets through [`jacobian_physical`], the transpose
    /// chain rule onto the `Stencils` weights, the exact derivative of
    /// the lambda rows' `order + 2` regularization chain
    /// ([`RegularizationChain`], NR-24: the C folds that chain at order
    /// `p`, so the lambda rows differ from the C oracle by design), and
    /// the C boundary rows.
    /// The Jacobian carries no [`DRIVER_RESCALE`] (the residual does);
    /// the omega column is scaled by `dw/dxi` exactly once. Ghost
    /// columns and Sym rows are kept exactly as the C emits them (owner
    /// decision 2026-12-09); the generic fold only redirects virtual
    /// indices `m < 0`, which only the `order + 2` chain reaches.
    ///
    /// # Errors
    ///
    /// [`AssemblyError::Length`] if `vals` does not have the pattern's
    /// nnz length,
    /// [`AssemblyError::PatternMismatch`] if the pattern was built
    /// for a different grid,
    /// [`AssemblyError::NonUniformBoundary`] on a non-uniform (mapped)
    /// grid, whose boundary rows are not yet supported, and the errors
    /// of the derivative sweep otherwise, and
    /// [`AssemblyError::Grid`] if the ghost fill fails.
    pub fn jacobian_values_into(
        &mut self,
        pattern: &JacobianPattern,
        fields: &FieldSet,
        params: &ProblemParams,
        vals: &mut [f64],
    ) -> Result<(), AssemblyError> {
        let uniform = |axis: &Axis| matches!(axis.map(), CoreMap::Uniform { .. });
        if !(uniform(self.grid.rho()) && uniform(self.grid.z())) {
            return Err(AssemblyError::NonUniformBoundary);
        }
        self.jacobian_values_into_inner(pattern, fields, params, vals)
    }

    /// The Jacobian value fill without the uniform-boundary guard of
    /// [`Assembler::jacobian_values_into`]: the interior stencil rows
    /// are correct on mapped grids, so tests can check them there
    /// while the boundary rows stay guarded in the public API (A5/D11
    /// lifts the guard when it fixes those rows).
    fn jacobian_values_into_inner(
        &mut self,
        pattern: &JacobianPattern,
        fields: &FieldSet,
        params: &ProblemParams,
        vals: &mut [f64],
    ) -> Result<(), AssemblyError> {
        if vals.len() != pattern.nnz() {
            return Err(AssemblyError::Length {
                what: "jacobian values",
                expected: pattern.nnz(),
                actual: vals.len(),
            });
        }
        if pattern.nr_total != self.grid.nr_total()
            || pattern.nz_total != self.grid.nz_total()
            || pattern.ghost != self.grid.ghost()
        {
            return Err(AssemblyError::PatternMismatch {
                pattern: (pattern.nr_total, pattern.nz_total, pattern.ghost),
                grid: (
                    self.grid.nr_total(),
                    self.grid.nz_total(),
                    self.grid.ghost(),
                ),
            });
        }
        self.derivatives.jets_into(fields, &mut self.jets)?;
        // The lambda rows need the auxiliaries and their derivatives (this
        // uses `self.scratch`, so it comes before the psi copy below).
        self.auxiliaries_into(fields)?;
        // The decay rows sample psi directly along the boundary rules, which reach
        // the ghost cells near the symmetry edges: read a ghost-filled copy, so the
        // assembly contract (input ghosts are never read) holds here too.
        self.scratch.copy_from_slice(&fields[Field::Psi]);
        self.grid
            .fill_ghosts(&mut self.scratch, Field::Psi.parities())?;

        let dim = self.grid.dim();
        let nz = self.grid.nz_total();
        let mut cursor = 0usize;
        for plan in &pattern.plan {
            let row = plan.row;
            let (gnum, idx) = (row / dim, row % dim);
            let (i, j) = (idx / nz, idx % nz);
            // The boundary rows' shared shape: axis, one-sided flag,
            // Robin power (the three boundary arms differ only in these).
            let boundary = match plan.kind {
                RowKind::ZBoundary { n, one_sided } => Some((BoundaryAxis::Z, one_sided, n)),
                RowKind::RBoundary { n, one_sided } => Some((BoundaryAxis::R, one_sided, n)),
                RowKind::CornerBoundary { n } => Some((BoundaryAxis::Corner, false, n)),
                _ => None,
            };
            match plan.kind {
                RowKind::Sym { sign, .. } => {
                    // u(i, j) − sign · u(mirror) = 0.
                    vals[cursor] = 1.0;
                    vals[cursor + 1] = -sign;
                    cursor += 2;
                }
                RowKind::Stencil { class } => {
                    self.stencil_row_values(
                        pattern,
                        fields,
                        class,
                        gnum,
                        i,
                        j,
                        params,
                        vals,
                        &mut cursor,
                    );
                }
                RowKind::ZBoundary { .. }
                | RowKind::RBoundary { .. }
                | RowKind::CornerBoundary { .. } => {
                    debug_assert!(boundary.is_some(), "boundary row kinds always have a shape");
                    if let Some((axis, one_sided, n)) = boundary {
                        boundary_vals(
                            &pattern.first_stencils,
                            &self.grid,
                            &self.scratch,
                            params,
                            gnum,
                            i,
                            j,
                            axis,
                            one_sided,
                            n,
                            vals,
                            &mut cursor,
                        )?;
                    }
                }
                RowKind::Omega => {
                    // a[nnz] = 1.0 at the constrained column.
                    vals[cursor] = 1.0;
                    cursor += 1;
                }
            }
            debug_assert_eq!(
                cursor,
                pattern.row_ptrs[plan.row + 1],
                "values walk out of step with the pattern after row {}",
                plan.row
            );
        }
        debug_assert_eq!(cursor, vals.len());
        Ok(())
    }

    /// Write one stencil row's values at `(i, j)`: the transpose of
    /// the residual's jet gather, scattering each emitted stencil
    /// point's scaled partials through its merged weights. Rows whose
    /// residual takes the regularization auxiliaries (the lambda rows)
    /// add the exact derivative of the `order + 2` chain
    /// ([`RegularizationChain`]); `self.aux` and `self.aux_d_rho` must
    /// hold the auxiliaries of `fields`.
    #[allow(clippy::too_many_arguments)]
    fn stencil_row_values(
        &self,
        pattern: &JacobianPattern,
        fields: &FieldSet,
        class: StencilClass,
        gnum: usize,
        i: usize,
        j: usize,
        params: &ProblemParams,
        vals: &mut [f64],
        cursor: &mut usize,
    ) {
        let dim = self.grid.dim();
        let nz = self.grid.nz_total();
        let ghost = self.grid.ghost();
        let h_rho = self.grid.rho().step();
        let h_z = self.grid.z().step();
        let idx = self.grid.idx(i, j);
        let point = self.jet_point(idx, i, params, params.omega());
        let aux_at = [self.aux_d_rho[idx], self.aux_d_rho[dim + idx]];
        let jac = jacobian_physical(&point, aux_at);
        // Per source field, the scaled partials `D_k`: the
        // transpose of `u_rho = iota * h^-1 * sum w1 u` and
        // `u_rhorho = iota^2 * h^-2 * sum w2 u - kappa *
        // h^-1 * sum w1 u` (likewise on z), times the cell
        // area -- the analogue of the step-scaled subtype
        // columns of the C kernels (`src/csr_vars.c`).
        let area = self.grid.cell_area(i, j);
        let a_rho = area / h_rho;
        let a_z = area / h_z;
        let a_rho_rho = area / (h_rho * h_rho);
        let a_zz = area / (h_z * h_z);
        let iota_rho = self.grid.rho().inv_jacobian()[i];
        let iota_z = self.grid.z().inv_jacobian()[j];
        let iota_rho_sq = self.grid.rho().inv_jacobian_sq()[i];
        let iota_z_sq = self.grid.z().inv_jacobian_sq()[j];
        let kappa_rho = self.grid.rho().curvature()[i];
        let kappa_z = self.grid.z().curvature()[j];
        let mut scaled = [[0.0; 5]; GNUM];
        for g in 0..GNUM {
            let base = g * 5;
            scaled[g][0] = area * jac[gnum][base];
            scaled[g][1] =
                a_rho * (jac[gnum][base + 1] * iota_rho - jac[gnum][base + 3] * kappa_rho);
            scaled[g][2] = a_z * (jac[gnum][base + 2] * iota_z - jac[gnum][base + 4] * kappa_z);
            scaled[g][3] = a_rho_rho * (jac[gnum][base + 3] * iota_rho_sq);
            scaled[g][4] = a_zz * (jac[gnum][base + 4] * iota_z_sq);
        }
        let omega_scale = area * params.dw_dxi();
        let jet_value = |merged: &MergedEmit| {
            let g = merged.col / dim;
            let mut v = 0.0;
            for k in 0..5 {
                if merged.w[k] != 0.0 {
                    v += merged.w[k] * scaled[g][k];
                }
            }
            v
        };
        let emits = merged_emits(&pattern.emits, class, gnum, i, j, nz, ghost, dim);
        if has_auxiliaries(gnum) {
            // The jet entries, then the chain terms, merged by column.
            let mut row: BTreeMap<usize, f64> =
                emits.iter().map(|m| (m.col, jet_value(m))).collect();
            let jac_aux = jacobian_aux_physical(&point);
            for (a, aux) in AUXILIARIES.iter().enumerate() {
                if !AUX_STRUCTURE[gnum][a] {
                    continue;
                }
                let coefficient = area * jac_aux[gnum][a];
                let base = aux.field.index() * dim;
                pattern.chain.row_partials(
                    &self.grid,
                    a,
                    i,
                    j,
                    &fields[aux.field],
                    &self.aux[a * dim..(a + 1) * dim],
                    |n, partial| {
                        *row.entry(base + n * nz + j).or_default() += coefficient * partial;
                    },
                );
            }
            for (col, v) in row {
                debug_assert_eq!(
                    pattern.col_inds[*cursor], col,
                    "lambda-row values out of step with the pattern"
                );
                vals[*cursor] = v;
                *cursor += 1;
            }
        } else {
            for merged in &emits {
                vals[*cursor] = jet_value(merged);
                *cursor += 1;
            }
        }
        if JACOBIAN_STRUCTURE[gnum][JAC_COLS - 1] {
            vals[*cursor] = omega_scale * jac[gnum][JAC_COLS - 1];
            *cursor += 1;
        }
    }

    /// Allocate and assemble the full Jacobian (pattern + values) of
    /// `fields` (see [`Assembler::jacobian_values_into`]).
    ///
    /// # Errors
    ///
    /// As [`Assembler::jacobian_values_into`].
    pub fn jacobian(
        &mut self,
        fields: &FieldSet,
        params: &ProblemParams,
    ) -> Result<CsrMatrix, AssemblyError> {
        let pattern = JacobianPattern::new(&self.grid, params)?;
        let mut vals = vec![0.0; pattern.nnz()];
        self.jacobian_values_into(&pattern, fields, params, &mut vals)?;
        Ok(CsrMatrix {
            nrows: pattern.nrows,
            ncols: pattern.ncols,
            row_ptrs: pattern.row_ptrs.clone(),
            col_inds: pattern.col_inds.clone(),
            vals,
        })
    }

    /// Write the six `rhs_bdry` rows at one outer-boundary point from
    /// the jets (`Value`/`DRho`/`DZ` components).
    fn boundary_row(&self, params: &ProblemParams, w: f64, f: &mut [f64], i: usize, j: usize) {
        let dim = self.grid.dim();
        let idx = self.grid.idx(i, j);
        let mut u = [0.0; GNUM];
        let mut dr_u = [0.0; GNUM];
        let mut dz_u = [0.0; GNUM];
        for (k, field) in Field::ALL.into_iter().enumerate() {
            u[k] = self.jets[(field, JetComponent::Value)][idx];
            dr_u[k] = self.jets[(field, JetComponent::DRho)][idx];
            dz_u[k] = self.jets[(field, JetComponent::DZ)][idx];
        }
        let point = BoundaryPoint {
            u,
            dr_u,
            dz_u,
            r: self.grid.rho().coordinate()[i],
            z: self.grid.z().coordinate()[j],
            dr: self.grid.rho().cell_width()[i],
            dz: self.grid.z().cell_width()[j],
            l: params.l as f64,
            m: params.m,
            w,
            rescale: DRIVER_RESCALE,
        };
        let vals = residual_boundary(&point);
        for k in 0..GNUM {
            f[k * dim + idx] = vals[k];
        }
    }
}

// ---------------------------------------------------------------------------
// Jacobian: nnz accounting (src/csr.c), emit tables, pattern, values.
// ---------------------------------------------------------------------------

/// The `nnz_jacobian_get_nnzs` counting formulas of `src/csr.c` for the
/// 4th-order slice: nonzeros per grid function (field-major regions),
/// the omega row excluded. The C prints the symmetric cases collapsed
/// (`p_cs * (Nr + Nz)`); the general form is `p_cs * Nr + p_sc * Nz`.
#[must_use]
pub fn nnz_per_field_4th(nr_interior: usize, nz_interior: usize) -> [usize; GNUM] {
    let p_cc = [30usize, 29, 28, 46, 31, 40];
    let p_cs = [31usize, 31, 30, 47, 32, 42];
    let p_sc = [31usize, 31, 30, 47, 32, 44];
    let p_ss = [32usize, 32, 31, 48, 33, 45];
    let p_bound = [9usize, 9, 9, 9, 10, 9];
    let mut nnzs = [0usize; GNUM];
    for (k, nnz) in nnzs.iter_mut().enumerate() {
        *nnz = p_cc[k] * nr_interior * nz_interior
            + p_cs[k] * nr_interior
            + p_sc[k] * nz_interior
            + p_ss[k]
            + 4 * (nr_interior + nz_interior)
            + 24
            + p_bound[k] * (3 + nr_interior + nz_interior);
    }
    nnzs
}

/// Total Jacobian nonzeros including the omega constraint row
/// (`nnz_jacobian` of `src/csr.c`, order-4 branch).
#[must_use]
pub fn nnz_jacobian_4th(nr_interior: usize, nz_interior: usize) -> usize {
    nnz_per_field_4th(nr_interior, nz_interior)
        .iter()
        .sum::<usize>()
        + 1
}

/// The extra nonzeros of the exact lambda rows (NR-24) over the C
/// count [`nnz_jacobian_4th`]: the `order + 2` regularization chain
/// reaches `log(alpha)` and `log(h)` at radial offsets up to `±6` (two
/// composed 7-point stencils), where the order-4 jet reaches `±2`.
/// Each of the `nz_interior + 1` stencil rows along z adds the same
/// radial count, `16` per bulk row and fewer near the axis (mirror
/// merges) and the outer edge (closures): `16 (nr_interior + 1) − 46`
/// in total. Valid for `nr_interior >= 6`, the smallest order-4 grid.
#[must_use]
pub fn nnz_regularization_chain_4th(nr_interior: usize, nz_interior: usize) -> usize {
    (nz_interior + 1) * (16 * (nr_interior + 1) - 46)
}

/// One emitted Jacobian entry of an interior-family row: the source
/// field, the stencil offset, and the merged physical-jet weights
/// (the `_emit_csr` rule: the entry exists iff some subtype weight and
/// its structural partial are both nonzero).
#[derive(Debug, Clone, Copy)]
struct EmitEntry {
    /// Source field of the column.
    g: usize,
    /// Radial offset in cells.
    dr_off: i32,
    /// Axial offset in cells.
    dz_off: i32,
    /// Merged physical weights `[u, Drho u, Dz u, DrhoRho u, Dzz u]`
    /// (the dimensionless `Stencils` weights, in jet-component order).
    w: [f64; 5],
}

/// The interior stencil classes (`csr_grid_fill_4th` dispatch): which
/// per-axis rule pair applies at a position. Private: the class is an
/// assembly-internal plan detail, derived from the `Stencils` rule
/// choice (the semi-one-sided outer closure `outer(1)` on an axis
/// whose row sits one cell short of the outer boundary).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum StencilClass {
    /// Centered r, centered z (bulk interior).
    Cc,
    /// Centered r, semi-one-sided z (last row before the top boundary).
    Cs,
    /// Semi-one-sided r, centered z (last column before the right boundary).
    Sc,
    /// Semi-one-sided both (the point before the outer corner).
    Ss,
}

impl StencilClass {
    /// The class's position in storage order, `0..4`.
    #[must_use]
    fn index(self) -> usize {
        match self {
            Self::Cc => 0,
            Self::Cs => 1,
            Self::Sc => 2,
            Self::Ss => 3,
        }
    }
}

/// The column a stencil point at index `m` lands on, and the sign its
/// weight picks up: the generic beyond-ghost fold. Ghost columns are
/// kept (`m >= 0` passes through unchanged, owner decision 2026-12-09),
/// and only a virtual index `m < 0` -- one no order-4 stencil reaches,
/// but an `order + 2` composition can -- folds onto its mirror real
/// cell `2g - 1 - m` with the parity sign (the mirror rule of
/// `rbs_core::derivative`, restricted to virtual cells; NR-24's
/// lambda-chain fold reuses it).
fn column_index(m: isize, ghost: usize, parity: Parity) -> (usize, f64) {
    if m >= 0 {
        (m as usize, 1.0)
    } else {
        let mirror = 2 * ghost as isize - 1 - m;
        (mirror as usize, parity.sign())
    }
}

/// The exact Jacobian of the regularization chain along one radial
/// line (NR-24). For an auxiliary with source field `L`, the residual
/// computes, at a real cell `i` (computational step `h`, `iota = 1/R'`),
///
/// ```text
/// A(i)   = iota_i / h * sum_s  w_s * aux(mirror(i + s))       (outer, order + 2)
/// aux(k) = factor * exp(exponent * L(k)) / rho_k * D(k)
/// D(k)   = iota_k / h * sum_t  w_t * L(mirror(k + t))         (inner, order + 2)
/// ```
///
/// so `dA(i)/dL(n)` has two parts per outer cell `k`: the exponential
/// (`exponent * aux(k)` at `n = k`) and the inner stencil
/// (`factor * exp(exponent * L(k)) / rho_k * iota_k / h * w_t`). The
/// auxiliary is not an unknown, so the outer indices fold onto real
/// cells by the full mirror rule (its ghosts are never stored). The
/// inner indices are columns of `L`: ghost columns are kept, like every
/// other stencil row, and only virtual indices `m < 0` fold, through
/// [`column_index`] (owner decision 2026-12-09). The weights are the
/// [`Derivatives::first_raised`] stencils, the ones the residual uses.
#[derive(Debug, Clone)]
struct RegularizationChain {
    /// `outer[i]`: the real cells `k` the outer derivative at row `i`
    /// reads, with the merged, signed stencil weights (empty for ghost
    /// rows).
    outer: Vec<Vec<(usize, f64)>>,
    /// `inner[a][k]`: for auxiliary `a`, the columns `n` (radial index)
    /// the inner derivative at cell `k` reads, with merged, signed
    /// weights.
    inner: [Vec<Vec<(usize, f64)>>; AUX_COLS],
}

impl RegularizationChain {
    /// Build the chain rows for a radial axis of `n_total` cells with
    /// `ghost` ghost cells, from the `order + 2` first-derivative `rules`.
    fn new(rules: &Stencils, n_total: usize, ghost: usize) -> Self {
        // Merge the points of one stencil row that land on the same index.
        let merged_row = |row: usize, fold: &dyn Fn(isize) -> (usize, f64)| {
            let mut merged: BTreeMap<usize, f64> = BTreeMap::new();
            for (offset, weight) in rules.rule_for_row(row, n_total).iter() {
                let (index, sign) = fold(row as isize + offset as isize);
                *merged.entry(index).or_default() += sign * weight;
            }
            merged
                .into_iter()
                .filter(|&(_, weight)| weight != 0.0)
                .collect::<Vec<_>>()
        };
        let rows = |fold: &dyn Fn(isize) -> (usize, f64)| {
            (0..n_total)
                .map(|row| {
                    if row < ghost {
                        Vec::new()
                    } else {
                        merged_row(row, fold)
                    }
                })
                .collect::<Vec<_>>()
        };
        let outer = rows(&|m| mirror(m, ghost, AUX_PARITIES.rho));
        let inner = AUXILIARIES.map(|aux| {
            let parity = aux.field.parities().rho;
            rows(&|m| column_index(m, ghost, parity))
        });
        Self { outer, inner }
    }

    /// The radial indices `n` of the columns of auxiliary `a`'s source
    /// field that row `i` reaches, in no particular order (with
    /// repeats).
    fn columns(&self, a: usize, i: usize) -> impl Iterator<Item = usize> + '_ {
        self.outer[i].iter().flat_map(move |&(k, _)| {
            std::iter::once(k).chain(self.inner[a][k].iter().map(|&(n, _)| n))
        })
    }

    /// Call `add(n, value)` with the partials `dA(i, j)/dL(n, j)` of
    /// auxiliary `a`'s radial derivative at `(i, j)` with respect to its
    /// source field, one call per chain term (a column `n` may be named
    /// more than once; the caller sums). `source` is the source field,
    /// `aux` the auxiliary itself (both full grid functions).
    #[allow(clippy::too_many_arguments)]
    fn row_partials(
        &self,
        grid: &Grid2d,
        a: usize,
        i: usize,
        j: usize,
        source: &[f64],
        aux: &[f64],
        mut add: impl FnMut(usize, f64),
    ) {
        let spec = AUXILIARIES[a];
        let h = grid.rho().step();
        let iota = grid.rho().inv_jacobian();
        let rho = grid.rho().coordinate();
        for &(k, w_outer) in &self.outer[i] {
            let outer = w_outer * iota[i] / h;
            let cell = grid.idx(k, j);
            // Through exp(exponent * L(k)).
            add(k, outer * spec.exponent * aux[cell]);
            // Through the inner derivative D(k).
            let lead =
                outer * spec.factor * (spec.exponent * source[cell]).exp() / rho[k] * iota[k] / h;
            for &(n, w_inner) in &self.inner[a][k] {
                add(n, lead * w_inner);
            }
        }
    }
}

/// Row classification of the CSR walk (`csr_grid_fill_4th`).
#[derive(Debug, Clone, Copy, PartialEq)]
enum RowKind {
    /// `csr_symmetry.c`: `u(i, j) - sign * u(mirror) = 0`.
    Sym {
        /// Parity sign of the reflection.
        sign: f64,
        /// Flat (field-local) index of the mirror point.
        mirror: usize,
    },
    /// A `jacobian_*_variable_omega_*` stencil row.
    Stencil {
        /// Which stencil class applies at this position.
        class: StencilClass,
    },
    /// `z_robin_4th_order` / `z_decay_4th_order` (centered r).
    ZBoundary {
        /// Robin power `n` (unused for the decay row of psi).
        n: f64,
        /// Semi-onesided r derivative (the `z_so_*` corner-adjacent row).
        one_sided: bool,
    },
    /// `r_robin_4th_order` / `r_decay_4th_order` (centered z).
    RBoundary {
        /// Robin power `n`.
        n: f64,
        /// Semi-onesided z derivative (the `r_so_*` row).
        one_sided: bool,
    },
    /// `corner_robin_4th_order` / `corner_decay_4th_order`.
    CornerBoundary {
        /// Robin power `n`.
        n: f64,
    },
    /// `csr_omega_constraint.c`: the closing normalization row.
    Omega,
}

/// The Robin power `n` of each field's outer boundary condition
/// (`bound_order` dispatch of `src/csr.c`: fields 0..3 and 5 are
/// `ROBIN_TYPE` rows with `n = 1, 3, 1, 1, 4`; field 4 is the
/// exponential-decay row and ignores `n`).
#[must_use]
fn robin_n(g: usize) -> f64 {
    match g {
        0 | 2 | 3 => 1.0,
        1 => 3.0,
        5 => 4.0,
        _ => 0.0, // field 4: the decay row; `n` is unused.
    }
}

/// Is field `g`'s boundary row the exponential-decay one?
const fn is_decay(g: usize) -> bool {
    g == 4
}

/// One row of the pattern walk.
#[derive(Debug, Clone, Copy)]
struct RowPlan {
    /// Global row index (`g * dim + IDX(i, j)`).
    row: usize,
    /// The row's classification.
    kind: RowKind,
}

/// The per-axis rule tuple `(rho1, rho2, z1, z2)` of a stencil class:
/// centered (interior) or semi-one-sided (`outer(1)`, because a stencil
/// row never sits on the last cell) per axis.
fn class_rules<'a>(
    first: &'a Stencils,
    second: &'a Stencils,
    class: StencilClass,
) -> (&'a Stencil1d, &'a Stencil1d, &'a Stencil1d, &'a Stencil1d) {
    let semi = |rules: &'a Stencils| {
        let rule = rules.outer(1);
        debug_assert!(
            rule.is_some(),
            "an order-4 rule set always has the outer(1) closure"
        );
        rule.unwrap_or_else(|| rules.interior())
    };
    let (rho_first, rho_second) = match class {
        StencilClass::Cc | StencilClass::Cs => (first.interior(), second.interior()),
        StencilClass::Sc | StencilClass::Ss => (semi(first), semi(second)),
    };
    let (z_first, z_second) = match class {
        StencilClass::Cc | StencilClass::Sc => (first.interior(), second.interior()),
        StencilClass::Cs | StencilClass::Ss => (semi(first), semi(second)),
    };
    (rho_first, rho_second, z_first, z_second)
}

/// The emit lists of one stencil class for every residual row, built
/// from the `Stencils` weights: a `BTreeMap` over `(di, dj)` offsets
/// (its lexicographic key order is ascending flat index, the C `ja`
/// order), with the five physical weights per offset, filtered by the
/// `_emit_csr` membership rule against [`JACOBIAN_STRUCTURE`].
fn build_emit_lists(
    first: &Stencils,
    second: &Stencils,
    class: StencilClass,
) -> Vec<Vec<EmitEntry>> {
    let (rho1, rho2, z1, z2) = class_rules(first, second, class);
    let mut weights: BTreeMap<(i32, i32), [f64; 5]> = BTreeMap::new();
    for (s, w) in rho1.iter() {
        weights.entry((s, 0)).or_default()[1] += w;
    }
    for (s, w) in rho2.iter() {
        weights.entry((s, 0)).or_default()[3] += w;
    }
    for (s, w) in z1.iter() {
        weights.entry((0, s)).or_default()[2] += w;
    }
    for (s, w) in z2.iter() {
        weights.entry((0, s)).or_default()[4] += w;
    }
    weights.entry((0, 0)).or_default()[0] = 1.0;
    (0..GNUM)
        .map(|row| {
            let mut list = Vec::new();
            for g in 0..GNUM {
                for (&(dr_off, dz_off), w) in &weights {
                    if (0..5).any(|k| JACOBIAN_STRUCTURE[row][g * 5 + k] && w[k] != 0.0) {
                        list.push(EmitEntry {
                            g,
                            dr_off,
                            dz_off,
                            w: *w,
                        });
                    }
                }
            }
            list
        })
        .collect()
}

/// The per-(class, residual row) emit lists, built once and shared by
/// the pattern walk and the value fill: offsets and physical weights
/// before any beyond-ghost folding (see [`merged_emits`]).
#[derive(Debug, Clone)]
struct StencilEmits {
    /// `[class][row]` entry lists (the C `ja` sequences, unfolded).
    lists: [Vec<Vec<EmitEntry>>; 4],
}

impl StencilEmits {
    /// Build all emit lists from the first/second-derivative `Stencils`.
    #[must_use]
    fn build(first: &Stencils, second: &Stencils) -> Self {
        Self {
            lists: [
                build_emit_lists(first, second, StencilClass::Cc),
                build_emit_lists(first, second, StencilClass::Cs),
                build_emit_lists(first, second, StencilClass::Sc),
                build_emit_lists(first, second, StencilClass::Ss),
            ],
        }
    }

    /// The emit list of `class` for residual `row`.
    #[must_use]
    fn get(&self, class: StencilClass, row: usize) -> &[EmitEntry] {
        &self.lists[class.index()][row]
    }
}

/// One pattern entry after folding: its flat column and the merged
/// physical weights of every stencil point that landed on it.
#[derive(Debug, Clone, Copy)]
struct MergedEmit {
    /// Flat column index (`g * dim + idx`).
    col: usize,
    /// Merged weights `[value, d_rho, d_z, d_rho_rho, d_zz]`.
    w: [f64; 5],
}

/// The folded emit list of one stencil row at `(i, j)`: every emit
/// point mapped through [`column_index`] on both axes and merged by
/// addition into a `BTreeMap` keyed by column (so the result is in
/// ascending column order). At order 4 the fold is the identity --
/// ghost columns are kept and no virtual index occurs -- so this
/// reproduces the emit list's own order exactly.
#[allow(clippy::too_many_arguments)]
fn merged_emits(
    emits: &StencilEmits,
    class: StencilClass,
    row: usize,
    i: usize,
    j: usize,
    nz_total: usize,
    ghost: usize,
    dim: usize,
) -> Vec<MergedEmit> {
    let mut merged: BTreeMap<usize, [f64; 5]> = BTreeMap::new();
    for e in emits.get(class, row) {
        let parities = Field::ALL[e.g].parities();
        let (folded_i, sign_i) = column_index(i as isize + e.dr_off as isize, ghost, parities.rho);
        let (folded_j, sign_j) = column_index(j as isize + e.dz_off as isize, ghost, parities.z);
        let col = e.g * dim + folded_i * nz_total + folded_j;
        let sign = sign_i * sign_j;
        let entry = merged.entry(col).or_default();
        for k in 0..5 {
            entry[k] += sign * e.w[k];
        }
    }
    merged
        .into_iter()
        .map(|(col, w)| MergedEmit { col, w })
        .collect()
}

/// The fixed CSR structure of the 6-field Jacobian plus the omega row:
/// the Rust mirror of `csr_allocate` + the `ia`/`ja` fills of
/// `csr_gen_jacobian`. Values are refreshed per iterate with
/// [`Assembler::jacobian_values_into`].
#[derive(Debug, Clone)]
pub struct JacobianPattern {
    /// Row count (`GNUM * dim + 1`).
    pub nrows: usize,
    /// Column count (square).
    pub ncols: usize,
    /// CSR row pointers.
    pub row_ptrs: Vec<usize>,
    /// CSR column indices, C emit order (ascending within each row).
    pub col_inds: Vec<usize>,
    /// Row classification in walk order.
    plan: Vec<RowPlan>,
    /// Per-(class, row) emit lists.
    emits: StencilEmits,
    /// The first-derivative stencils the boundary-row weights are
    /// sourced from (the pattern's one stencil source).
    first_stencils: Stencils,
    /// The `order + 2` regularization chain of the lambda rows.
    chain: RegularizationChain,
    /// Radial points, ghosts included.
    nr_total: usize,
    /// Axial points, ghosts included.
    nz_total: usize,
    /// Ghost layer count.
    ghost: usize,
}

impl JacobianPattern {
    /// Build the pattern for `grid` and `params` (the omega
    /// constraint column comes from `params.fixed_phi`), from the
    /// order-4 `Stencils` -- the same stencil source the residual's
    /// [`Derivatives`] uses, so pattern and values cannot desync.
    ///
    /// # Errors
    ///
    /// [`AssemblyError::UnsupportedOrder`] unless the grid is fourth
    /// order (the C pattern logic is order-4 in NR-21),
    /// [`AssemblyError::FixedPhiOutsideInterior`] if
    /// `params.fixed_phi` is not an interior grid point, and the errors
    /// of building the stencils otherwise.
    pub fn new(grid: &Grid2d, params: &ProblemParams) -> Result<Self, AssemblyError> {
        if grid.order() != Order::Four {
            return Err(AssemblyError::UnsupportedOrder(grid.order()));
        }
        let first = Stencils::for_order(Derivative::First, Order::Four)?;
        let second = Stencils::for_order(Derivative::Second, Order::Four)?;
        // The chain's weights are the residual's own `order + 2` table.
        let derivatives = Derivatives::new(grid)?;
        let chain =
            RegularizationChain::new(derivatives.first_raised(), grid.nr_total(), grid.ghost());
        build_pattern(
            grid.nr_total(),
            grid.nz_total(),
            grid.ghost(),
            &first,
            &second,
            chain,
            params,
        )
    }

    /// Stored entries (the C `nnz`).
    #[must_use]
    pub fn nnz(&self) -> usize {
        self.col_inds.len()
    }
}

/// Build a pattern from grid totals alone: the internal builder behind
/// [`JacobianPattern::new`]. The emit weights come from `stencils`; the
/// row classification and boundary offsets are the C order-4 ones, which
/// is why [`JacobianPattern::new`] refuses other orders.
fn build_pattern(
    nr_total: usize,
    nz_total: usize,
    ghost: usize,
    first: &Stencils,
    second: &Stencils,
    chain: RegularizationChain,
    params: &ProblemParams,
) -> Result<JacobianPattern, AssemblyError> {
    let dim = nr_total * nz_total;
    let w_idx = GNUM * dim;
    let nrows = w_idx + 1;
    let emits = StencilEmits::build(first, second);
    let mut row_ptrs = vec![0usize; nrows + 1];
    let mut col_inds =
        Vec::with_capacity(nnz_jacobian_4th(nr_total - 2 * ghost, nz_total - 2 * ghost));
    let mut plan = Vec::with_capacity(nrows);
    let mut row_count = vec![0usize; nrows];

    // All six fields are EVEN in r and z (`r_sym`/`z_sym` of
    // `src/csr.c`), so every symmetry row is `u - u_mirror`.
    for gnum in 0..GNUM {
        let base = gnum * dim;
        for i in 0..nr_total {
            for j in 0..nz_total {
                let idx = i * nz_total + j;
                let row = base + idx;
                let kind = classify(nr_total, nz_total, ghost, gnum, i, j);
                let cols = row_columns(
                    &emits, &chain, kind, gnum, i, j, dim, nz_total, ghost, w_idx,
                );
                plan.push(RowPlan { row, kind });
                row_count[row] = cols.len();
                col_inds.extend_from_slice(&cols);
            }
        }
    }

    // FINALLY FILL OMEGA EQUATION OR u5(1,1) CONSTRAINT
    // (src/csr_omega_constraint.c).
    let omega_col = match params.fixed_phi {
        None => w_idx,
        Some((fi, fj)) => {
            if !(fi >= ghost && fi < nr_total - ghost && fj >= ghost && fj < nz_total - ghost) {
                return Err(AssemblyError::FixedPhiOutsideInterior { i: fi, j: fj });
            }
            4 * dim + fi * nz_total + fj
        }
    };
    plan.push(RowPlan {
        row: w_idx,
        kind: RowKind::Omega,
    });
    row_count[w_idx] = 1;
    col_inds.push(omega_col);

    // Prefix-sum the row pointers (the walk is field-major and
    // row-major within each field, so rows were visited in strictly
    // increasing order -- the C's streaming per-field offsets land on
    // the same layout).
    for r in 0..nrows {
        row_ptrs[r + 1] = row_ptrs[r] + row_count[r];
    }
    debug_assert_eq!(row_ptrs[nrows], col_inds.len());

    Ok(JacobianPattern {
        nrows,
        ncols: nrows,
        row_ptrs,
        col_inds,
        plan,
        emits,
        first_stencils: first.clone(),
        chain,
        nr_total,
        nz_total,
        ghost,
    })
}

/// Does residual row `gnum` take the regularization auxiliaries (the
/// lambda row)?
fn has_auxiliaries(gnum: usize) -> bool {
    AUX_STRUCTURE[gnum].iter().any(|&takes| takes)
}

/// The column list of one row, in ascending column order (the C emit
/// order, plus the lambda rows' `order + 2` chain columns).
#[allow(clippy::too_many_arguments)]
fn row_columns(
    emits: &StencilEmits,
    chain: &RegularizationChain,
    kind: RowKind,
    gnum: usize,
    i: usize,
    j: usize,
    dim: usize,
    nz_total: usize,
    ghost: usize,
    w_idx: usize,
) -> Vec<usize> {
    let base = gnum * dim;
    match kind {
        RowKind::Sym { mirror, .. } => vec![base + i * nz_total + j, base + mirror],
        RowKind::Stencil { class } => {
            let jet_cols = merged_emits(emits, class, gnum, i, j, nz_total, ghost, dim)
                .into_iter()
                .map(|e| e.col);
            let mut cols: Vec<usize> = if has_auxiliaries(gnum) {
                let mut set: BTreeSet<usize> = jet_cols.collect();
                for (a, aux) in AUXILIARIES.iter().enumerate() {
                    if AUX_STRUCTURE[gnum][a] {
                        let base = aux.field.index() * dim;
                        set.extend(chain.columns(a, i).map(|n| base + n * nz_total + j));
                    }
                }
                set.into_iter().collect()
            } else {
                jet_cols.collect()
            };
            if JACOBIAN_STRUCTURE[gnum][JAC_COLS - 1] {
                cols.push(w_idx);
            }
            cols
        }
        RowKind::ZBoundary { one_sided, .. } => {
            let mut cols = Vec::new();
            boundary_cols(
                nz_total,
                gnum,
                i,
                j,
                dim,
                BoundaryAxis::Z,
                one_sided,
                w_idx,
                &mut cols,
            );
            cols
        }
        RowKind::RBoundary { one_sided, .. } => {
            let mut cols = Vec::new();
            boundary_cols(
                nz_total,
                gnum,
                i,
                j,
                dim,
                BoundaryAxis::R,
                one_sided,
                w_idx,
                &mut cols,
            );
            cols
        }
        RowKind::CornerBoundary { .. } => {
            let mut cols = Vec::new();
            boundary_cols(
                nz_total,
                gnum,
                i,
                j,
                dim,
                BoundaryAxis::Corner,
                false,
                w_idx,
                &mut cols,
            );
            cols
        }
        RowKind::Omega => vec![w_idx],
    }
}

/// The boundary rows' column offsets (`csr_robin.c` / `csr_exp_decay.c`).
#[derive(Debug, Clone, Copy)]
enum BoundaryAxis {
    /// Rows on the top boundary (z outer).
    Z,
    /// Rows on the right boundary (r outer).
    R,
    /// The outer corner.
    Corner,
}

/// Column list of one boundary row (excluding the value computation).
fn boundary_cols(
    nz_total: usize,
    gnum: usize,
    i: usize,
    j: usize,
    dim: usize,
    axis: BoundaryAxis,
    one_sided: bool,
    w_idx: usize,
    cols: &mut Vec<usize>,
) {
    let base = gnum * dim;
    let mut pt = |di: i32, dj: i32| cols.push(base + ias(di, i) * nz_total + ias(dj, j));
    match axis {
        BoundaryAxis::Z => {
            if one_sided {
                for d in [-3, -2, -1] {
                    pt(d, 0);
                }
                for d in [-4, -3, -2, -1, 0] {
                    pt(0, d);
                }
                pt(1, 0);
            } else {
                for d in [-2, -1] {
                    pt(d, 0);
                }
                for d in [-4, -3, -2, -1, 0] {
                    pt(0, d);
                }
                pt(1, 0);
                pt(2, 0);
            }
        }
        BoundaryAxis::R => {
            for d in [-4, -3, -2, -1] {
                pt(d, 0);
            }
            if one_sided {
                for d in [-3, -2, -1, 0] {
                    pt(0, d);
                }
                pt(0, 1);
            } else {
                for d in [-2, -1, 0, 1, 2] {
                    pt(0, d);
                }
            }
        }
        BoundaryAxis::Corner => {
            for d in [-4, -3, -2, -1] {
                pt(d, 0);
            }
            for d in [-4, -3, -2, -1, 0] {
                pt(0, d);
            }
        }
    }
    if is_decay(gnum) {
        cols.push(w_idx);
    }
}

/// Row classification (`csr_grid_fill_4th`'s dispatch), from grid
/// totals alone.
fn classify(
    nr_total: usize,
    nz_total: usize,
    ghost: usize,
    gnum: usize,
    i: usize,
    j: usize,
) -> RowKind {
    let (nr, nz, g) = (nr_total, nz_total, ghost);
    let idx = |i: usize, j: usize| i * nz + j;
    if i < g && j < g {
        // Corner symmetry.
        RowKind::Sym {
            sign: 1.0,
            mirror: idx(2 * g - 1 - i, 2 * g - 1 - j),
        }
    } else if i < g {
        // Radial symmetry.
        RowKind::Sym {
            sign: 1.0,
            mirror: idx(2 * g - 1 - i, j),
        }
    } else if j < g {
        // Equatorial symmetry.
        RowKind::Sym {
            sign: 1.0,
            mirror: idx(i, 2 * g - 1 - j),
        }
    } else if i < nr - 2 && j < nz - 2 {
        RowKind::Stencil {
            class: StencilClass::Cc,
        }
    } else if i < nr - 2 && j == nz - 2 {
        RowKind::Stencil {
            class: StencilClass::Cs,
        }
    } else if i < nr - 2 && j == nz - 1 {
        RowKind::ZBoundary {
            n: robin_n(gnum),
            one_sided: false,
        }
    } else if i == nr - 2 && j < nz - 2 {
        RowKind::Stencil {
            class: StencilClass::Sc,
        }
    } else if i == nr - 2 && j == nz - 2 {
        RowKind::Stencil {
            class: StencilClass::Ss,
        }
    } else if i == nr - 2 && j == nz - 1 {
        RowKind::ZBoundary {
            n: robin_n(gnum),
            one_sided: true,
        }
    } else if i == nr - 1 && j < nz - 2 {
        RowKind::RBoundary {
            n: robin_n(gnum),
            one_sided: false,
        }
    } else if i == nr - 1 && j == nz - 2 {
        RowKind::RBoundary {
            n: robin_n(gnum),
            one_sided: true,
        }
    } else if i == nr - 1 && j == nz - 1 {
        RowKind::CornerBoundary { n: robin_n(gnum) }
    } else {
        unreachable!("row classification exhausted at ({i}, {j})")
    }
}

/// Signed stencil-offset add.
fn ias(off: i32, base: usize) -> usize {
    debug_assert!(
        (base as i64 + i64::from(off)) >= 0,
        "stencil offset {off} underflows at {base}"
    );
    (base as i64 + i64::from(off)) as usize
}

/// The weights and first offset of a 5-point boundary rule.
fn stencil_array(rule: &Stencil1d) -> Result<([f64; 5], i32), AssemblyError> {
    let weights = rule.weights();
    debug_assert_eq!(
        rule.weights().len(),
        5,
        "order-4 first-derivative boundary rules have 5 points"
    );
    let array: [f64; 5] = weights.try_into().map_err(|_| AssemblyError::Length {
        what: "boundary stencil weights",
        expected: 5,
        actual: weights.len(),
    })?;
    Ok((array, rule.first_offset()))
}

/// The weight of `rule` at `offset` (the merged-center coefficients of
/// the one-sided rules are their offset-0 weights).
fn weight_at_offset(rule: &Stencil1d, offset: i32) -> Result<f64, AssemblyError> {
    let index = offset - rule.first_offset();
    let weights = rule.weights();
    let at = usize::try_from(index)
        .ok()
        .filter(|&index| index < weights.len());
    debug_assert!(at.is_some(), "offset {offset} lies inside the rule");
    match at {
        Some(index) => Ok(weights[index]),
        None => Err(AssemblyError::Length {
            what: "boundary stencil weight offset",
            expected: weights.len(),
            actual: index.unsigned_abs() as usize,
        }),
    }
}

/// The outer closure `outer(k)` of `first`, or an error if a pattern
/// built at order 4 somehow lacks it.
fn outer_rule(first: &Stencils, k: usize) -> Result<&Stencil1d, AssemblyError> {
    debug_assert!(
        first.outer(k).is_some(),
        "order-4 first-derivative rules have outer({k})"
    );
    first.outer(k).ok_or(AssemblyError::Length {
        what: "boundary outer stencil",
        expected: 1,
        actual: 0,
    })
}

/// Boundary-row values, written in the exact column order of
/// [`boundary_cols`] (`csr_robin.c` / `csr_exp_decay.c`), with the
/// first-derivative weights sourced from the pattern's `Stencils`
/// (interior = centered, `outer(1)` = semi-one-sided, `outer(0)` =
/// one-sided, all at accuracy 4) instead of hand-written tables.
/// `psi` is ψ with its ghost cells filled by parity.
#[allow(clippy::too_many_arguments)]
fn boundary_vals(
    first: &Stencils,
    grid: &Grid2d,
    psi: &[f64],
    params: &ProblemParams,
    gnum: usize,
    i: usize,
    j: usize,
    axis: BoundaryAxis,
    one_sided: bool,
    n: f64,
    vals: &mut [f64],
    cursor: &mut usize,
) -> Result<(), AssemblyError> {
    let (dr, dz) = (grid.rho().step(), grid.z().step());
    // True boundary coordinates in cell units (`ri = i - 1.5` etc.,
    // identical to `i + 0.5 - ghost` at ghost = 2).
    let ri = i as f64 + 0.5 - grid.ghost() as f64;
    let zi = j as f64 + 0.5 - grid.ghost() as f64;
    let rr2 = (ri * ri) * dr * dr + (zi * zi) * dz * dz;
    let rr = rr2.sqrt();
    let scale = dr * dz / rr2;

    let psi_at = |di: i32, dj: i32| psi[grid.idx(ias(di, i), ias(dj, j))];

    let w = params.omega();
    let m2 = params.m * params.m;
    let chi = (m2 - w * w).sqrt();
    let l = params.l as f64;

    // Per axis: (weights, first offset) of the centered interior rule,
    // the semi-one-sided `outer(1)` row, or the one-sided `outer(0)`
    // row, exactly as the C boundary rows pick them.
    let interior = first.interior();
    let outer0 = outer_rule(first, 0)?;
    let outer1 = outer_rule(first, 1)?;
    let (rw, roff): ([f64; 5], i32) = stencil_array(match axis {
        BoundaryAxis::Z => {
            if one_sided {
                outer1
            } else {
                interior
            }
        }
        _ => outer0,
    })?;
    let (zw, zoff): ([f64; 5], i32) = stencil_array(match axis {
        BoundaryAxis::R => {
            if one_sided {
                outer1
            } else {
                interior
            }
        }
        _ => outer0,
    })?;

    // Directional derivative samples of psi (decay rows only).
    let dr_psi = if is_decay(gnum) {
        (0..5)
            .map(|k| rw[k] * psi_at(roff + k as i32, 0))
            .sum::<f64>()
    } else {
        0.0
    };
    let dz_psi = if is_decay(gnum) {
        (0..5)
            .map(|k| zw[k] * psi_at(0, zoff + k as i32))
            .sum::<f64>()
    } else {
        0.0
    };

    // The center coefficient: Robin `n` or the decay tail
    // `rr * chi + l + 1`.
    let center = if is_decay(gnum) {
        rr * chi + l + 1.0
    } else {
        n
    };
    // The one-sided/centered structure of the C center entries: the
    // offset-0 weights of `outer(0)` and `outer(1)`.
    let s1_center = weight_at_offset(outer0, 0)?;
    let so1_center = weight_at_offset(outer1, 0)?;
    let center_extra = match (axis, one_sided) {
        (BoundaryAxis::Z, false) => s1_center * zi,
        (BoundaryAxis::Z, true) => s1_center * zi + so1_center * ri,
        (BoundaryAxis::R, false) => s1_center * ri,
        (BoundaryAxis::R, true) => s1_center * ri + so1_center * zi,
        (BoundaryAxis::Corner, _) => s1_center * (ri + zi),
    };

    // Emit in the exact column order of boundary_cols: r-negative
    // standalone points, the z block (its offset-0 entry is the row's
    // own point, carrying the merged Robin/decay center term), then the
    // r-positive standalone points. The offset-0 weight of the
    // one-sided r rule merges into the center (`center_extra`), exactly
    // like the C center entries.
    let put = |v: f64, vals: &mut [f64], cursor: &mut usize| {
        vals[*cursor] = v;
        *cursor += 1;
    };
    let ki = |k: usize| k as i32;
    match axis {
        BoundaryAxis::Z => {
            for k in 0..5 {
                if roff + ki(k) < 0 && rw[k] != 0.0 {
                    put(rw[k] * ri * scale, vals, cursor);
                }
            }
            for k in 0..5 {
                let off = zoff + ki(k);
                if off < 0 {
                    put(zw[k] * zi * scale, vals, cursor);
                } else if off == 0 {
                    put((center + center_extra) * scale, vals, cursor);
                }
            }
            for k in 0..5 {
                if roff + ki(k) > 0 && rw[k] != 0.0 {
                    put(rw[k] * ri * scale, vals, cursor);
                }
            }
        }
        BoundaryAxis::R | BoundaryAxis::Corner => {
            for k in 0..5 {
                if roff + ki(k) < 0 && rw[k] != 0.0 {
                    put(rw[k] * ri * scale, vals, cursor);
                }
            }
            for k in 0..5 {
                let off = zoff + ki(k);
                if off < 0 && zw[k] != 0.0 {
                    put(zw[k] * zi * scale, vals, cursor);
                } else if off == 0 {
                    put((center + center_extra) * scale, vals, cursor);
                } else if zw[k] != 0.0 {
                    put(zw[k] * zi * scale, vals, cursor);
                }
            }
        }
    }
    if is_decay(gnum) {
        // dw/dxi * (rr * f + rr * psi) * (-w / chi) * scale at w_idx.
        let f = ri * dr_psi + zi * dz_psi + (rr * chi + l + 1.0) * psi_at(0, 0);
        put(
            params.dw_dxi() * (rr * f + rr * psi_at(0, 0)) * (-w / chi) * scale,
            vals,
            cursor,
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::initial::{initial_guess, InitialGuess};
    use rbs_core::mesh::Edge;

    fn smoke_params() -> ProblemParams {
        ProblemParams {
            l: 1,
            m: 1.0,
            xi: crate::omega::inverse_omega_calc(0.95, 1.0),
            q1: 1.0,
            q2: 1.0,
            fixed_phi: None,
        }
    }

    /// A uniform order-4 test grid with `n_cells` real cells per axis
    /// and steps 0.25 (`n_cells = N + 2` for `N` interior points).
    fn uniform_grid(n_cells: usize) -> Grid2d {
        Grid2d::uniform(n_cells, n_cells, 0.25, 0.25, Order::Four).expect("an order-4 test grid")
    }

    /// The fields of the smoke ansatz on `grid`.
    fn smoke_fields(grid: &Grid2d) -> FieldSet {
        initial_guess(grid, &InitialGuess::l1_smoke()).fields
    }

    /// The pattern walk must reproduce the C's `nnz_jacobian` counting
    /// formulas exactly (`src/csr.c`), including the asymmetric lambda
    /// row (`p_cs != p_sc`), plus the exact lambda rows' chain columns
    /// (NR-24), on square and non-square grids.
    #[test]
    fn pattern_counts_match_the_c_formula_plus_the_chain() {
        // N = 6 is the smallest grid an order-4 axis accepts (8 cells).
        let sizes = [
            (6usize, 6usize),
            (8, 8),
            (16, 16),
            (31, 31),
            (64, 64),
            (8, 16),
            (16, 8),
        ];
        for (nr, nz) in sizes {
            let grid = Grid2d::uniform(nr + 2, nz + 2, 0.25, 0.25, Order::Four).unwrap();
            let pattern = JacobianPattern::new(&grid, &smoke_params()).expect("order-4 pattern");
            assert_eq!(
                pattern.nnz(),
                nnz_jacobian_4th(nr, nz) + nnz_regularization_chain_4th(nr, nz),
                "nnz mismatch at N = ({nr}, {nz})"
            );
        }
    }

    /// The N=64 total is the oracle's logged value: the C prints
    /// `Non-zeros = 873619` for the smoke spec.
    #[test]
    fn oracle_n64_nnz_matches() {
        assert_eq!(nnz_jacobian_4th(64, 64), 873_619);
    }

    /// The assembled pattern satisfies the CSR contract (sorted rows,
    /// in-range, ascending columns).
    #[test]
    fn pattern_satisfies_the_csr_contract() {
        let grid = uniform_grid(8);
        let pattern = JacobianPattern::new(&grid, &smoke_params()).expect("order-4 pattern");
        let mut vals = vec![0.0; pattern.col_inds.len()];
        let mut assembler = Assembler::new(&grid).expect("order-4 assembler");
        let fields = smoke_fields(&grid);
        assembler
            .jacobian_values_into(&pattern, &fields, &smoke_params(), &mut vals)
            .expect("jacobian assembly");
        let csr = CsrMatrix {
            nrows: pattern.nrows,
            ncols: pattern.ncols,
            row_ptrs: pattern.row_ptrs.clone(),
            col_inds: pattern.col_inds.clone(),
            vals,
        };
        assert!(csr.validate().is_ok(), "CSR contract violated");
    }

    /// On parity-symmetric states (what the Newton iterates always are),
    /// the assembled Jacobian is the directional derivative of the
    /// assembled residual along symmetric perturbations: the gold
    /// standard cross-check of the whole assembly chain without the
    /// oracle binary.
    #[test]
    fn jacobian_is_the_residual_derivative_on_symmetric_states() {
        check_jacobian_fd_at_rich_state(false, false);
    }

    /// The same cross-check around a genuinely non-flat state: at the
    /// pure ansatz most quadratic Jacobian terms vanish identically
    /// (the metric fields are zero), so the flat-state check alone
    /// would not exercise the nonlinear sector that the real iterates
    /// live in.
    #[test]
    fn jacobian_is_the_residual_derivative_at_a_nonflat_state() {
        check_jacobian_fd_at_rich_state(true, false);
    }

    /// The same cross-check along a rough (white-noise, parity-even)
    /// perturbation. Before NR-24 the lambda rows folded the
    /// regularization chain at order `p` while the residual uses
    /// `order + 2`, and a rough perturbation exposed that gap at O(1);
    /// with the exact chain every row is the derivative of the residual
    /// for any symmetric direction, smooth or not.
    #[test]
    fn jacobian_is_the_residual_derivative_along_rough_perturbations() {
        check_jacobian_fd_at_rich_state(true, true);
    }

    fn check_jacobian_fd_at_rich_state(rich: bool, rough: bool) {
        let grid = uniform_grid(10);
        let params = smoke_params();
        let mut fields = smoke_fields(&grid);
        if rich {
            // Smooth, parity-even offsets on every field: nonzero
            // derivatives, nonzero cross terms. The ghosts are mirrored
            // by hand, axis first and then the equator, as the C does.
            let (nr, nz, g) = (grid.nr_total(), grid.nz_total(), grid.ghost());
            let wr = std::f64::consts::FRAC_PI_4;
            let amps = [0.05, 0.03, 0.04, 0.06, 0.02, 0.01];
            for (field, &amp) in Field::ALL.into_iter().zip(&amps) {
                let values = &mut fields[field];
                for i in g..nr {
                    let r = grid.rho().coordinate()[i];
                    for j in g..nz {
                        let z = grid.z().coordinate()[j];
                        let v = amp * (wr * r).cos() * (wr * z).cos();
                        values[grid.idx(i, j)] += v;
                    }
                }
                for i in 0..g {
                    for j in 0..nz {
                        values[grid.idx(i, j)] = values[grid.idx(2 * g - 1 - i, j)];
                    }
                }
                for i in 0..nr {
                    for j in 0..g {
                        values[grid.idx(i, j)] = values[grid.idx(i, 2 * g - 1 - j)];
                    }
                }
            }
        }
        let mut assembler = Assembler::new(&grid).expect("order-4 assembler");
        let jac = assembler
            .jacobian(&fields, &params)
            .expect("jacobian assembly");

        // A parity-even perturbation: random per-field amplitudes times
        // low-frequency cosines, or (rough) white noise of the same
        // size. J is the exact directional derivative along either
        // (the lambda rows build the order + 2 chain, NR-24).
        let dim = grid.dim();
        let (nr, nz, g) = (grid.nr_total(), grid.nz_total(), grid.ghost());
        let mut e = vec![0.0; GNUM * dim + 1];
        let mut seed = 0x1234_5678_u64;
        let mut next = || {
            // xorshift64*: deterministic pseudo-randoms in [0, 1).
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed >> 11) as f64 / (1u64 << 53) as f64
        };
        let wr = std::f64::consts::FRAC_PI_4;
        let wz = std::f64::consts::FRAC_PI_4;
        for k in 0..GNUM {
            let amp = 1e-3 * next();
            for i in g..nr {
                let r = grid.rho().coordinate()[i];
                for j in g..nz {
                    let z = grid.z().coordinate()[j];
                    e[k * dim + grid.idx(i, j)] = if rough {
                        1e-3 * (2.0 * next() - 1.0)
                    } else {
                        amp * (wr * r).cos() * (wz * z).cos()
                    };
                }
            }
            // Mirror into ghosts: axis, equator (corner follows).
            for i in 0..g {
                for j in 0..nz {
                    e[k * dim + grid.idx(i, j)] = e[k * dim + grid.idx(2 * g - 1 - i, j)];
                }
            }
            for i in 0..nr {
                for j in 0..g {
                    e[k * dim + grid.idx(i, j)] = e[k * dim + grid.idx(i, 2 * g - 1 - j)];
                }
            }
        }

        // The assembled Jacobian is the derivative of the rescale-free
        // residual; the assembled residual carries `rescale = -1`, so
        // the comparison flips the Jacobian's product.
        let jac_e = jac.matvec(&e);
        let neg_jac_e: Vec<f64> = jac_e.iter().map(|v| -v).collect();
        let eps = 1e-6;
        let mut fields_plus = fields.clone();
        let mut fields_minus = fields.clone();
        for idx in 0..GNUM * dim {
            fields_plus.as_mut_slice()[idx] += eps * e[idx];
            fields_minus.as_mut_slice()[idx] -= eps * e[idx];
        }
        let f_plus = assembler
            .residual(&fields_plus, &params)
            .expect("residual assembly");
        let f_minus = assembler
            .residual(&fields_minus, &params)
            .expect("residual assembly");

        // Every row: the assembled Jacobian must be the central
        // difference to FD noise. The lambda rows are tracked
        // separately only to report them (before NR-24 they carried
        // the regularization-chain order gap: worst 3.9e-4 flat and
        // 7.1e-4 rich, against a 1e-2 tolerance).
        let mut worst_plain = 0.0_f64;
        let mut worst_plain_row = 0usize;
        let mut worst_lambda = 0.0_f64;
        let mut worst_lambda_row = 0usize;
        for row in 0..GNUM * dim {
            let fd = (f_plus[row] - f_minus[row]) / (2.0 * eps);
            let dev = (neg_jac_e[row] - fd).abs() / (fd.abs() + neg_jac_e[row].abs() + 1e-12);
            if row < 5 * dim {
                if dev > worst_plain {
                    worst_plain = dev;
                    worst_plain_row = row;
                }
            } else if dev > worst_lambda {
                worst_lambda = dev;
                worst_lambda_row = row;
            }
        }
        if std::env::var("RBS_FD_DEBUG").is_ok() {
            let (r, idx) = (worst_plain_row / dim, worst_plain_row % dim);
            println!(
                "plain worst {worst_plain:.3e} at row {worst_plain_row} (field {r}, i={}, j={})",
                idx / nz,
                idx % nz
            );
            println!(
                "  jac_e={:.6e} fd={:.6e}",
                neg_jac_e[worst_plain_row],
                (f_plus[worst_plain_row] - f_minus[worst_plain_row]) / (2.0 * eps)
            );
            let (r, idx) = (worst_lambda_row / dim, worst_lambda_row % dim);
            println!(
                "lambda worst {worst_lambda:.3e} at field {r}, i={}, j={}",
                idx / nz,
                idx % nz
            );
        }
        // Tolerances: at the flat ansatz the central difference runs at
        // FD noise (1e-6); at the rich state the residual is two
        // decades larger and the FD rounding floor rises to ~1e-4 — a
        // real Jacobian bug shows up at O(1), not at either floor. The
        // lambda rows now share the plain rows' floors (measured worst,
        // NR-24: 4.2e-8 flat, 6.6e-6 rich, 8.6e-8 rough; the rough
        // perturbation showed the old order-p fold at 1.0).
        let (plain_tol, lambda_tol) = if rich { (5e-4, 5e-4) } else { (1e-6, 1e-6) };
        assert!(
            worst_plain < plain_tol,
            "plain rows: worst relative deviation {worst_plain} at row {worst_plain_row}"
        );
        assert!(
            worst_lambda < lambda_tol,
            "lambda rows: worst relative deviation {worst_lambda}"
        );
    }

    /// The beyond-ghost fold redirects only virtual indices `m < 0`
    /// (the brief's cases: ghost columns `m >= 0` pass through).
    #[test]
    fn column_index_only_redirects_virtual_indices() {
        assert_eq!(column_index(-1, 3, Parity::Even), (6, 1.0));
        assert_eq!(column_index(-1, 3, Parity::Odd), (6, -1.0));
        assert_eq!(column_index(0, 2, Parity::Even), (0, 1.0));
        assert_eq!(column_index(5, 2, Parity::Even), (5, 1.0));
        assert_eq!(column_index(-1, 2, Parity::Even), (4, 1.0));
    }

    /// An order-6 stencil on an order-4 ghost width reaches the
    /// virtual index `m = -1` (row `i = 2`, offset `-3`): that point
    /// folds onto its mirror column (and merges by addition with the
    /// point at offset `+2`, which lands on the same column). This is
    /// the `m < 0` helper NR-24's `p + 2` composition needs; at
    /// order 4 the fold is the identity.
    #[test]
    fn order_six_stencil_reaching_virtual_index_folds_and_merges() {
        let first = Stencils::for_order(Derivative::First, Order::Six).unwrap();
        let second = Stencils::for_order(Derivative::Second, Order::Six).unwrap();
        let emits = StencilEmits::build(&first, &second);
        // Row 0, source field 0, at (i, j) = (2, 5) on a 12-wide grid
        // with ghost 2: offset -3 on rho is the virtual index -1.
        let merged = merged_emits(&emits, StencilClass::Cc, 0, 2, 5, 12, 2, 144);
        let folded_col = 4 * 12 + 5;
        let entry = merged
            .iter()
            .find(|e| e.col == folded_col)
            .expect("the folded column carries an entry");
        let weight_at = |rules: &Stencils, offset: i32| {
            rules
                .interior()
                .iter()
                .find(|(s, _)| *s == offset)
                .map(|(_, w)| w)
                .expect("offset in the order-6 interior rule")
        };
        // Slot 1 (first rho derivative): offsets -3 (folded, sign +1)
        // and +2 (direct) both land on column i = 4.
        let expected_first = weight_at(&first, -3) + weight_at(&first, 2);
        assert!(
            (entry.w[1] - expected_first).abs() <= 1e-15 * expected_first.abs().max(1.0),
            "folded slot-1 weight is {:e}, expected {expected_first:e}",
            entry.w[1]
        );
        let expected_second = weight_at(&second, -3) + weight_at(&second, 2);
        assert!(
            (entry.w[3] - expected_second).abs() <= 1e-15 * expected_second.abs().max(1.0),
            "folded slot-3 weight is {:e}, expected {expected_second:e}",
            entry.w[3]
        );
    }

    /// The Jacobian API returns its errors instead of panicking.
    #[test]
    fn jacobian_errors_are_returned() {
        let params = smoke_params();
        let grid_12 = uniform_grid(10);
        let mut assembler_12 = Assembler::new(&grid_12).unwrap();
        let pattern_12 = JacobianPattern::new(&grid_12, &params).unwrap();
        let fields_12 = FieldSet::zeros(&grid_12);
        // (a) A values slice one shorter than the pattern's nnz.
        let mut short = vec![0.0; pattern_12.nnz() - 1];
        assert!(matches!(
            assembler_12.jacobian_values_into(&pattern_12, &fields_12, &params, &mut short),
            Err(AssemblyError::Length { .. })
        ));
        // (b) A pattern built for totals 12 with an assembler for totals 14.
        let grid_14 = uniform_grid(12);
        let mut assembler_14 = Assembler::new(&grid_14).unwrap();
        let fields_14 = FieldSet::zeros(&grid_14);
        let mut vals = vec![0.0; pattern_12.nnz()];
        assert!(matches!(
            assembler_14.jacobian_values_into(&pattern_12, &fields_14, &params, &mut vals),
            Err(AssemblyError::PatternMismatch { .. })
        ));
        // (c) A fixed-phi anchor outside the interior grid.
        let bad_params = ProblemParams {
            fixed_phi: Some((0, 0)),
            ..smoke_params()
        };
        assert!(matches!(
            JacobianPattern::new(&grid_12, &bad_params),
            Err(AssemblyError::FixedPhiOutsideInterior { .. })
        ));
        // (d) An order-6 grid.
        let rho_6 = Axis::new(
            12,
            CoreMap::Uniform { step: 0.25 },
            Edge::Symmetry,
            Edge::Outer,
            Order::Six,
        )
        .unwrap();
        let z_6 = Axis::new(
            12,
            CoreMap::Uniform { step: 0.25 },
            Edge::Symmetry,
            Edge::Outer,
            Order::Six,
        )
        .unwrap();
        let grid_6 = Grid2d::new(rho_6, z_6, Order::Six).unwrap();
        assert!(matches!(
            JacobianPattern::new(&grid_6, &params),
            Err(AssemblyError::UnsupportedOrder(_))
        ));
    }

    /// The regularization chain's rows are the derivative of the
    /// residual's own auxiliary pipeline ([`regularization_auxiliaries`])
    /// at every grid order, 2 to 8 (the chain runs at 4 to 10): the axis
    /// mirror merges, the virtual folds `m < 0`, the kept ghost columns
    /// and the outer closures included. The assembler itself is order-4
    /// only; this is the order-generic half of NR-24's FD acceptance.
    #[test]
    fn regularization_chain_is_the_derivative_at_every_order() {
        for order in [Order::Two, Order::Four, Order::Six, Order::Eight] {
            let grid = Grid2d::uniform(16, 12, 0.25, 0.25, order).unwrap();
            let derivatives = Derivatives::new(&grid).unwrap();
            let chain =
                RegularizationChain::new(derivatives.first_raised(), grid.nr_total(), grid.ghost());
            let (nr, nz, g, dim) = (grid.nr_total(), grid.nz_total(), grid.ghost(), grid.dim());
            let mut seed = 0x9e37_79b9_7f4a_7c15_u64;
            let mut next = || {
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                (seed >> 11) as f64 / (1u64 << 53) as f64
            };
            // A smooth, non-flat state and a rough perturbation, both
            // parity-even with mirrored ghosts.
            let mut fields = FieldSet::zeros(&grid);
            let mut e = FieldSet::zeros(&grid);
            for (k, field) in Field::ALL.into_iter().enumerate() {
                for i in g..nr {
                    let r = grid.rho().coordinate()[i];
                    for j in g..nz {
                        let z = grid.z().coordinate()[j];
                        let idx = grid.idx(i, j);
                        fields[field][idx] =
                            0.1 * (k as f64 + 1.0) * (-0.1 * (r * r + z * z)).exp();
                        e[field][idx] = 2.0 * next() - 1.0;
                    }
                }
            }
            fields.fill_ghosts(&grid).unwrap();
            e.fill_ghosts(&grid).unwrap();

            let run = |state: &FieldSet| {
                let mut scratch = vec![0.0; dim];
                let mut aux = vec![0.0; AUX_COLS * dim];
                let mut aux_d_rho = vec![0.0; AUX_COLS * dim];
                regularization_auxiliaries(
                    &derivatives,
                    state,
                    &mut scratch,
                    &mut aux,
                    &mut aux_d_rho,
                )
                .unwrap();
                (aux, aux_d_rho)
            };
            let (aux, _) = run(&fields);
            let eps = 1e-6;
            let shifted = |sign: f64| {
                let mut state = fields.clone();
                for (v, d) in state.as_mut_slice().iter_mut().zip(e.as_slice()) {
                    *v += sign * eps * d;
                }
                run(&state).1
            };
            let (plus, minus) = (shifted(1.0), shifted(-1.0));

            for (a, spec) in AUXILIARIES.iter().enumerate() {
                let range = a * dim..(a + 1) * dim;
                let fd: Vec<f64> = plus[range.clone()]
                    .iter()
                    .zip(&minus[range.clone()])
                    .map(|(p, m)| (p - m) / (2.0 * eps))
                    .collect();
                let scale = fd.iter().fold(0.0_f64, |s, v| s.max(v.abs()));
                let mut worst = 0.0_f64;
                for i in g..nr {
                    for j in g..nz {
                        let mut product = 0.0;
                        chain.row_partials(
                            &grid,
                            a,
                            i,
                            j,
                            &fields[spec.field],
                            &aux[range.clone()],
                            |n, partial| product += partial * e[spec.field][grid.idx(n, j)],
                        );
                        let dev = (product - fd[grid.idx(i, j)]).abs() / scale;
                        worst = worst.max(dev);
                    }
                }
                // Measured worst (debug, NR-24): 2.6e-11 over all orders
                // and both auxiliaries, the FD rounding floor.
                assert!(
                    worst < 1e-9,
                    "order {order:?}, auxiliary {a}: worst deviation {worst:.3e} of scale {scale:.3e}"
                );
            }
        }
    }

    /// On a sinh-mapped grid, the interior stencil rows of the
    /// Jacobian are the residual derivative: this exercises the
    /// mapped `D1 = a_rho (P1 iota - P3 kappa)` and
    /// `D3 = a_rhorho P3 iota^2` terms, which are `iota = 1`,
    /// `kappa = 0` on every uniform guard grid. The public fill
    /// refuses mapped grids (their boundary rows are uniform-only,
    /// S4), so the product uses the unguarded inner fill and the
    /// comparison skips its boundary rows.
    #[test]
    fn interior_jacobian_is_the_residual_derivative_on_a_mapped_grid() {
        let map = CoreMap::Sinh {
            scale: 1.0,
            width: 0.5,
        };
        let rho = Axis::new(12, map, Edge::Symmetry, Edge::Outer, Order::Four).unwrap();
        let z = Axis::new(12, map, Edge::Symmetry, Edge::Outer, Order::Four).unwrap();
        let grid = Grid2d::new(rho, z, Order::Four).unwrap();
        let params = smoke_params();
        let ghost = grid.ghost();
        let (nr, nz) = (grid.nr_total(), grid.nz_total());
        let dim = grid.dim();
        let wr = std::f64::consts::FRAC_PI_4;
        let wz = std::f64::consts::FRAC_PI_4;
        // A smooth, parity-even state with ghosts filled.
        let amps = [0.05, 0.03, 0.04, 0.06, 0.02, 0.01];
        let mut fields = FieldSet::zeros(&grid);
        for (k, &amp) in amps.iter().enumerate() {
            let field = Field::ALL[k];
            for i in ghost..nr {
                let r = grid.rho().coordinate()[i];
                for j in ghost..nz {
                    let zc = grid.z().coordinate()[j];
                    fields[field][grid.idx(i, j)] = amp * (wr * r).cos() * (wz * zc).cos();
                }
            }
        }
        fields.fill_ghosts(&grid).unwrap();
        // A smooth, parity-even perturbation with ghosts filled.
        let mut seed = 0x1234_5678_u64;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed >> 11) as f64 / (1u64 << 53) as f64
        };
        let mut e_fields = FieldSet::zeros(&grid);
        for k in 0..GNUM {
            let amp_e = 1e-3 * next();
            let field = Field::ALL[k];
            for i in ghost..nr {
                let r = grid.rho().coordinate()[i];
                for j in ghost..nz {
                    let zc = grid.z().coordinate()[j];
                    e_fields[field][grid.idx(i, j)] = amp_e * (wr * r).cos() * (wz * zc).cos();
                }
            }
        }
        e_fields.fill_ghosts(&grid).unwrap();
        let mut e = vec![0.0; GNUM * dim + 1];
        e[..GNUM * dim].copy_from_slice(e_fields.as_slice());

        let pattern = JacobianPattern::new(&grid, &params).unwrap();
        let mut assembler = Assembler::new(&grid).unwrap();
        let mut vals = vec![0.0; pattern.nnz()];
        assembler
            .jacobian_values_into_inner(&pattern, &fields, &params, &mut vals)
            .unwrap();
        let jac = CsrMatrix {
            nrows: pattern.nrows,
            ncols: pattern.ncols,
            row_ptrs: pattern.row_ptrs.clone(),
            col_inds: pattern.col_inds.clone(),
            vals,
        };
        let jac_e = jac.matvec(&e);

        let eps = 1e-6;
        let mut fields_plus = fields.clone();
        let mut fields_minus = fields.clone();
        for idx in 0..GNUM * dim {
            fields_plus.as_mut_slice()[idx] += eps * e[idx];
            fields_minus.as_mut_slice()[idx] -= eps * e[idx];
        }
        let f_plus = assembler.residual(&fields_plus, &params).unwrap();
        let f_minus = assembler.residual(&fields_minus, &params).unwrap();

        // Only the stencil rows of fields 0..=4: on those rows the
        // Jacobian is the exact directional derivative (the lambda
        // rows carry the order-gap slack of the FD tests, and the
        // unguarded fill's boundary rows are uniform-only).
        let mut worst = 0.0_f64;
        let mut worst_row = 0usize;
        let mut worst_jac_e = 0.0_f64;
        let mut worst_fd = 0.0_f64;
        let mut checked = 0usize;
        for plan in &pattern.plan {
            if !matches!(plan.kind, RowKind::Stencil { .. }) {
                continue;
            }
            let row = plan.row;
            if row >= 5 * dim {
                continue;
            }
            checked += 1;
            let fd = -((f_plus[row] - f_minus[row]) / (2.0 * eps));
            let dev = (jac_e[row] - fd).abs() / (fd.abs() + jac_e[row].abs() + 1e-12);
            if dev > worst {
                worst = dev;
                worst_row = row;
                worst_jac_e = jac_e[row];
                worst_fd = fd;
            }
        }
        assert!(checked > 0, "no stencil rows were checked");
        // Measured worst (printed temporarily with --nocapture during
        // the review follow-up, debug and release alike):
        // 2.0583723773556496e-4 at row 642, where jac_e and fd are both
        // about -7.04e-8. The 1e-7 cap suggested by the review is
        // unattainable for this relative metric: the FD absolute noise
        // is ~3e-11 (residual values ~1e-3 with eps = 1e-6), so rows
        // whose directional derivative nearly cancels show relative
        // deviations up to ~2e-4, and 253 of the 605 checked rows are
        // above 1e-7. The bound is therefore the measured worst
        // rounded up to one significant figure, 3e-4, tighter than the
        // 5e-4 copied from the rich FD test.
        let (worst_field, worst_cell) = (worst_row / dim, worst_row % dim);
        assert!(
            worst < 3e-4,
            "mapped stencil rows: worst relative deviation {worst} at row \
             {worst_row} (field {worst_field}, i={}, j={}); jac_e={worst_jac_e:e}, \
             fd={worst_fd:e}",
            worst_cell / nz,
            worst_cell % nz
        );
    }
}
