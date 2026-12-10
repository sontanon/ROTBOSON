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
//! column `dw/dxi * dF/dw`. Boundary rows are the direct
//! Robin/decay formulas of `src/csr_robin.c` / `src/csr_exp_decay.c`; ghost
//! rows are the symmetry conditions of `src/csr_symmetry.c`; the closing
//! row is the omega constraint of `src/csr_omega_constraint.c`.

use std::collections::BTreeMap;

use rbs_core::derivative::{DerivativeError, Derivatives, Direction, JetComponent, Jets};
use rbs_core::field::{Field, FieldError, FieldSet as FieldSetV2, Parities, Parity as ParityV2};
use rbs_core::fields::FieldSet;
use rbs_core::grid::Grid2d;
use rbs_core::mesh::{Axis, Edge, Grid2d as Grid2dV2, GridError, Map as CoreMap};
use rbs_core::stencil::{Derivative, Order, Stencil1d, StencilError, Stencils};
use rbs_linalg::CsrMatrix;

use crate::generated::kernels::{
    jacobian_physical, residual_boundary, residual_physical, BoundaryPoint, JetPoint, GNUM,
    JACOBIAN_STRUCTURE, JAC_COLS,
};

/// The C driver's residual sign convention (`rescale = -1` from
/// `src/main.c`).
pub const DRIVER_RESCALE: f64 = -1.0;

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

/// Everything that can go wrong in the v2 residual assembly.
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
    /// The transitional facade supports two ghost layers (order 4) only.
    #[error("transitional facade supports ghost=2 (order 4), got {0}")]
    UnsupportedGhost(usize),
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

/// The v2-native residual assembler: [`Derivatives::jets_into`] for the
/// physical jets, the `order + 2` regularization auxiliaries through
/// [`Derivatives::derivative_into`], and the physical residual kernel
/// scaled by the local cell area ([`DRIVER_RESCALE`] times
/// `cell_area * R`, design doc D8).
#[derive(Debug, Clone)]
pub struct Assembler {
    /// The grid the assembler (and its derivative operator) was built for.
    grid: Grid2dV2,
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
    pub fn new(grid: &Grid2dV2) -> Result<Self, AssemblyError> {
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
    pub fn grid(&self) -> &Grid2dV2 {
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

    /// Assemble the residual of `fields` into `f` (field-major, length
    /// `GNUM * dim + 1`, the omega slot last), using the physical jets
    /// on the real cells, the `order + 2` auxiliaries for the lambda
    /// equation, and the Robin/decay boundary rows -- the v2 twin of
    /// the C `rhs` sweep.
    ///
    /// # Errors
    ///
    /// [`AssemblyError::Length`] if `f` does not have `GNUM * dim + 1`
    /// values, and the errors of the derivative sweeps otherwise.
    pub fn residual_into(
        &mut self,
        fields: &FieldSetV2,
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

        let (nr, nz, g) = (
            self.grid.nr_total(),
            self.grid.nz_total(),
            self.grid.ghost(),
        );
        let raised = self.grid.order().accuracy().raised_by(2)?;

        // Regularization auxiliaries: order + 2 radial derivatives of
        // log(alpha) and log(h), rescaled into Dr(alpha)/r and Dr(H)/r
        // (the `REGULARIZATION_AUXILIARIES` block of `src/rhs.c`). Only
        // the real cells are rescaled (the v1 loop covered the ghosts
        // too); the v2 sweeps never read auxiliary ghosts.
        self.derivatives.derivative_into(
            Direction::Rho,
            Derivative::First,
            raised,
            Field::LogAlpha.parities(),
            &fields[Field::LogAlpha],
            &mut self.scratch,
        )?;
        for i in g..nr {
            let r = self.grid.rho().coordinate()[i];
            for j in g..nz {
                let idx = self.grid.idx(i, j);
                // u6 = alpha * (Dr(log alpha) / r).
                self.aux[idx] = self.scratch[idx] * fields[Field::LogAlpha][idx].exp() / r;
            }
        }
        self.derivatives.derivative_into(
            Direction::Rho,
            Derivative::First,
            raised,
            Field::LogH.parities(),
            &fields[Field::LogH],
            &mut self.scratch,
        )?;
        for i in g..nr {
            let r = self.grid.rho().coordinate()[i];
            for j in g..nz {
                let idx = self.grid.idx(i, j);
                // u7 = 2H * (Dr(log h) / r).
                self.aux[dim + idx] =
                    self.scratch[idx] * 2.0 * (2.0 * fields[Field::LogH][idx]).exp() / r;
            }
        }
        // The auxiliary as a function is even (odd derivative times the
        // odd `1/r`), hence the even/even input parity.
        let aux_parities = Parities {
            rho: ParityV2::Even,
            z: ParityV2::Even,
        };
        for k in 0..2 {
            self.derivatives.derivative_into(
                Direction::Rho,
                Derivative::First,
                raised,
                aux_parities,
                &self.aux[k * dim..(k + 1) * dim],
                &mut self.aux_d_rho[k * dim..(k + 1) * dim],
            )?;
        }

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
        // (the v1 order).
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
        fields: &FieldSetV2,
        params: &ProblemParams,
    ) -> Result<Vec<f64>, AssemblyError> {
        let mut f = vec![0.0; GNUM * self.grid.dim() + 1];
        self.residual_into(fields, params, &mut f)?;
        Ok(f)
    }

    /// Assemble the Jacobian values for `fields` into `vals` (parallel
    /// to `pattern.col_inds`), the v2 twin of `csr_gen_jacobian`:
    /// physical jets through [`jacobian_physical`], the analytic
    /// order-`p` lambda chain folded by that kernel (so the lambda
    /// rows stay C-like -- making them exact is NR-24), the transpose
    /// chain rule onto the `Stencils` weights, and the C boundary rows.
    /// The Jacobian carries no [`DRIVER_RESCALE`] (the residual does);
    /// the omega column is scaled by `dw/dxi` exactly once. Ghost
    /// columns and Sym rows are kept exactly as the C emits them (owner
    /// decision 2026-12-09); the generic fold only redirects virtual
    /// indices `m < 0`, which no order-4 stencil reaches.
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
        fields: &FieldSetV2,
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
        fields: &FieldSetV2,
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
        // The decay rows sample psi directly along the boundary rules, which reach
        // the ghost cells near the symmetry edges: read a ghost-filled copy, so the
        // v2 contract (input ghosts are never read) holds here too.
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
                    self.stencil_row_values(pattern, class, gnum, i, j, params, vals, &mut cursor);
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
    /// point's scaled partials through its merged weights.
    #[allow(clippy::too_many_arguments)]
    fn stencil_row_values(
        &self,
        pattern: &JacobianPattern,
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
        let jac = jacobian_physical(&point);
        // Per source field, the scaled partials `D_k`: the
        // transpose of `u_rho = iota * h^-1 * sum w1 u` and
        // `u_rhorho = iota^2 * h^-2 * sum w2 u - kappa *
        // h^-1 * sum w1 u` (likewise on z), times the cell
        // area -- the exact analogue of the old subtype
        // kernel's pre-scaled columns.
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
        for merged in merged_emits(&pattern.emits, class, gnum, i, j, nz, ghost, dim) {
            let g = merged.col / dim;
            let mut v = 0.0;
            for k in 0..5 {
                if merged.w[k] != 0.0 {
                    v += merged.w[k] * scaled[g][k];
                }
            }
            vals[*cursor] = v;
            *cursor += 1;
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
        fields: &FieldSetV2,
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

/// The v2 grid with the same totals, steps, and ghost layers as the v1
/// `grid` (which is exactly a uniform order-4 grid: `n_cells = total -
/// ghost` on each axis).
///
/// # Errors
///
/// [`AssemblyError::UnsupportedGhost`] unless `ghost == 2`, and the
/// errors of building the v2 axes/grid otherwise (in particular fewer
/// than 8 cells per axis).
pub fn uniform_grid_from_v1(grid: &Grid2d) -> Result<Grid2dV2, AssemblyError> {
    if grid.ghost() != 2 {
        return Err(AssemblyError::UnsupportedGhost(grid.ghost()));
    }
    let rho = Axis::new(
        grid.nr_total() - 2,
        CoreMap::Uniform { step: grid.dr() },
        Edge::Symmetry,
        Edge::Outer,
        Order::Four,
    )?;
    let z = Axis::new(
        grid.nz_total() - 2,
        CoreMap::Uniform { step: grid.dz() },
        Edge::Symmetry,
        Edge::Outer,
        Order::Four,
    )?;
    Ok(Grid2dV2::new(rho, z, Order::Four)?)
}

/// Transitional v1 facade conversion (deleted in NR-23 after NR-22a):
/// the v1 signatures are infallible, so a conversion failure panics
/// here instead of propagating.
///
/// # Panics
///
/// Panics with the underlying [`AssemblyError`]: for example a v1
/// grid that cannot be represented at order 4, or buffers built for
/// another grid.
#[track_caller]
fn facade<T>(result: Result<T, AssemblyError>) -> T {
    match result {
        Ok(v) => v,
        Err(e) => panic!("transitional v1 facade: {e}"),
    }
}

/// Reusable workspace behind the transitional v1 facade: the v2
/// assembler plus the fields copied into its layout (deleted in NR-23
/// after NR-22a moves the callers).
#[derive(Debug, Clone)]
pub struct Workspace {
    /// The v2 assembler behind the transitional v1 facade.
    assembler: Assembler,
    /// The current fields copied into v2 layout for `assembler`.
    fields_v2: FieldSetV2,
}

impl Workspace {
    /// Allocate a workspace for `grid`.
    ///
    /// # Panics
    ///
    /// Panics through the transitional v1 facade if `grid` cannot be
    /// represented at order 4 (ghost != 2, or fewer than 8 cells per
    /// axis -- see [`uniform_grid_from_v1`]).
    #[must_use]
    pub fn new(grid: &Grid2d) -> Self {
        let assembler =
            facade(uniform_grid_from_v1(grid).and_then(|grid_v2| Assembler::new(&grid_v2)));
        let fields_v2 = FieldSetV2::zeros(assembler.grid());
        Self {
            assembler,
            fields_v2,
        }
    }
}

/// Copy v1 `fields` into the workspace's v2 layout (identical layouts).
///
/// # Errors
///
/// [`AssemblyError::Length`] if `fields` was built for a different grid.
fn copy_into_v2(fields: &FieldSet, into: &mut FieldSetV2) -> Result<(), AssemblyError> {
    let (source, target) = (fields.as_slice(), into.as_mut_slice());
    if source.len() != target.len() {
        return Err(AssemblyError::Length {
            what: "facade fields",
            expected: target.len(),
            actual: source.len(),
        });
    }
    target.copy_from_slice(source);
    Ok(())
}

/// Assemble the global residual (the `rhs` port), field-major like the C
/// `f` array with the omega slot last: length `GNUM * dim + 1`,
/// `f[w_idx] = 0`.
///
/// Transitional v1 facade: copies `fields` into the v2 layout of the
/// workspace's [`Assembler`] (one memcpy -- the layouts are identical)
/// and routes through the v2 residual assembly (deleted in NR-23 after
/// NR-22a moves the callers).
///
/// # Panics
///
/// Panics through the transitional facade if the v2 assembly fails (see
/// [`uniform_grid_from_v1`]); `ws` must have been built for `grid`.
#[must_use]
pub fn assemble_residual(
    grid: &Grid2d,
    fields: &FieldSet,
    params: &ProblemParams,
    ws: &mut Workspace,
) -> Vec<f64> {
    facade(copy_into_v2(fields, &mut ws.fields_v2));
    let mut f = vec![0.0; GNUM * grid.dim() + 1];
    facade(ws.assembler.residual_into(&ws.fields_v2, params, &mut f));
    f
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
fn column_index(m: isize, ghost: usize, parity: ParityV2) -> (usize, f64) {
    if m >= 0 {
        (m as usize, 1.0)
    } else {
        let mirror = 2 * ghost as isize - 1 - m;
        (mirror as usize, parity.sign())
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
/// [`Assembler::jacobian_values_into`] (the v2 path) or
/// [`assemble_jacobian_values`] (the facade).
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
    /// Radial points, ghosts included.
    nr_total: usize,
    /// Axial points, ghosts included.
    nz_total: usize,
    /// Ghost layer count.
    ghost: usize,
}

impl JacobianPattern {
    /// Build the pattern for the v2 `grid` and `params` (the omega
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
    pub fn new(grid: &Grid2dV2, params: &ProblemParams) -> Result<Self, AssemblyError> {
        if grid.order() != Order::Four {
            return Err(AssemblyError::UnsupportedOrder(grid.order()));
        }
        let first = Stencils::for_order(Derivative::First, Order::Four)?;
        let second = Stencils::for_order(Derivative::Second, Order::Four)?;
        build_pattern(
            grid.nr_total(),
            grid.nz_total(),
            grid.ghost(),
            &first,
            &second,
            params,
        )
    }

    /// Build the pattern for the v1 `grid` and `params` (the omega
    /// constraint column comes from `params.fixed_phi`).
    ///
    /// Transitional v1 facade: the pattern is built from the grid
    /// totals and the `Stencils` alone -- no v2 [`Grid2dV2`] is
    /// constructed, so tiny grids the v2 grid would reject (fewer
    /// than 8 cells per axis) still build their counts.
    ///
    /// # Panics
    ///
    /// Panics through the transitional facade if the fixed-phi anchor
    /// lies outside the interior (see [`facade`]).
    #[must_use]
    pub fn build(grid: &Grid2d, params: &ProblemParams) -> Self {
        let first = facade(
            Stencils::for_order(Derivative::First, Order::Four).map_err(AssemblyError::from),
        );
        let second = facade(
            Stencils::for_order(Derivative::Second, Order::Four).map_err(AssemblyError::from),
        );
        facade(build_pattern(
            grid.nr_total(),
            grid.nz_total(),
            grid.ghost(),
            &first,
            &second,
            params,
        ))
    }

    /// Stored entries (the C `nnz`).
    #[must_use]
    pub fn nnz(&self) -> usize {
        self.col_inds.len()
    }
}

/// Build a pattern from grid totals alone: the one internal builder
/// behind both [`JacobianPattern::new`] (v2 grid) and the facade
/// [`JacobianPattern::build`] (v1 totals, no v2 grid constructed).
/// The emit weights come from `stencils`; the row classification and
/// boundary offsets are the C order-4 ones, which is why the public
/// builders refuse other orders.
fn build_pattern(
    nr_total: usize,
    nz_total: usize,
    ghost: usize,
    first: &Stencils,
    second: &Stencils,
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
                let cols = row_columns(&emits, kind, gnum, i, j, dim, nz_total, ghost, w_idx);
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
        nr_total,
        nz_total,
        ghost,
    })
}

/// The column list of one row, in the C emit order.
fn row_columns(
    emits: &StencilEmits,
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
            let mut cols: Vec<usize> = merged_emits(emits, class, gnum, i, j, nz_total, ghost, dim)
                .iter()
                .map(|e| e.col)
                .collect();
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

/// Refresh the Jacobian values for `fields` into `vals` (parallel to
/// [`JacobianPattern::col_inds`]), the `csr_gen_jacobian` port. The
/// pattern is fixed; only values change between iterates.
///
/// Transitional v1 facade: copies `fields` into the workspace's v2
/// layout and routes through [`Assembler::jacobian_values_into`]
/// (the workspace's grid is the one `grid` was converted from at
/// [`Workspace::new`], and the pattern's dims are checked against it
/// there). `grid` is unused; the workspace carries its own grid.
///
/// # Panics
///
/// Panics through the transitional facade if the v2 assembly fails
/// (see [`uniform_grid_from_v1`]).
pub fn assemble_jacobian_values(
    pattern: &JacobianPattern,
    _grid: &Grid2d,
    fields: &FieldSet,
    params: &ProblemParams,
    ws: &mut Workspace,
    vals: &mut [f64],
) {
    facade(copy_into_v2(fields, &mut ws.fields_v2));
    facade(
        ws.assembler
            .jacobian_values_into(pattern, &ws.fields_v2, params, vals),
    );
}

/// Assemble the full Jacobian (pattern + values) in one call -- the
/// `csr_gen_jacobian` convenience form used by tests and one-shot
/// drivers; the Newton loop keeps the pattern across iterations.
#[must_use]
pub fn assemble_jacobian(
    grid: &Grid2d,
    fields: &FieldSet,
    params: &ProblemParams,
    ws: &mut Workspace,
) -> CsrMatrix {
    let pattern = JacobianPattern::build(grid, params);
    let mut vals = vec![0.0; pattern.col_inds.len()];
    assemble_jacobian_values(&pattern, grid, fields, params, ws, &mut vals);
    CsrMatrix {
        nrows: pattern.nrows,
        ncols: pattern.ncols,
        row_ptrs: pattern.row_ptrs.clone(),
        col_inds: pattern.col_inds.clone(),
        vals,
    }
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
    grid: &Grid2dV2,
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

/// The verbatim pre-v2 (v1) assembly, kept only as the entrywise
/// reference for the tests below: self-contained copies of the old
/// `Workspace::recompute` (over `rbs_core::diff`), the old emit
/// construction from the `stencils.rs` tables, the hand-extracted
/// `JAC_NZ` table, `step_scale`, and the old `jacobian_subtypes`
/// scatter. Deleted in NR-23 together with the residual reference.
#[cfg(test)]
mod reference_v1 {
    use super::{
        ias, is_decay, BoundaryAxis, ProblemParams, RowKind, StencilClass, DRIVER_RESCALE,
    };
    use crate::generated::kernels::{
        jacobian_subtypes, residual_boundary, residual_interior, BoundaryPoint, JacobianPoint,
        ResidualPoint, GNUM, JAC_COLS,
    };
    use rbs_core::diff::{diff1r, diff1z, diff2r, diff2z, Parity};
    use rbs_core::fields::{FieldSet, NUM_FIELDS};
    use rbs_core::grid::Grid2d;
    use rbs_core::stencils::{
        stencil_4th_cc, stencil_4th_cs, stencil_4th_sc, stencil_4th_ss, StencilPoint, NUM_SUBTYPES,
    };

    /// Structural nonzeros of the subtype Jacobian rows (the copy of
    /// the table the v2 assembly replaced with `JACOBIAN_STRUCTURE`).
    pub(super) const JAC_NZ: [[bool; JAC_COLS]; GNUM] = [
        [
            true, true, true, true, true, true, true, true, false, false, true, true, true, false,
            false, true, false, false, false, false, true, false, false, false, false, false,
            false, false, false, false, true,
        ], // residual 0
        [
            false, true, true, false, false, true, true, true, true, true, true, true, true, false,
            false, true, false, false, false, false, true, false, false, false, false, false,
            false, false, false, false, true,
        ], // residual 1
        [
            true, true, true, false, false, false, true, true, false, false, true, true, true,
            true, true, true, false, false, false, false, true, false, false, false, false, false,
            false, false, false, false, false,
        ], // residual 2
        [
            true, true, true, false, false, true, true, true, false, false, true, true, true,
            false, false, true, false, false, true, true, true, true, true, false, false, false,
            false, false, false, false, true,
        ], // residual 3
        [
            true, true, true, false, false, true, false, false, false, false, true, true, true,
            false, false, true, false, false, false, false, true, true, true, true, true, true,
            false, false, false, false, true,
        ], // residual 4
        [
            true, true, true, true, false, false, true, true, false, false, true, true, true, true,
            false, false, false, false, false, false, true, true, false, false, false, true, true,
            true, true, true, false,
        ], // residual 5
    ];

    /// Fourth-order Fornberg weights of the old boundary rows
    /// (`csr_robin.c`): centered D1 (offsets -2..2), one-sided S1
    /// (offsets -4..0) and semi-onesided SO1 (offsets -3..1).
    const D1_4: [f64; 5] = [1.0 / 12.0, -2.0 / 3.0, 0.0, 2.0 / 3.0, -1.0 / 12.0];
    const S1_4: [f64; 5] = [0.25, -4.0 / 3.0, 3.0, -4.0, 25.0 / 12.0];
    const SO1_4: [f64; 5] = [-1.0 / 12.0, 0.5, -1.5, 5.0 / 6.0, 0.25];

    /// The old v1 derivative workspace: physical derivative grids of
    /// the six fields plus the two regularization auxiliaries.
    #[derive(Debug, Clone)]
    pub(super) struct ReferenceWorkspace {
        /// `Dr_u`: physical radial first derivatives, field-major.
        dr_u: Vec<f64>,
        /// `Dz_u`: physical axial first derivatives, field-major.
        dz_u: Vec<f64>,
        /// `Drr_u`: physical radial second derivatives, field-major.
        drr_u: Vec<f64>,
        /// `Dzz_u`: physical axial second derivatives, field-major.
        dzz_u: Vec<f64>,
        /// `u_aux`: the regularization auxiliaries `u6 = Dr(alpha)/r`
        /// and `u7 = Dr(H)/r` (order + 2, rescaled).
        u_aux: Vec<f64>,
        /// `Dr_u_aux`: radial derivatives of the auxiliaries.
        dr_u_aux: Vec<f64>,
        /// Scratch field for the order + 2 log-derivative pass.
        scratch: Vec<f64>,
    }

    impl ReferenceWorkspace {
        /// Allocate a reference workspace for `grid`.
        #[must_use]
        pub(super) fn new(grid: &Grid2d) -> Self {
            let dim = grid.dim();
            Self {
                dr_u: vec![0.0; NUM_FIELDS * dim],
                dz_u: vec![0.0; NUM_FIELDS * dim],
                drr_u: vec![0.0; NUM_FIELDS * dim],
                dzz_u: vec![0.0; NUM_FIELDS * dim],
                u_aux: vec![0.0; 2 * dim],
                dr_u_aux: vec![0.0; 2 * dim],
                scratch: vec![0.0; dim],
            }
        }

        /// Recompute all derivative grids for `fields` at `order`
        /// (the auxiliaries at `order + 2`, as in `src/rhs.c`) --
        /// the verbatim old `Workspace::recompute` body.
        #[allow(clippy::missing_panics_doc)]
        pub(super) fn recompute(&mut self, grid: &Grid2d, fields: &FieldSet, order: u32) {
            let dim = grid.dim();
            for k in 0..NUM_FIELDS {
                diff1r(
                    grid,
                    &mut self.dr_u[k * dim..(k + 1) * dim],
                    fields.field(k),
                    Parity::Even,
                    order,
                );
            }
            for k in 0..NUM_FIELDS {
                diff1z(
                    grid,
                    &mut self.dz_u[k * dim..(k + 1) * dim],
                    fields.field(k),
                    Parity::Even,
                    order,
                );
            }
            for k in 0..NUM_FIELDS {
                diff2r(
                    grid,
                    &mut self.drr_u[k * dim..(k + 1) * dim],
                    fields.field(k),
                    Parity::Even,
                    order,
                );
            }
            for k in 0..NUM_FIELDS {
                diff2z(
                    grid,
                    &mut self.dzz_u[k * dim..(k + 1) * dim],
                    fields.field(k),
                    Parity::Even,
                    order,
                );
            }

            // Regularization auxiliaries: order + 2 radial derivatives
            // of log(alpha) and log(h), rescaled into Dr(alpha)/r and
            // Dr(H)/r. The rescale loop covers the ghost rows too
            // (negative r there); those values are never read.
            diff1r(
                grid,
                &mut self.scratch,
                fields.field(0),
                Parity::Even,
                order + 2,
            );
            for i in 0..grid.nr_total() {
                let r = grid.r(i);
                for j in 0..grid.nz_total() {
                    let idx = grid.idx(i, j);
                    self.u_aux[idx] = self.scratch[idx] * fields.at(0, idx).exp() / r;
                }
            }
            diff1r(
                grid,
                &mut self.scratch,
                fields.field(2),
                Parity::Even,
                order + 2,
            );
            for i in 0..grid.nr_total() {
                let r = grid.r(i);
                for j in 0..grid.nz_total() {
                    let idx = grid.idx(i, j);
                    self.u_aux[dim + idx] =
                        self.scratch[idx] * 2.0 * (2.0 * fields.at(2, idx)).exp() / r;
                }
            }
            let (out0, out1) = self.dr_u_aux.split_at_mut(dim);
            diff1r(grid, out0, &self.u_aux[..dim], Parity::Even, order + 2);
            diff1r(grid, out1, &self.u_aux[dim..], Parity::Even, order + 2);
        }

        /// Points per grid function.
        #[must_use]
        fn dim(&self) -> usize {
            self.dr_u.len() / NUM_FIELDS
        }

        /// Physical `Dr_u` value of field `k` at flat index `idx`.
        #[must_use]
        fn dr(&self, k: usize, idx: usize) -> f64 {
            self.dr_u[k * self.dim() + idx]
        }

        /// Physical `Dz_u` value of field `k` at flat index `idx`.
        #[must_use]
        fn dz(&self, k: usize, idx: usize) -> f64 {
            self.dz_u[k * self.dim() + idx]
        }

        /// Physical `Drr_u` value of field `k` at flat index `idx`.
        #[must_use]
        fn drr(&self, k: usize, idx: usize) -> f64 {
            self.drr_u[k * self.dim() + idx]
        }

        /// Physical `Dzz_u` value of field `k` at flat index `idx`.
        #[must_use]
        fn dzz(&self, k: usize, idx: usize) -> f64 {
            self.dzz_u[k * self.dim() + idx]
        }
    }

    /// One old emit entry: source field, stencil offset, and the
    /// merged step-scaled subtype weights `[u, dRu, dZu, dRRu, dZZu]`.
    pub(super) struct RefEmit {
        /// Source field of the column.
        pub(super) g: usize,
        /// Radial offset in cells.
        pub(super) dr_off: i32,
        /// Axial offset in cells.
        pub(super) dz_off: i32,
        /// Merged step-scaled subtype weights.
        pub(super) w: [f64; NUM_SUBTYPES],
    }

    /// The old `_emit_csr` membership rule against the copied table.
    fn pt_has_entry(row: usize, g: usize, pt: &StencilPoint) -> bool {
        (0..NUM_SUBTYPES).any(|k| JAC_NZ[row][g * NUM_SUBTYPES + k] && pt.coeffs[k] != 0.0)
    }

    /// The old emit list of one stencil class for residual `row`,
    /// built from the `stencils.rs` tables (the C `ja` sequence).
    pub(super) fn old_emits(class: StencilClass, row: usize) -> Vec<RefEmit> {
        let stencil = match class {
            StencilClass::Cc => stencil_4th_cc(),
            StencilClass::Cs => stencil_4th_cs(),
            StencilClass::Sc => stencil_4th_sc(),
            StencilClass::Ss => stencil_4th_ss(),
        };
        let mut list = Vec::new();
        for g in 0..GNUM {
            for pt in stencil.points {
                if pt_has_entry(row, g, pt) {
                    list.push(RefEmit {
                        g,
                        dr_off: pt.dr_off,
                        dz_off: pt.dz_off,
                        w: pt.coeffs,
                    });
                }
            }
        }
        list
    }

    /// Step-scale one subtype column of the reference workspace.
    fn step_scale_ref(h: f64, ws: &ReferenceWorkspace, which: usize, idx: usize) -> [f64; GNUM] {
        let src = match which {
            0 => &ws.dr_u,
            1 => &ws.dz_u,
            2 => &ws.drr_u,
            _ => &ws.dzz_u,
        };
        let dim = ws.dim();
        let mut out = [0.0; GNUM];
        for (k, v) in out.iter_mut().enumerate() {
            *v = h * src[k * dim + idx];
        }
        out
    }

    /// Write the six `rhs_bdry` rows at one outer-boundary point from
    /// the reference workspace (the verbatim old helper).
    fn write_boundary_row_ref(
        grid: &Grid2d,
        fields: &FieldSet,
        params: &ProblemParams,
        ws: &ReferenceWorkspace,
        f: &mut [f64],
        i: usize,
        j: usize,
    ) {
        let dim = grid.dim();
        let idx = grid.idx(i, j);
        let p = BoundaryPoint {
            u: [
                fields.at(0, idx),
                fields.at(1, idx),
                fields.at(2, idx),
                fields.at(3, idx),
                fields.at(4, idx),
                fields.at(5, idx),
            ],
            dr_u: [
                ws.dr(0, idx),
                ws.dr(1, idx),
                ws.dr(2, idx),
                ws.dr(3, idx),
                ws.dr(4, idx),
                ws.dr(5, idx),
            ],
            dz_u: [
                ws.dz(0, idx),
                ws.dz(1, idx),
                ws.dz(2, idx),
                ws.dz(3, idx),
                ws.dz(4, idx),
                ws.dz(5, idx),
            ],
            r: grid.r(i),
            z: grid.z(j),
            dr: grid.dr(),
            dz: grid.dz(),
            l: params.l as f64,
            m: params.m,
            w: params.omega(),
            rescale: DRIVER_RESCALE,
        };
        let vals = residual_boundary(&p);
        for k in 0..GNUM {
            f[k * dim + idx] = vals[k];
        }
    }

    /// The verbatim pre-v2 residual assembly (the old
    /// `assemble_residual` body over the reference workspace and
    /// `residual_interior`): the reference for the entrywise
    /// residual test.
    pub(super) fn residual_reference_v1(
        grid: &Grid2d,
        fields: &FieldSet,
        params: &ProblemParams,
        ws: &mut ReferenceWorkspace,
    ) -> Vec<f64> {
        let dim = grid.dim();
        let (nr, nz, g) = (grid.nr_total(), grid.nz_total(), grid.ghost());
        ws.recompute(grid, fields, 4);
        let w = params.omega();
        let l = params.l as f64;
        let mut f = vec![0.0; GNUM * dim + 1];

        for i in g..nr - 1 {
            let r = grid.r(i);
            for j in g..nz - 1 {
                let idx = grid.idx(i, j);
                let p = ResidualPoint {
                    u: [
                        fields.at(0, idx),
                        fields.at(1, idx),
                        fields.at(2, idx),
                        fields.at(3, idx),
                        fields.at(4, idx),
                        fields.at(5, idx),
                    ],
                    dr_u: [
                        ws.dr(0, idx),
                        ws.dr(1, idx),
                        ws.dr(2, idx),
                        ws.dr(3, idx),
                        ws.dr(4, idx),
                        ws.dr(5, idx),
                    ],
                    dz_u: [
                        ws.dz(0, idx),
                        ws.dz(1, idx),
                        ws.dz(2, idx),
                        ws.dz(3, idx),
                        ws.dz(4, idx),
                        ws.dz(5, idx),
                    ],
                    drr_u: [
                        ws.drr(0, idx),
                        ws.drr(1, idx),
                        ws.drr(2, idx),
                        ws.drr(3, idx),
                        ws.drr(4, idx),
                        ws.drr(5, idx),
                    ],
                    dzz_u: [
                        ws.dzz(0, idx),
                        ws.dzz(1, idx),
                        ws.dzz(2, idx),
                        ws.dzz(3, idx),
                        ws.dzz(4, idx),
                        ws.dzz(5, idx),
                    ],
                    dr_aux: [ws.dr_u_aux[idx], ws.dr_u_aux[dim + idx]],
                    dr: grid.dr(),
                    dz: grid.dz(),
                    r,
                    l,
                    m: params.m,
                    w,
                    q1: params.q1,
                    q2: params.q2,
                    rescale: DRIVER_RESCALE,
                };
                let vals = residual_interior(&p);
                for k in 0..GNUM {
                    f[k * dim + idx] = vals[k];
                }
            }
        }

        for i in g..nr - 1 {
            write_boundary_row_ref(grid, fields, params, ws, &mut f, i, nz - 1);
        }
        for j in g..nz - 1 {
            write_boundary_row_ref(grid, fields, params, ws, &mut f, nr - 1, j);
        }
        write_boundary_row_ref(grid, fields, params, ws, &mut f, nr - 1, nz - 1);

        f[GNUM * dim] = 0.0;
        f
    }

    /// The verbatim pre-v2 Jacobian value assembly (the old
    /// `assemble_jacobian_values` body over the reference workspace,
    /// the table emits, and `jacobian_subtypes`), walked over the
    /// shared pattern plan: the reference for the entrywise Jacobian
    /// test.
    pub(super) fn jacobian_reference_v1(
        pattern: &super::JacobianPattern,
        grid: &Grid2d,
        fields: &FieldSet,
        params: &ProblemParams,
        ws: &mut ReferenceWorkspace,
    ) -> Vec<f64> {
        ws.recompute(grid, fields, 4);
        let dim = grid.dim();
        let nz = grid.nz_total();
        let (dr, dz) = (grid.dr(), grid.dz());
        let mut vals = vec![0.0; pattern.col_inds.len()];
        let mut cursor = 0usize;
        for plan in &pattern.plan {
            let row = plan.row;
            let (gnum, idx) = (row / dim, row % dim);
            let (i, j) = (idx / nz, idx % nz);
            match plan.kind {
                RowKind::Sym { .. } => {
                    vals[cursor] = 1.0;
                    vals[cursor + 1] = -1.0;
                    cursor += 2;
                }
                RowKind::Stencil { class } => {
                    let jp = JacobianPoint {
                        u: [
                            fields.at(0, idx),
                            fields.at(1, idx),
                            fields.at(2, idx),
                            fields.at(3, idx),
                            fields.at(4, idx),
                            fields.at(5, idx),
                        ],
                        d_ru: step_scale_ref(dr, ws, 0, idx),
                        d_zu: step_scale_ref(dz, ws, 1, idx),
                        d_rru: step_scale_ref(dr * dr, ws, 2, idx),
                        d_zzu: step_scale_ref(dz * dz, ws, 3, idx),
                        ri: grid.ri(i),
                        dr,
                        dz,
                        l: params.l as f64,
                        m: params.m,
                        w: params.omega(),
                        dw_dxi: params.dw_dxi(),
                        q1: params.q1,
                        q2: params.q2,
                    };
                    let jac = jacobian_subtypes(&jp);
                    for e in old_emits(class, gnum) {
                        let mut v = 0.0;
                        for k in 0..NUM_SUBTYPES {
                            if e.w[k] != 0.0 {
                                v += e.w[k] * jac[gnum][e.g * NUM_SUBTYPES + k];
                            }
                        }
                        vals[cursor] = v;
                        cursor += 1;
                    }
                    if JAC_NZ[gnum][JAC_COLS - 1] {
                        vals[cursor] = jac[gnum][JAC_COLS - 1];
                        cursor += 1;
                    }
                }
                RowKind::ZBoundary { n, one_sided } => {
                    boundary_vals_ref(
                        grid,
                        fields,
                        params,
                        gnum,
                        i,
                        j,
                        BoundaryAxis::Z,
                        one_sided,
                        n,
                        &mut vals,
                        &mut cursor,
                    );
                }
                RowKind::RBoundary { n, one_sided } => {
                    boundary_vals_ref(
                        grid,
                        fields,
                        params,
                        gnum,
                        i,
                        j,
                        BoundaryAxis::R,
                        one_sided,
                        n,
                        &mut vals,
                        &mut cursor,
                    );
                }
                RowKind::CornerBoundary { n } => {
                    boundary_vals_ref(
                        grid,
                        fields,
                        params,
                        gnum,
                        i,
                        j,
                        BoundaryAxis::Corner,
                        false,
                        n,
                        &mut vals,
                        &mut cursor,
                    );
                }
                RowKind::Omega => {
                    vals[cursor] = 1.0;
                    cursor += 1;
                }
            }
        }
        vals
    }

    /// The verbatim old boundary-row values (`csr_robin.c` /
    /// `csr_exp_decay.c` over the hand-written weight tables).
    #[allow(clippy::too_many_arguments)]
    fn boundary_vals_ref(
        grid: &Grid2d,
        fields: &FieldSet,
        params: &ProblemParams,
        gnum: usize,
        i: usize,
        j: usize,
        axis: BoundaryAxis,
        one_sided: bool,
        n: f64,
        vals: &mut [f64],
        cursor: &mut usize,
    ) {
        let (dr, dz) = (grid.dr(), grid.dz());
        let ri = grid.ri(i);
        let zi = f64::from(u32::try_from(j).expect("j fits u32")) + 0.5
            - f64::from(u32::try_from(grid.ghost()).expect("ghost fits u32"));
        let rr2 = (ri * ri) * dr * dr + (zi * zi) * dz * dz;
        let rr = rr2.sqrt();
        let scale = dr * dz / rr2;

        let psi = fields.field(4);
        let psi_at = |di: i32, dj: i32| psi[grid.idx(ias(di, i), ias(dj, j))];

        let w = params.omega();
        let m2 = params.m * params.m;
        let chi = (m2 - w * w).sqrt();
        let l = params.l as f64;

        let (rw, roff): ([f64; 5], i32) = match axis {
            BoundaryAxis::Z => {
                if one_sided {
                    (SO1_4, -3)
                } else {
                    (D1_4, -2)
                }
            }
            _ => (S1_4, -4),
        };
        let (zw, zoff): ([f64; 5], i32) = match axis {
            BoundaryAxis::R => {
                if one_sided {
                    (SO1_4, -3)
                } else {
                    (D1_4, -2)
                }
            }
            _ => (S1_4, -4),
        };

        let dr_psi = if is_decay(gnum) {
            (0..5)
                .map(|k| rw[k] * psi_at(roff + i32::try_from(k).expect("k fits i32"), 0))
                .sum::<f64>()
        } else {
            0.0
        };
        let dz_psi = if is_decay(gnum) {
            (0..5)
                .map(|k| zw[k] * psi_at(0, zoff + i32::try_from(k).expect("k fits i32")))
                .sum::<f64>()
        } else {
            0.0
        };

        let center = if is_decay(gnum) {
            rr * chi + l + 1.0
        } else {
            n
        };
        let center_extra = match (axis, one_sided) {
            (BoundaryAxis::Z, false) => S1_4[4] * zi,
            (BoundaryAxis::Z, true) => S1_4[4] * zi + SO1_4[3] * ri,
            (BoundaryAxis::R, false) => S1_4[4] * ri,
            (BoundaryAxis::R, true) => S1_4[4] * ri + SO1_4[3] * zi,
            (BoundaryAxis::Corner, _) => S1_4[4] * (ri + zi),
        };

        let put = |v: f64, vals: &mut [f64], cursor: &mut usize| {
            vals[*cursor] = v;
            *cursor += 1;
        };
        let ki = |k: usize| i32::try_from(k).expect("k fits i32");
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
            let f = ri * dr_psi + zi * dz_psi + (rr * chi + l + 1.0) * psi_at(0, 0);
            put(
                params.dw_dxi() * (rr * f + rr * psi_at(0, 0)) * (-w / chi) * scale,
                vals,
                cursor,
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::initial::{initial_guess, InitialGuess};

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

    /// A test state as v1 fields, for the facade and the v1 reference.
    /// Deleted with the facade in NR-23.
    struct V1State {
        /// The six fields in the v1 layout.
        fields: FieldSet,
    }

    /// The smoke ansatz on the v1 `grid`: `initial_guess` builds it on
    /// the equivalent v2 grid, and one copy carries it into a v1 field
    /// set (the two layouts are identical, `field.rs` `layout_matches_v1`).
    fn smoke_state(grid: &Grid2d) -> V1State {
        let grid_v2 = uniform_grid_from_v1(grid).expect("an order-4 test grid");
        let state = initial_guess(&grid_v2, &InitialGuess::l1_smoke());
        let mut fields = FieldSet::zeros(grid);
        fields
            .as_mut_slice()
            .copy_from_slice(state.fields.as_slice());
        V1State { fields }
    }

    /// The pattern walk must reproduce the C's `nnz_jacobian` counting
    /// formulas exactly (`src/csr.c`), including the asymmetric lambda
    /// row (`p_cs != p_sc`).
    #[test]
    fn pattern_counts_match_the_c_formula() {
        for n in [4usize, 6, 8, 16, 31, 64] {
            let grid = Grid2d::new(n + 4, n + 4, 2, 0.25, 0.25);
            let pattern = JacobianPattern::build(&grid, &smoke_params());
            assert_eq!(
                pattern.nnz(),
                nnz_jacobian_4th(n, n),
                "nnz mismatch at N={n}"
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
        let grid = Grid2d::new(10, 10, 2, 0.25, 0.25);
        let pattern = JacobianPattern::build(&grid, &smoke_params());
        let mut vals = vec![0.0; pattern.col_inds.len()];
        let mut ws = Workspace::new(&grid);
        let state = smoke_state(&grid);
        assemble_jacobian_values(
            &pattern,
            &grid,
            &state.fields,
            &smoke_params(),
            &mut ws,
            &mut vals,
        );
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
        check_jacobian_fd_at_rich_state(false);
    }

    /// The same cross-check around a genuinely non-flat state: at the
    /// pure ansatz most quadratic Jacobian terms vanish identically
    /// (the metric fields are zero), so the flat-state check alone
    /// would not exercise the nonlinear sector that the real iterates
    /// live in.
    #[test]
    fn jacobian_is_the_residual_derivative_at_a_nonflat_state() {
        check_jacobian_fd_at_rich_state(true);
    }

    fn check_jacobian_fd_at_rich_state(rich: bool) {
        let grid = Grid2d::new(12, 12, 2, 0.25, 0.25);
        let params = smoke_params();
        let mut state = smoke_state(&grid);
        if rich {
            // Smooth, parity-even offsets on every field: nonzero
            // derivatives, nonzero cross terms.
            let dim = grid.dim();
            let (nr, nz, g) = (grid.nr_total(), grid.nz_total(), grid.ghost());
            let wr = std::f64::consts::FRAC_PI_4;
            let amps = [0.05, 0.03, 0.04, 0.06, 0.02, 0.01];
            for (k, &amp) in amps.iter().enumerate() {
                for i in g..nr {
                    let r = grid.r(i);
                    for j in g..nz {
                        let z = grid.z(j);
                        let idx = grid.idx(i, j);
                        let v = amp * (wr * r).cos() * (wr * z).cos();
                        state.fields.set(k, idx, state.fields.at(k, idx) + v);
                    }
                }
                for i in 0..g {
                    for j in 0..nz {
                        let m = grid.idx(2 * g - 1 - i, j);
                        state.fields.set(k, grid.idx(i, j), state.fields.at(k, m));
                    }
                }
                for i in 0..nr {
                    for j in 0..g {
                        let m = grid.idx(i, 2 * g - 1 - j);
                        state.fields.set(k, grid.idx(i, j), state.fields.at(k, m));
                    }
                }
            }
            let _ = dim;
        }
        let mut ws = Workspace::new(&grid);
        let mut f0 = assemble_residual(&grid, &state.fields, &params, &mut ws);
        let jac = assemble_jacobian(&grid, &state.fields, &params, &mut ws);

        // A smooth, parity-even perturbation: random per-field amplitudes
        // times low-frequency cosines.  Smoothness matters: the lambda
        // equation's regularization chain enters the Jacobian folded at
        // the PDE (4th) order while the residual evaluates it at
        // order + 2 (src/rhs.c REGULARIZATION_AUXILIARIES), so J is the
        // exact directional derivative only up to that O(h^4) design
        // gap — white-noise perturbations would show it at O(1).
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
                let r = grid.r(i);
                for j in g..nz {
                    let z = grid.z(j);
                    e[k * dim + grid.idx(i, j)] = amp * (wr * r).cos() * (wz * z).cos();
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
        let mut fields_plus = state.fields.clone();
        let mut fields_minus = state.fields.clone();
        for idx in 0..GNUM * dim {
            fields_plus.as_mut_slice()[idx] += eps * e[idx];
            fields_minus.as_mut_slice()[idx] -= eps * e[idx];
        }
        let ws = &mut Workspace::new(&grid);
        let f_plus = assemble_residual(&grid, &fields_plus, &params, ws);
        let f_minus = assemble_residual(&grid, &fields_minus, &params, ws);

        // Fields 0..=4: the assembled Jacobian must be the central
        // difference to FD noise.  The lambda rows carry the
        // regularization-chain order gap; they agree to the O(h^4)
        // slack documented above.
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
        // real Jacobian bug shows up at O(1), not at either floor.
        let (plain_tol, lambda_tol) = if rich { (5e-4, 1e-2) } else { (1e-6, 1e-2) };
        assert!(
            worst_plain < plain_tol,
            "plain rows: worst relative deviation {worst_plain} at row {worst_plain_row}"
        );
        assert!(
            worst_lambda < lambda_tol,
            "lambda rows: worst relative deviation {worst_lambda}"
        );
        let _ = &mut f0;
    }

    /// The entrywise-test state on `grid`: the smoke ansatz, plus
    /// (when `rich`) smooth parity-even offsets on every field with
    /// ghosts even-mirrored -- nonzero derivatives and cross terms,
    /// on the manifold the v2 sweeps agree on (they never read input
    /// ghosts).
    fn entrywise_state(grid: &Grid2d, rich: bool) -> V1State {
        let mut state = smoke_state(grid);
        if rich {
            let (nr, nz, g) = (grid.nr_total(), grid.nz_total(), grid.ghost());
            let wr = std::f64::consts::FRAC_PI_4;
            let amps = [0.05, 0.03, 0.04, 0.06, 0.02, 0.01];
            for (k, &amp) in amps.iter().enumerate() {
                for i in g..nr {
                    let r = grid.r(i);
                    for j in g..nz {
                        let z = grid.z(j);
                        let idx = grid.idx(i, j);
                        let v = amp * (wr * r).cos() * (wr * z).cos();
                        state.fields.set(k, idx, state.fields.at(k, idx) + v);
                    }
                }
                for i in 0..g {
                    for j in 0..nz {
                        let m = grid.idx(2 * g - 1 - i, j);
                        state.fields.set(k, grid.idx(i, j), state.fields.at(k, m));
                    }
                }
                for i in 0..nr {
                    for j in 0..g {
                        let m = grid.idx(i, 2 * g - 1 - j);
                        state.fields.set(k, grid.idx(i, j), state.fields.at(k, m));
                    }
                }
            }
        }
        state
    }

    /// The v2 residual (through the facade) agrees entrywise with the
    /// verbatim v1 assembly: `|a - b| <= 1e-13 * max(1, |a|)` at the
    /// fixedphi fixture size (totals 10) and at a rich totals-12 state
    /// (the construction mirrored from
    /// `check_jacobian_fd_at_rich_state`, ghosts even-mirrored -- the
    /// v2 sweeps never read input ghosts, so agreement holds on
    /// on-manifold states).
    #[test]
    fn residual_v2_matches_v1_entrywise() {
        let params = smoke_params();
        for totals in [10usize, 12] {
            let grid = Grid2d::new(totals, totals, 2, 0.25, 0.25);
            let state = entrywise_state(&grid, totals == 12);
            let mut ws_reference = reference_v1::ReferenceWorkspace::new(&grid);
            let reference = reference_v1::residual_reference_v1(
                &grid,
                &state.fields,
                &params,
                &mut ws_reference,
            );
            let mut ws = Workspace::new(&grid);
            let actual = assemble_residual(&grid, &state.fields, &params, &mut ws);

            assert_eq!(actual.len(), reference.len(), "totals {totals}");
            let dim = grid.dim();
            let nz = grid.nz_total();
            let mut worst_ratio = 0.0f64;
            let mut worst_at = 0usize;
            for (idx, (&a, &b)) in reference.iter().zip(actual.iter()).enumerate() {
                let ratio = (a - b).abs() / a.abs().max(1.0);
                if ratio > worst_ratio {
                    worst_ratio = ratio;
                    worst_at = idx;
                }
            }
            let (field, cell) = (worst_at / dim, worst_at % dim);
            assert!(
                worst_ratio <= 1e-13,
                "totals {totals}: worst entrywise ratio {worst_ratio:.3e} at \
                 field {field}, i={}, j={}",
                cell / nz,
                cell % nz
            );
        }
    }

    /// The generated SymPy-structural nonzero pattern of the physical-jet
    /// Jacobian equals the hand-extracted `JAC_NZ` table (the table now
    /// lives only in the test reference module).
    #[test]
    fn jacobian_structure_matches_jac_nz() {
        use crate::generated::kernels::JACOBIAN_STRUCTURE;

        assert_eq!(JACOBIAN_STRUCTURE, reference_v1::JAC_NZ);
    }

    /// The emit lists built generically from `Stencils` reproduce the
    /// old table-driven emits exactly -- same `(g, di, dj)` sequence
    /// for all 4 classes x 6 rows, weights within the 4-ULP tolerance
    /// the v2 stencil tests use against the exact rationals. This
    /// also re-verifies the order-4 centre-zero assumption behind the
    /// `weight != 0.0` membership rule.
    #[test]
    fn stencil_emits_match_the_v1_tables() {
        let first = Stencils::for_order(Derivative::First, Order::Four).unwrap();
        let second = Stencils::for_order(Derivative::Second, Order::Four).unwrap();
        let emits = StencilEmits::build(&first, &second);
        let classes = [
            StencilClass::Cc,
            StencilClass::Cs,
            StencilClass::Sc,
            StencilClass::Ss,
        ];
        for class in classes {
            for row in 0..GNUM {
                let new = emits.get(class, row);
                let old = reference_v1::old_emits(class, row);
                assert_eq!(
                    new.len(),
                    old.len(),
                    "class {class:?} row {row}: emit count differs"
                );
                for (n, o) in new.iter().zip(old.iter()) {
                    assert_eq!(
                        (n.g, n.dr_off, n.dz_off),
                        (o.g, o.dr_off, o.dz_off),
                        "class {class:?} row {row}: emit point differs"
                    );
                    let scale = o.w.iter().fold(0.0f64, |acc, w| acc.max(w.abs()));
                    let tolerance = 4.0 * f64::EPSILON * scale;
                    for k in 0..5 {
                        assert!(
                            (n.w[k] - o.w[k]).abs() <= tolerance,
                            "class {class:?} row {row} point ({}, {}): weight {k} is {:e}, \
                             table has {:e} (tolerance {tolerance:e})",
                            n.dr_off,
                            n.dz_off,
                            n.w[k],
                            o.w[k]
                        );
                    }
                }
            }
        }
    }

    /// The beyond-ghost fold redirects only virtual indices `m < 0`
    /// (the brief's cases: ghost columns `m >= 0` pass through).
    #[test]
    fn column_index_only_redirects_virtual_indices() {
        assert_eq!(column_index(-1, 3, ParityV2::Even), (6, 1.0));
        assert_eq!(column_index(-1, 3, ParityV2::Odd), (6, -1.0));
        assert_eq!(column_index(0, 2, ParityV2::Even), (0, 1.0));
        assert_eq!(column_index(5, 2, ParityV2::Even), (5, 1.0));
        assert_eq!(column_index(-1, 2, ParityV2::Even), (4, 1.0));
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

    /// The v2 Jacobian (through the facade) agrees entrywise with
    /// the verbatim v1 assembly: `|a - b| <= 1e-13 *
    /// max(1, max |a| over the row)` at the fixedphi fixture size
    /// (totals 10) and at a rich totals-12 state, reporting the
    /// worst plain (fields 0..4) and lambda rows separately. The
    /// lambda rows stay C-like (analytic order-`p` chain), so this
    /// must hold there too -- exactness is NR-24. Row-scaled
    /// because some lambda entries are cancellations (owner
    /// decision 2026-12-10).
    #[test]
    fn jacobian_v2_matches_v1_entrywise() {
        let params = smoke_params();
        for totals in [10usize, 12] {
            let grid = Grid2d::new(totals, totals, 2, 0.25, 0.25);
            let state = entrywise_state(&grid, totals == 12);
            let pattern = JacobianPattern::build(&grid, &params);
            let mut ws_reference = reference_v1::ReferenceWorkspace::new(&grid);
            let reference = reference_v1::jacobian_reference_v1(
                &pattern,
                &grid,
                &state.fields,
                &params,
                &mut ws_reference,
            );
            let mut ws = Workspace::new(&grid);
            let mut actual = vec![0.0; pattern.nnz()];
            assemble_jacobian_values(
                &pattern,
                &grid,
                &state.fields,
                &params,
                &mut ws,
                &mut actual,
            );

            assert_eq!(actual.len(), reference.len(), "totals {totals}");
            let dim = grid.dim();
            let nz = grid.nz_total();
            let mut worst_plain = 0.0f64;
            let mut worst_plain_at = 0usize;
            let mut worst_lambda = 0.0f64;
            let mut worst_lambda_at = 0usize;
            for row in 0..pattern.nrows {
                let span = pattern.row_ptrs[row]..pattern.row_ptrs[row + 1];
                let row_scale = reference[span.clone()]
                    .iter()
                    .fold(1.0_f64, |m, v| m.max(v.abs()));
                let field = row / dim;
                for pos in span {
                    let ratio = (reference[pos] - actual[pos]).abs() / row_scale;
                    if field == 5 {
                        if ratio > worst_lambda {
                            worst_lambda = ratio;
                            worst_lambda_at = pos;
                        }
                    } else if ratio > worst_plain {
                        worst_plain = ratio;
                        worst_plain_at = pos;
                    }
                }
            }
            let describe = |pos: usize| {
                let row = (0..pattern.nrows)
                    .find(|&r| pattern.row_ptrs[r] <= pos && pos < pattern.row_ptrs[r + 1])
                    .unwrap_or(0);
                let cell = row % dim;
                format!(
                    "row {row} (field {}, i={}, j={}, entry {pos})",
                    row / dim,
                    cell / nz,
                    cell % nz
                )
            };
            assert!(
                worst_plain <= 1e-13,
                "totals {totals}: worst plain ratio {worst_plain:.3e} at {}",
                describe(worst_plain_at)
            );
            assert!(
                worst_lambda <= 1e-13,
                "totals {totals}: worst lambda ratio {worst_lambda:.3e} at {}",
                describe(worst_lambda_at)
            );
        }
    }

    /// The v2-native Jacobian agrees bitwise with the facade Jacobian.
    #[test]
    fn v2_jacobian_matches_the_facade() {
        let grid = Grid2d::new(12, 12, 2, 0.25, 0.25);
        let params = smoke_params();
        let state = entrywise_state(&grid, true);
        let grid_v2 = uniform_grid_from_v1(&grid).unwrap();
        let mut fields_v2 = FieldSetV2::zeros(&grid_v2);
        fields_v2
            .as_mut_slice()
            .copy_from_slice(state.fields.as_slice());
        let mut assembler = Assembler::new(&grid_v2).unwrap();
        let v2 = assembler.jacobian(&fields_v2, &params).unwrap();
        let mut ws = Workspace::new(&grid);
        let facade_jac = assemble_jacobian(&grid, &state.fields, &params, &mut ws);
        assert_eq!(v2.row_ptrs, facade_jac.row_ptrs);
        assert_eq!(v2.col_inds, facade_jac.col_inds);
        assert_eq!(v2.vals, facade_jac.vals);
    }

    /// The v2 Jacobian API returns its errors instead of panicking.
    #[test]
    fn jacobian_errors_are_returned() {
        let params = smoke_params();
        let grid_v2_12 = uniform_grid_from_v1(&Grid2d::new(12, 12, 2, 0.25, 0.25)).unwrap();
        let mut assembler_12 = Assembler::new(&grid_v2_12).unwrap();
        let pattern_12 = JacobianPattern::new(&grid_v2_12, &params).unwrap();
        let fields_12 = FieldSetV2::zeros(&grid_v2_12);
        // (a) A values slice one shorter than the pattern's nnz.
        let mut short = vec![0.0; pattern_12.nnz() - 1];
        assert!(matches!(
            assembler_12.jacobian_values_into(&pattern_12, &fields_12, &params, &mut short),
            Err(AssemblyError::Length { .. })
        ));
        // (b) A pattern built for totals 12 with an assembler for totals 14.
        let grid_v2_14 = uniform_grid_from_v1(&Grid2d::new(14, 14, 2, 0.25, 0.25)).unwrap();
        let mut assembler_14 = Assembler::new(&grid_v2_14).unwrap();
        let fields_14 = FieldSetV2::zeros(&grid_v2_14);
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
            JacobianPattern::new(&grid_v2_12, &bad_params),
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
        let grid_6 = Grid2dV2::new(rho_6, z_6, Order::Six).unwrap();
        assert!(matches!(
            JacobianPattern::new(&grid_6, &params),
            Err(AssemblyError::UnsupportedOrder(_))
        ));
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
        let grid = Grid2dV2::new(rho, z, Order::Four).unwrap();
        let params = smoke_params();
        let ghost = grid.ghost();
        let (nr, nz) = (grid.nr_total(), grid.nz_total());
        let dim = grid.dim();
        let wr = std::f64::consts::FRAC_PI_4;
        let wz = std::f64::consts::FRAC_PI_4;
        // A smooth, parity-even state with ghosts filled.
        let amps = [0.05, 0.03, 0.04, 0.06, 0.02, 0.01];
        let mut fields = FieldSetV2::zeros(&grid);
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
        let mut e_fields = FieldSetV2::zeros(&grid);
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
