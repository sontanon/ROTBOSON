//! Derivatives of grid functions on the core v2 grid, and the jets that
//! the residual kernels read.
//!
//! # The computational jet and the physical jet
//!
//! On each axis the stencils of [`crate::stencil`] act on the uniform
//! computational coordinate `x`, of step `h` ([`Axis::step`]). They give
//! the *computational* derivatives
//!
//! ```text
//! u_x  = h⁻¹ · Σ_j w_j u[i + s_j],        u_xx = h⁻² · Σ_j w_j u[i + s_j].
//! ```
//!
//! The equations need derivatives in the *physical* coordinate `ρ = R(x)`.
//! The chain rule turns one into the other (lesson 03, §3.1):
//!
//! ```text
//! u_ρ  = (1/R′) · u_x
//! u_ρρ = (1/R′²) · u_xx − (R″/R′³) · u_x
//! ```
//!
//! The three factors are precomputed per cell by [`Axis`]
//! ([`inv_jacobian`](Axis::inv_jacobian),
//! [`inv_jacobian_sq`](Axis::inv_jacobian_sq),
//! [`curvature`](Axis::curvature)). The same holds on `z`. On a uniform
//! axis they are exactly 1, 1 and 0, so the physical jet is the
//! computational one, bit for bit. Everything this module returns is
//! physical.
//!
//! The *jet* of a field is its value and the derivatives the kernels need.
//! For the (ρ, z) system that is five components ([`JetComponent`]):
//! `u, u_ρ, u_z, u_ρρ, u_zz`, with no mixed derivative. Design doc D7 lets
//! the generator's spec name the components in a later PR, so a
//! re-derived system can ask for others.
//!
//! # The mirror rule at the symmetry edges
//!
//! The grid is cell-centred, so the mirror image of cell `m` across the
//! symmetry edge is cell `2g − 1 − m` (`g` ghost cells). A function of
//! parity `s = ±1` therefore satisfies, for **every** index `m < g`,
//!
//! ```text
//! u[m] = s · u[2g − 1 − m].
//! ```
//!
//! This holds for the ghost cells `0 ≤ m < g` and equally for the
//! "virtual" cells `m < 0` that a stencil wider than the ghost zone would
//! reach. So whenever a stencil asks for index `m < g`, the code reads
//! `s · u[2g − 1 − m]`, a real cell. Two consequences:
//!
//! - **Input ghost cells are never read.** The result does not depend on
//!   what is stored there (the tests fill them with NaN).
//! - **Wide stencils need no extra ghosts.** The `order + 2`
//!   regularization stencils (half-width `g + 1`) use the same rule at the
//!   same ghost width, so the index layout never depends on them.
//!
//! v1 and the C instead *fold* the mirror values into the weights by hand:
//! one hand-written row per order, derivative, parity and axis, and three
//! extra folded rows for the order-6 regularization stencil. The mirror
//! rule is the same linear combination, summed in a different order, for
//! every order at once. The tests check it against v1 to roundoff.
//!
//! # The outer edge
//!
//! The last `half_width` cells of an axis use the closure rows of
//! [`Stencils::outer`], indexed by the distance `k` from the last cell.
//! Every other real cell uses the centred [`Stencils::interior`] rule.
//!
//! # Output parity
//!
//! A derivative has a parity of its own. Differentiating once along ρ
//! flips the ρ parity (the derivative of an even function is odd) and
//! keeps the z parity; along z it flips the z parity. Second derivatives
//! and the value keep both. The real cells are computed first, then the
//! output's ghost cells are filled by the *output's* parity with
//! [`Grid2d::fill_ghosts`], as v1's `diff.rs` does at the end of each
//! function.
//!
//! # Scratch memory
//!
//! [`Derivatives`] is read-only once built (`&self` everywhere), so it can
//! be shared. The z sweep needs one padded line of scratch; [`Jets`] owns
//! it, so [`Derivatives::jets_into`] does not allocate. The 1D building
//! block [`Derivatives::derivative_into`] allocates its own small scratch:
//! one line for a z derivative, plus one grid function for a second
//! derivative (which needs `u_x` for the chain rule).

use std::borrow::Cow;
use std::fmt;
use std::ops::{Index, IndexMut, Range};

use crate::field::{Field, FieldError, FieldSet, Parities, Parity};
use crate::mesh::{Axis, Grid2d, GridError};
use crate::stencil::{Accuracy, Derivative, Stencil1d, StencilError, Stencils};

/// Everything that can go wrong while taking derivatives.
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
pub enum DerivativeError {
    /// Building a stencil failed, for example because the closure accuracy
    /// is too low for the interior accuracy.
    #[error(transparent)]
    Stencil(#[from] StencilError),
    /// A grid operation failed. The length checks below run first, so this
    /// is not expected in practice; it lets `?` pass grid errors through.
    #[error(transparent)]
    Grid(#[from] GridError),
    /// The field set was built for a grid of a different size.
    #[error(transparent)]
    Field(#[from] FieldError),
    /// The input grid function does not have one value per grid cell.
    #[error("the input grid function needs {expected} values, got {actual}")]
    InputLength {
        /// The grid's `dim()`.
        expected: usize,
        /// The length that was passed.
        actual: usize,
    },
    /// The output grid function does not have one value per grid cell.
    #[error("the output grid function needs {expected} values, got {actual}")]
    OutputLength {
        /// The grid's `dim()`.
        expected: usize,
        /// The length that was passed.
        actual: usize,
    },
    /// The jets were built for a grid of a different shape.
    #[error(
        "the jets were built for a {actual_rho} × {actual_z} grid, \
         but the grid is {expected_rho} × {expected_z}"
    )]
    JetsShape {
        /// The grid's `nr_total`.
        expected_rho: usize,
        /// The grid's `nz_total`.
        expected_z: usize,
        /// The `nr_total` the jets were built for.
        actual_rho: usize,
        /// The `nz_total` the jets were built for.
        actual_z: usize,
    },
    /// A stencil reaches further than the axis has cells, even with mirror
    /// values. Only very high accuracies on very short axes hit this.
    #[error(
        "a {derivative:?}-derivative stencil of accuracy {accuracy} does not fit \
         on the {direction} axis of {n_cells} cells"
    )]
    StencilTooWide {
        /// The axis.
        direction: Direction,
        /// Which derivative.
        derivative: Derivative,
        /// The interior accuracy of the stencil.
        accuracy: Accuracy,
        /// The number of real cells on the axis.
        n_cells: usize,
    },
}

/// One of the two grid axes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Direction {
    /// The ρ axis (first index `i`, across whole z-rows).
    Rho,
    /// The z axis (second index `j`, within each z-row).
    Z,
}

impl Direction {
    /// The grid's axis in this direction.
    fn axis(self, grid: &Grid2d) -> &Axis {
        match self {
            Direction::Rho => grid.rho(),
            Direction::Z => grid.z(),
        }
    }
}

impl fmt::Display for Direction {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Direction::Rho => "rho",
            Direction::Z => "z",
        })
    }
}

/// One component of a field's jet: its value or one physical derivative.
///
/// These are the five components of the (ρ, z) system, which has no mixed
/// derivative. Design doc D7 lets a later PR take this list from the
/// generator's spec instead.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum JetComponent {
    /// `u`.
    Value = 0,
    /// `∂u/∂ρ`.
    DRho = 1,
    /// `∂u/∂z`.
    DZ = 2,
    /// `∂²u/∂ρ²`.
    DRhoRho = 3,
    /// `∂²u/∂z²`.
    DZZ = 4,
}

impl JetComponent {
    /// The number of components.
    pub const COUNT: usize = 5;

    /// Every component, in storage order: `ALL[k].index() == k`.
    pub const ALL: [JetComponent; JetComponent::COUNT] = [
        JetComponent::Value,
        JetComponent::DRho,
        JetComponent::DZ,
        JetComponent::DRhoRho,
        JetComponent::DZZ,
    ];

    /// The component's position in storage order, `0 .. COUNT`.
    pub fn index(self) -> usize {
        // The discriminants are set explicitly above, 0 to 4.
        self as usize
    }

    /// The direction and derivative this component is, or `None` for the
    /// value.
    pub fn derivative(self) -> Option<(Direction, Derivative)> {
        match self {
            JetComponent::Value => None,
            JetComponent::DRho => Some((Direction::Rho, Derivative::First)),
            JetComponent::DZ => Some((Direction::Z, Derivative::First)),
            JetComponent::DRhoRho => Some((Direction::Rho, Derivative::Second)),
            JetComponent::DZZ => Some((Direction::Z, Derivative::Second)),
        }
    }
}

/// The jets of all six fields: `Field::COUNT × JetComponent::COUNT` grid
/// functions in one buffer, laid out `[field][component][cell]`.
///
/// This is a structure of arrays: each component of each field is one
/// contiguous grid function, so the derivative sweeps run over contiguous
/// memory. It also owns the scratch line the z sweep needs, so that
/// [`Derivatives::jets_into`] does not allocate.
#[derive(Debug, Clone)]
pub struct Jets {
    nr_total: usize,
    nz_total: usize,
    values: Vec<f64>,
    /// Scratch for the z sweep: one z-row with mirror values in front.
    padded: Vec<f64>,
}

impl Jets {
    /// Zeroed jets for `grid`.
    pub fn new(grid: &Grid2d) -> Self {
        Jets {
            nr_total: grid.nr_total(),
            nz_total: grid.nz_total(),
            values: vec![0.0; Field::COUNT * JetComponent::COUNT * grid.dim()],
            padded: vec![0.0; padded_capacity(grid.z())],
        }
    }

    /// The number of cells in one grid function.
    pub fn dim(&self) -> usize {
        self.nr_total * self.nz_total
    }

    /// One component of one field's jet, a grid function of `dim` values.
    pub fn get(&self, field: Field, component: JetComponent) -> &[f64] {
        &self.values[self.range(field, component)]
    }

    /// One component of one field's jet, mutable.
    pub fn get_mut(&mut self, field: Field, component: JetComponent) -> &mut [f64] {
        let range = self.range(field, component);
        &mut self.values[range]
    }

    /// Where one component of one field lives in the buffer.
    fn range(&self, field: Field, component: JetComponent) -> Range<usize> {
        let dim = self.dim();
        let start = (field.index() * JetComponent::COUNT + component.index()) * dim;
        start..start + dim
    }
}

impl Index<(Field, JetComponent)> for Jets {
    type Output = [f64];

    /// `jets[(field, component)]` is [`Jets::get`].
    fn index(&self, (field, component): (Field, JetComponent)) -> &[f64] {
        self.get(field, component)
    }
}

impl IndexMut<(Field, JetComponent)> for Jets {
    /// `jets[(field, component)]`, mutable, is [`Jets::get_mut`].
    fn index_mut(&mut self, (field, component): (Field, JetComponent)) -> &mut [f64] {
        self.get_mut(field, component)
    }
}

/// The physical derivative operator on one grid: the grid and every
/// stencil the solver needs, built once.
///
/// It stores the first and second derivative at the grid's order, and the
/// first derivative at `order + 2` (the regularization auxiliaries). Any
/// other accuracy is built on demand by [`Derivatives::derivative_into`].
#[derive(Debug, Clone)]
pub struct Derivatives {
    grid: Grid2d,
    first: Stencils,
    second: Stencils,
    first_raised: Stencils,
}

// Construction and accessors.
impl Derivatives {
    /// The operator on `grid`, with outer closures at the grid's own
    /// accuracy (`q = p`). This reproduces the C.
    ///
    /// # Errors
    ///
    /// See [`Derivatives::with_closure_accuracy`].
    pub fn new(grid: &Grid2d) -> Result<Self, DerivativeError> {
        Self::with_closure_accuracy(grid, grid.order().accuracy())
    }

    /// The operator on `grid`, with outer closures of accuracy `closure`
    /// (design doc D5). A stencil of interior accuracy `a` gets closures
    /// of accuracy `a − (p − q)`, so the `order + 2` stencils keep the same
    /// drop as the main ones.
    ///
    /// # Errors
    ///
    /// - [`DerivativeError::Stencil`] if a closure is too short to contain
    ///   its own cell, or an accuracy would leave the supported range;
    /// - [`DerivativeError::StencilTooWide`] if a stencil does not fit on
    ///   an axis.
    pub fn with_closure_accuracy(
        grid: &Grid2d,
        closure: Accuracy,
    ) -> Result<Self, DerivativeError> {
        let order = grid.order().accuracy();
        let raised = order.raised_by(2)?;
        let first = Stencils::new(Derivative::First, order, closure)?;
        let second = Stencils::new(Derivative::Second, order, closure)?;
        let first_raised = Stencils::new(
            Derivative::First,
            raised,
            shifted_closure(raised, order, closure)?,
        )?;
        for direction in [Direction::Rho, Direction::Z] {
            for rules in [&first, &second, &first_raised] {
                check_fits(direction, direction.axis(grid), rules)?;
            }
        }
        Ok(Derivatives {
            grid: grid.clone(),
            first,
            second,
            first_raised,
        })
    }

    /// The grid this operator was built for.
    pub fn grid(&self) -> &Grid2d {
        &self.grid
    }

    /// The closure accuracy of the stencils at the grid's order.
    pub fn closure_accuracy(&self) -> Accuracy {
        self.first.closure_accuracy()
    }

    /// The stencils for `derivative` at `accuracy` along `direction`:
    /// borrowed if they are stored, built otherwise.
    fn rules(
        &self,
        direction: Direction,
        derivative: Derivative,
        accuracy: Accuracy,
    ) -> Result<Cow<'_, Stencils>, DerivativeError> {
        let order = self.grid.order().accuracy();
        let stored = match derivative {
            Derivative::First if accuracy == order => Some(&self.first),
            Derivative::Second if accuracy == order => Some(&self.second),
            Derivative::First if accuracy == self.first_raised.interior_accuracy() => {
                Some(&self.first_raised)
            }
            _ => None,
        };
        if let Some(rules) = stored {
            return Ok(Cow::Borrowed(rules));
        }
        let closure = shifted_closure(accuracy, order, self.closure_accuracy())?;
        let rules = Stencils::new(derivative, accuracy, closure)?;
        check_fits(direction, direction.axis(&self.grid), &rules)?;
        Ok(Cow::Owned(rules))
    }
}

// The public derivative operations.
impl Derivatives {
    /// The physical `derivative` of `input` along `direction`, with
    /// stencils of interior accuracy `accuracy`, written to `out` with its
    /// ghost cells filled by the output's parity.
    ///
    /// `input` and `out` are full grid functions (`dim()` values each).
    /// `parities` is the input's parity; the input's ghost cells are never
    /// read. This allocates a little scratch (see the module docs);
    /// [`Derivatives::jets_into`] does not.
    ///
    /// # Errors
    ///
    /// - [`DerivativeError::InputLength`] or
    ///   [`DerivativeError::OutputLength`] for a wrong length;
    /// - for an accuracy other than the grid order (or `order + 2` for a
    ///   first derivative), the errors of building its stencils, as in
    ///   [`Derivatives::with_closure_accuracy`].
    pub fn derivative_into(
        &self,
        direction: Direction,
        derivative: Derivative,
        accuracy: Accuracy,
        parities: Parities,
        input: &[f64],
        out: &mut [f64],
    ) -> Result<(), DerivativeError> {
        self.check_lengths(input, out)?;
        let rules = self.rules(direction, derivative, accuracy)?;
        let parity = along(parities, direction);
        let mut padded = match direction {
            Direction::Rho => Vec::new(),
            Direction::Z => vec![0.0; padded_capacity(self.grid.z())],
        };
        match derivative {
            Derivative::First => {
                self.sweep(direction, parity, input, &mut padded, &mut [(&rules, out)]);
                self.chain_first(direction, out);
            }
            Derivative::Second => {
                let first_rules = self.rules(direction, Derivative::First, accuracy)?;
                let mut u_x = vec![0.0; self.grid.dim()];
                self.sweep(
                    direction,
                    parity,
                    input,
                    &mut padded,
                    &mut [(&first_rules, &mut u_x), (&rules, out)],
                );
                self.chain_second(direction, out, &u_x);
            }
        }
        let output = output_parities(parities, Some((direction, derivative)));
        self.grid.fill_ghosts(out, output)?;
        Ok(())
    }

    /// The allocating form of [`Derivatives::derivative_into`], for tests
    /// and tools.
    ///
    /// # Errors
    ///
    /// As [`Derivatives::derivative_into`].
    pub fn derivative(
        &self,
        direction: Direction,
        derivative: Derivative,
        accuracy: Accuracy,
        parities: Parities,
        input: &[f64],
    ) -> Result<Vec<f64>, DerivativeError> {
        let mut out = vec![0.0; self.grid.dim()];
        self.derivative_into(direction, derivative, accuracy, parities, input, &mut out)?;
        Ok(out)
    }

    /// The full physical jet of all six fields, each with its own parity
    /// ([`Field::parities`]), at the grid's order. Every component has its
    /// ghost cells filled by its own parity. Does not allocate.
    ///
    /// # Errors
    ///
    /// - [`DerivativeError::Field`] (wrapping [`FieldError::WrongLength`])
    ///   if `fields` was built for a grid of a different size;
    /// - [`DerivativeError::JetsShape`] if `jets` was.
    pub fn jets_into(&self, fields: &FieldSet, jets: &mut Jets) -> Result<(), DerivativeError> {
        let grid = &self.grid;
        let dim = grid.dim();
        let expected = Field::COUNT * dim;
        if fields.as_slice().len() != expected {
            return Err(FieldError::WrongLength {
                expected,
                actual: fields.as_slice().len(),
            }
            .into());
        }
        if (jets.nr_total, jets.nz_total) != (grid.nr_total(), grid.nz_total()) {
            return Err(DerivativeError::JetsShape {
                expected_rho: grid.nr_total(),
                expected_z: grid.nz_total(),
                actual_rho: jets.nr_total,
                actual_z: jets.nz_total,
            });
        }

        // Borrow the two parts of `jets` separately: the values to write,
        // and the scratch line for the z sweep.
        let Jets { values, padded, .. } = jets;
        let per_field = JetComponent::COUNT * dim;
        for (field, block) in Field::ALL
            .into_iter()
            .zip(values.chunks_exact_mut(per_field))
        {
            let input = &fields[field];
            let parities = field.parities();
            let mut components = block.chunks_exact_mut(dim);
            let [value, d_rho, d_z, d_rho_rho, d_zz]: [&mut [f64]; JetComponent::COUNT] =
                std::array::from_fn(|_| components.next().unwrap_or_default());

            self.copy_real_cells(input, value);
            self.sweep(
                Direction::Rho,
                parities.rho,
                input,
                padded,
                &mut [(&self.first, &mut *d_rho), (&self.second, &mut *d_rho_rho)],
            );
            self.sweep(
                Direction::Z,
                parities.z,
                input,
                padded,
                &mut [(&self.first, &mut *d_z), (&self.second, &mut *d_zz)],
            );
            // The second derivative needs u_x, so it goes before the first
            // derivative is rescaled in place.
            self.chain_second(Direction::Rho, d_rho_rho, d_rho);
            self.chain_first(Direction::Rho, d_rho);
            self.chain_second(Direction::Z, d_zz, d_z);
            self.chain_first(Direction::Z, d_z);

            let outputs = [value, d_rho, d_z, d_rho_rho, d_zz];
            for (component, values) in JetComponent::ALL.into_iter().zip(outputs) {
                grid.fill_ghosts(values, output_parities(parities, component.derivative()))?;
            }
        }
        Ok(())
    }

    /// Check that `input` and `out` are grid functions on this grid.
    fn check_lengths(&self, input: &[f64], out: &[f64]) -> Result<(), DerivativeError> {
        let expected = self.grid.dim();
        if input.len() != expected {
            return Err(DerivativeError::InputLength {
                expected,
                actual: input.len(),
            });
        }
        if out.len() != expected {
            return Err(DerivativeError::OutputLength {
                expected,
                actual: out.len(),
            });
        }
        Ok(())
    }
}

// The sweeps: computational derivatives at the real cells.
impl Derivatives {
    /// Apply each stencil set in `targets` along `direction` and write the
    /// computational derivative (`h⁻ᵈ Σ w u`) at the real cells of its
    /// output. Ghost cells of the outputs are not touched; ghost cells of
    /// the input are not read.
    fn sweep(
        &self,
        direction: Direction,
        parity: Parity,
        input: &[f64],
        padded: &mut [f64],
        targets: &mut [(&Stencils, &mut [f64])],
    ) {
        match direction {
            Direction::Rho => self.sweep_rho(parity, input, targets),
            Direction::Z => self.sweep_z(parity, input, padded, targets),
        }
    }

    /// The ρ sweep. Each output z-row is a weighted sum of whole input
    /// z-rows (an axpy over contiguous memory), and the row index goes
    /// through the mirror rule.
    fn sweep_rho(&self, parity: Parity, input: &[f64], targets: &mut [(&Stencils, &mut [f64])]) {
        let grid = &self.grid;
        let ghost = grid.ghost();
        let n_total = grid.nr_total();
        let step = grid.rho().step();
        for (rules, out) in targets.iter_mut() {
            let scale = inverse_step_power(step, rules.derivative());
            for i in ghost..n_total {
                let target = &mut out[self.real_part(i)];
                target.fill(0.0);
                for (offset, weight) in rule_for_row(rules, i, n_total).iter() {
                    let (source_row, sign) = mirror(i as isize + offset as isize, ghost, parity);
                    let coefficient = sign * weight * scale;
                    let source = &input[self.real_part(source_row)];
                    for (t, u) in target.iter_mut().zip(source) {
                        *t += coefficient * u;
                    }
                }
            }
        }
    }

    /// The z sweep. Each real z-row is copied once into a padded line,
    /// with the mirror values in front; then every stencil set slides over
    /// that line with `windows`, and the closures handle the outer end.
    fn sweep_z(
        &self,
        parity: Parity,
        input: &[f64],
        padded: &mut [f64],
        targets: &mut [(&Stencils, &mut [f64])],
    ) {
        let grid = &self.grid;
        let ghost = grid.ghost();
        let row_length = grid.nz_total();
        let step = grid.z().step();
        let lowest = targets
            .iter()
            .map(|(rules, _)| lowest_read(grid.z(), rules))
            .min()
            .unwrap_or(0);
        for i in ghost..grid.nr_total() {
            let row = &input[i * row_length..(i + 1) * row_length];
            let line = pad_line(row, ghost, lowest, parity, padded);
            for (rules, out) in targets.iter_mut() {
                let scale = inverse_step_power(step, rules.derivative());
                let out_row = &mut out[i * row_length..(i + 1) * row_length];
                apply_to_line(rules, line, lowest, ghost, scale, out_row);
            }
        }
    }

    /// Copy the real cells of `input` into `out`.
    fn copy_real_cells(&self, input: &[f64], out: &mut [f64]) {
        for i in self.grid.ghost()..self.grid.nr_total() {
            let range = self.real_part(i);
            out[range.clone()].copy_from_slice(&input[range]);
        }
    }

    /// The flat indices of the real cells of z-row `i`.
    fn real_part(&self, i: usize) -> Range<usize> {
        let row_length = self.grid.nz_total();
        i * row_length + self.grid.ghost()..(i + 1) * row_length
    }
}

// The chain rule: computational derivatives to physical ones.
impl Derivatives {
    /// `u_ρ = (1/R′) u_x` at the real cells, in place (or the same on z).
    fn chain_first(&self, direction: Direction, first: &mut [f64]) {
        let factor = direction.axis(&self.grid).inv_jacobian();
        self.for_real_cells(direction, |cell, c| first[cell] *= factor[c]);
    }

    /// `u_ρρ = (1/R′²) u_xx − (R″/R′³) u_x` at the real cells, in place
    /// in `second`, reading the computational `u_x` from `first`.
    fn chain_second(&self, direction: Direction, second: &mut [f64], first: &[f64]) {
        let axis = direction.axis(&self.grid);
        let (inv_jacobian_sq, curvature) = (axis.inv_jacobian_sq(), axis.curvature());
        self.for_real_cells(direction, |cell, c| {
            second[cell] = inv_jacobian_sq[c] * second[cell] - curvature[c] * first[cell];
        });
    }

    /// Call `f(flat index, coordinate index along direction)` for every
    /// real cell.
    fn for_real_cells(&self, direction: Direction, mut f: impl FnMut(usize, usize)) {
        let grid = &self.grid;
        let ghost = grid.ghost();
        for i in ghost..grid.nr_total() {
            for j in ghost..grid.nz_total() {
                let along = match direction {
                    Direction::Rho => i,
                    Direction::Z => j,
                };
                f(grid.idx(i, j), along);
            }
        }
    }
}

/// The real cell that holds the value at index `m`, and the sign to apply:
/// the mirror rule `u[m] = s · u[2g − 1 − m]` for `m < g`.
fn mirror(m: isize, ghost: usize, parity: Parity) -> (usize, f64) {
    let g = ghost as isize;
    if m < g {
        ((2 * g - 1 - m) as usize, parity.sign())
    } else {
        (m as usize, 1.0)
    }
}

/// The rule for cell `row` on an axis of `n_total` cells: the closure
/// `outer(k)` for the last `half_width` cells, the interior rule elsewhere.
fn rule_for_row(rules: &Stencils, row: usize, n_total: usize) -> &Stencil1d {
    rules
        .outer(n_total - 1 - row)
        .unwrap_or_else(|| rules.interior())
}

/// The lowest index any real cell's rule reads on `axis` (before the
/// mirror rule). It is below the ghost width for wide stencils.
fn lowest_read(axis: &Axis, rules: &Stencils) -> isize {
    let ghost = axis.ghost() as isize;
    let last = axis.n_total() as isize - 1;
    let interior = ghost + rules.interior().first_offset() as isize;
    (0..rules.half_width())
        .filter_map(|k| {
            rules
                .outer(k)
                .map(|row| last - k as isize + row.first_offset() as isize)
        })
        .fold(interior, isize::min)
}

/// Check that every index `rules` reads on `axis` maps to a real cell.
///
/// The mirror of `m` is a real cell when `m ≥ g − n_cells`, and the
/// closure rows must be real cells themselves (`half_width ≤ n_cells`).
fn check_fits(direction: Direction, axis: &Axis, rules: &Stencils) -> Result<(), DerivativeError> {
    let n_cells = axis.n_cells();
    let lowest_allowed = axis.ghost() as isize - n_cells as isize;
    if rules.half_width() <= n_cells && lowest_read(axis, rules) >= lowest_allowed {
        Ok(())
    } else {
        Err(DerivativeError::StencilTooWide {
            direction,
            derivative: rules.derivative(),
            accuracy: rules.interior_accuracy(),
            n_cells,
        })
    }
}

/// The closure accuracy for a stencil of interior accuracy `accuracy`,
/// keeping the drop `p − q` of the grid order `p` and its closure `q`.
fn shifted_closure(
    accuracy: Accuracy,
    order: Accuracy,
    closure: Accuracy,
) -> Result<Accuracy, StencilError> {
    let (p, q) = (order.get(), closure.get());
    if q >= p {
        accuracy.raised_by(q - p)
    } else {
        // Saturating: a result below zero becomes 0, which `new` rejects.
        Accuracy::new(accuracy.get().saturating_sub(p - q))
    }
}

/// The scratch length the z sweep may need: the whole row plus every
/// mirror index down to `g − n_cells` (the limit [`check_fits`] allows).
fn padded_capacity(axis: &Axis) -> usize {
    axis.n_total() + axis.n_cells()
}

/// Fill the front of `padded` with one z-row as seen through the mirror
/// rule: `line[t]` is the value at index `t + lowest`. Returns the filled
/// part. Only the row's real cells are read.
fn pad_line<'a>(
    row: &[f64],
    ghost: usize,
    lowest: isize,
    parity: Parity,
    padded: &'a mut [f64],
) -> &'a [f64] {
    let length = (row.len() as isize - lowest) as usize;
    let line = &mut padded[..length];
    for (t, value) in line.iter_mut().enumerate() {
        let (source, sign) = mirror(t as isize + lowest, ghost, parity);
        *value = sign * row[source];
    }
    line
}

/// Apply `rules` along one padded line and write the real cells of
/// `out_row`, scaled by `scale`.
fn apply_to_line(
    rules: &Stencils,
    line: &[f64],
    lowest: isize,
    ghost: usize,
    scale: f64,
    out_row: &mut [f64],
) {
    let n_total = out_row.len();
    let half_width = rules.half_width();
    let interior = rules.interior();
    // Line position of the first point of the stencil at cell `j`.
    let start =
        |j: usize, first_offset: i32| (j as isize + first_offset as isize - lowest) as usize;

    let first_window = start(ghost, interior.first_offset());
    let windows = line[first_window..].windows(interior.weights().len());
    for (target, window) in out_row[ghost..n_total - half_width].iter_mut().zip(windows) {
        *target = scale * dot(interior.weights(), window);
    }
    for k in 0..half_width {
        if let Some(rule) = rules.outer(k) {
            let j = n_total - 1 - k;
            let first = start(j, rule.first_offset());
            let points = &line[first..first + rule.weights().len()];
            out_row[j] = scale * dot(rule.weights(), points);
        }
    }
}

/// `Σ a_k b_k`.
fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// `h⁻¹` for a first derivative, `h⁻²` for a second.
fn inverse_step_power(step: f64, derivative: Derivative) -> f64 {
    match derivative {
        Derivative::First => 1.0 / step,
        Derivative::Second => 1.0 / (step * step),
    }
}

/// The input's parity along `direction`.
fn along(parities: Parities, direction: Direction) -> Parity {
    match direction {
        Direction::Rho => parities.rho,
        Direction::Z => parities.z,
    }
}

/// The opposite parity.
fn flipped(parity: Parity) -> Parity {
    match parity {
        Parity::Even => Parity::Odd,
        Parity::Odd => Parity::Even,
    }
}

/// The parity of a derivative of a function with parities `input`: a first
/// derivative flips the parity along its own axis; a second derivative and
/// the value (`None`) keep both.
fn output_parities(input: Parities, derivative: Option<(Direction, Derivative)>) -> Parities {
    match derivative {
        Some((Direction::Rho, Derivative::First)) => Parities {
            rho: flipped(input.rho),
            z: input.z,
        },
        Some((Direction::Z, Derivative::First)) => Parities {
            rho: input.rho,
            z: flipped(input.z),
        },
        Some((_, Derivative::Second)) | None => input,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::diff;
    use crate::grid;
    use crate::mesh::{Edge, Map};
    use crate::stencil::Order;

    const EVEN: Parities = Parities {
        rho: Parity::Even,
        z: Parity::Even,
    };

    const ORDERS: [Order; 4] = [Order::Two, Order::Four, Order::Six, Order::Eight];

    fn axis(n_cells: usize, map: Map, order: Order) -> Axis {
        Axis::new(n_cells, map, Edge::Symmetry, Edge::Outer, order).unwrap()
    }

    fn grid_with(n_rho: usize, n_z: usize, rho: Map, z: Map, order: Order) -> Grid2d {
        Grid2d::new(axis(n_rho, rho, order), axis(n_z, z, order), order).unwrap()
    }

    fn uniform_grid(n_rho: usize, n_z: usize, dr: f64, dz: f64, order: Order) -> Grid2d {
        grid_with(
            n_rho,
            n_z,
            Map::Uniform { step: dr },
            Map::Uniform { step: dz },
            order,
        )
    }

    /// A function's value and its first two derivatives at one point.
    type Profile = fn(f64) -> [f64; 3];

    /// `exp(−ρ²/8)(1 + 0.3ρ²)`, even.
    fn gaussian_rho(r: f64) -> [f64; 3] {
        let e = (-r * r / 8.0).exp();
        let r2 = r * r;
        [
            e * (1.0 + 0.3 * r2),
            e * (0.35 * r - 0.075 * r2 * r),
            e * (0.35 - 0.3125 * r2 + 0.01875 * r2 * r2),
        ]
    }

    /// `exp(−z²/8) cos(z/2)`, even.
    fn gaussian_z(z: f64) -> [f64; 3] {
        let e = (-z * z / 8.0).exp();
        let (s, c) = (0.5 * z).sin_cos();
        [
            e * c,
            e * (-0.25 * z * c - 0.5 * s),
            e * ((z * z / 16.0 - 0.5) * c + 0.25 * z * s),
        ]
    }

    /// `1/(1 + x²)`, even, with power-law fall-off.
    fn lorentzian(x: f64) -> [f64; 3] {
        let d = 1.0 + x * x;
        [
            1.0 / d,
            -2.0 * x / (d * d),
            (6.0 * x * x - 2.0) / (d * d * d),
        ]
    }

    /// The jet `[u, u_ρ, u_z, u_ρρ, u_zz]` of `f(ρ) g(z)`.
    fn separable(f: Profile, g: Profile, rho: f64, z: f64) -> [f64; 5] {
        let ([f0, f1, f2], [g0, g1, g2]) = (f(rho), g(z));
        [f0 * g0, f1 * g0, f0 * g1, f2 * g0, f0 * g2]
    }

    /// Evaluate `jet(ρ, z)[component]` at every cell, ghosts included.
    fn sample(grid: &Grid2d, jet: impl Fn(f64, f64) -> [f64; 5], component: usize) -> Vec<f64> {
        let mut values = vec![0.0; grid.dim()];
        for i in 0..grid.nr_total() {
            for j in 0..grid.nz_total() {
                let (rho, z) = (grid.rho().coordinate()[i], grid.z().coordinate()[j]);
                values[grid.idx(i, j)] = jet(rho, z)[component];
            }
        }
        values
    }

    /// The flat indices of the real cells.
    fn real_cells(grid: &Grid2d) -> impl Iterator<Item = usize> + '_ {
        let g = grid.ghost();
        (g..grid.nr_total()).flat_map(move |i| (g..grid.nz_total()).map(move |j| grid.idx(i, j)))
    }

    fn max_abs(values: &[f64]) -> f64 {
        values.iter().fold(0.0, |m, v| m.max(v.abs()))
    }

    fn bits(values: &[f64]) -> Vec<u64> {
        values.iter().map(|v| v.to_bits()).collect()
    }

    /// `h^d` for the step of `direction`.
    fn step_power(grid: &Grid2d, direction: Direction, derivative: Derivative) -> f64 {
        let h = direction.axis(grid).step();
        h.powi(derivative.count() as i32)
    }

    /// The four derivative components, in jet order.
    const DERIVATIVES: [JetComponent; 4] = [
        JetComponent::DRho,
        JetComponent::DZ,
        JetComponent::DRhoRho,
        JetComponent::DZZ,
    ];

    fn split(component: JetComponent) -> (Direction, Derivative) {
        component.derivative().unwrap()
    }

    // ----- 1 and 2: agreement with v1 ------------------------------------

    const N_V1: usize = 16;
    const DR: f64 = 0.25;
    const DZ: f64 = 0.2;

    /// The signature of v1's `diff1r`, `diff1z`, `diff2r` and `diff2z`.
    type V1Operator = fn(&grid::Grid2d, &mut [f64], &[f64], diff::Parity, u32);

    fn v1_setup() -> (grid::Grid2d, Grid2d, Vec<f64>) {
        let v1 = grid::Grid2d::new(N_V1 + 4, N_V1 + 4, 2, DR, DZ);
        let v2 = uniform_grid(N_V1 + 2, N_V1 + 2, DR, DZ, Order::Four);
        let u = sample(&v2, |r, z| separable(gaussian_rho, gaussian_z, r, z), 0);
        (v1, v2, u)
    }

    /// The largest `|v2 − v1| / (max|u| / h^d)` over every cell.
    fn agreement_ratio(v2: &[f64], v1: &[f64], scale: f64) -> f64 {
        v2.iter()
            .zip(v1)
            .map(|(a, b)| (a - b).abs() / scale)
            .fold(0.0, f64::max)
    }

    #[test]
    fn order_four_agrees_with_v1() {
        let (v1_grid, v2_grid, u) = v1_setup();
        let operator = Derivatives::new(&v2_grid).unwrap();
        let fields = FieldSet::from_vec(&v2_grid, u.repeat(Field::COUNT)).unwrap();
        let mut jets = Jets::new(&v2_grid);
        operator.jets_into(&fields, &mut jets).unwrap();

        let cases: [(JetComponent, V1Operator); 4] = [
            (JetComponent::DRho, diff::diff1r),
            (JetComponent::DZ, diff::diff1z),
            (JetComponent::DRhoRho, diff::diff2r),
            (JetComponent::DZZ, diff::diff2z),
        ];
        for (component, v1_operator) in cases {
            let mut v1 = vec![0.0; v1_grid.dim()];
            v1_operator(&v1_grid, &mut v1, &u, diff::Parity::Even, 4);
            let (direction, derivative) = split(component);
            let scale = max_abs(&u) / step_power(&v2_grid, direction, derivative);
            let ratio = agreement_ratio(jets.get(Field::Psi, component), &v1, scale);
            println!("v1 agreement, {component:?}: max |v2 − v1| / (max|u|/h^d) = {ratio:.3e}");
            assert!(ratio <= 1e-13, "{component:?}: ratio {ratio:e} above 1e-13");
        }
    }

    #[test]
    fn order_plus_two_regularization_stencil_agrees_with_v1() {
        let (v1_grid, v2_grid, u) = v1_setup();
        let operator = Derivatives::new(&v2_grid).unwrap();
        let six = Accuracy::new(6).unwrap();
        let v2 = operator
            .derivative(Direction::Rho, Derivative::First, six, EVEN, &u)
            .unwrap();
        let mut v1 = vec![0.0; v1_grid.dim()];
        diff::diff1r(&v1_grid, &mut v1, &u, diff::Parity::Even, 6);
        let ratio = agreement_ratio(&v2, &v1, max_abs(&u) / DR);
        println!("v1 agreement, order 6 on the order-4 grid: ratio = {ratio:.3e}");
        assert!(ratio <= 1e-13, "order + 2: ratio {ratio:e} above 1e-13");
    }

    // ----- 3: polynomial exactness ----------------------------------------

    /// The jet of `Σ ρ^{2a} z^{2b}` over `a + b ≤ degree / 2`.
    fn even_polynomial(degree: u32, rho: f64, z: f64) -> [f64; 5] {
        // `x^n` and its first two derivatives, with `x^(negative)` terms
        // multiplied by a zero coefficient.
        let power = |x: f64, n: i32| -> [f64; 3] {
            let p = |k: i32| if k < 0 { 0.0 } else { x.powi(k) };
            let n_f = f64::from(n);
            [p(n), n_f * p(n - 1), n_f * (n_f - 1.0) * p(n - 2)]
        };
        let mut jet = [0.0; 5];
        let half = degree as i32 / 2;
        for a in 0..=half {
            for b in 0..=half - a {
                let (f, g) = (power(rho, 2 * a), power(z, 2 * b));
                let term = [
                    f[0] * g[0],
                    f[1] * g[0],
                    f[0] * g[1],
                    f[2] * g[0],
                    f[0] * g[2],
                ];
                for (sum, t) in jet.iter_mut().zip(term) {
                    *sum += t;
                }
            }
        }
        jet
    }

    #[test]
    fn even_polynomials_up_to_the_order_are_exact() {
        for order in ORDERS {
            let p = order.get();
            let grid = uniform_grid(18, 16, 0.1, 0.12, order);
            let operator = Derivatives::new(&grid).unwrap();
            let u = sample(&grid, |r, z| even_polynomial(p, r, z), 0);
            let fields = FieldSet::from_vec(&grid, u.repeat(Field::COUNT)).unwrap();
            let mut jets = Jets::new(&grid);
            operator.jets_into(&fields, &mut jets).unwrap();
            for component in DERIVATIVES {
                let (direction, derivative) = split(component);
                let exact = sample(&grid, |r, z| even_polynomial(p, r, z), component.index());
                let tolerance = 1e-12 * max_abs(&u) / step_power(&grid, direction, derivative);
                let actual = jets.get(Field::LogAlpha, component);
                for cell in real_cells(&grid) {
                    let error = (actual[cell] - exact[cell]).abs();
                    assert!(
                        error <= tolerance,
                        "order {p}, {component:?}, cell {cell}: error {error:e}, tolerance {tolerance:e}"
                    );
                }
            }
        }
    }

    // ----- 4: output parity -----------------------------------------------

    /// Assert that every ghost cell is `s_ρ^a s_z^b` times its real mirror.
    fn assert_ghost_parity(grid: &Grid2d, values: &[f64], parities: Parities, what: &str) {
        let g = grid.ghost();
        let mirror_of = |k: usize| if k < g { 2 * g - 1 - k } else { k };
        for i in 0..grid.nr_total() {
            for j in 0..grid.nz_total() {
                if i >= g && j >= g {
                    continue;
                }
                let mut sign = 1.0;
                if i < g {
                    sign *= parities.rho.sign();
                }
                if j < g {
                    sign *= parities.z.sign();
                }
                let expected = sign * values[grid.idx(mirror_of(i), mirror_of(j))];
                let actual = values[grid.idx(i, j)];
                assert_eq!(
                    actual.to_bits(),
                    expected.to_bits(),
                    "{what} at ghost ({i}, {j}): {actual:e} vs {expected:e}"
                );
            }
        }
    }

    #[test]
    fn jet_ghosts_have_the_output_parity() {
        let grid = uniform_grid(14, 12, 0.2, 0.25, Order::Four);
        let operator = Derivatives::new(&grid).unwrap();
        let u = sample(&grid, |r, z| separable(gaussian_rho, gaussian_z, r, z), 0);
        let fields = FieldSet::from_vec(&grid, u.repeat(Field::COUNT)).unwrap();
        let mut jets = Jets::new(&grid);
        operator.jets_into(&fields, &mut jets).unwrap();
        let odd_rho = Parities {
            rho: Parity::Odd,
            z: Parity::Even,
        };
        let odd_z = Parities {
            rho: Parity::Even,
            z: Parity::Odd,
        };
        for component in JetComponent::ALL {
            let expected = match component {
                JetComponent::DRho => odd_rho,
                JetComponent::DZ => odd_z,
                _ => EVEN,
            };
            assert_eq!(output_parities(EVEN, component.derivative()), expected);
            assert_ghost_parity(
                &grid,
                &jets[(Field::Beta, component)],
                expected,
                &format!("{component:?}"),
            );
        }
    }

    #[test]
    fn odd_input_gives_the_output_parity() {
        let grid = uniform_grid(14, 12, 0.2, 0.25, Order::Four);
        let operator = Derivatives::new(&grid).unwrap();
        let input = Parities {
            rho: Parity::Odd,
            z: Parity::Even,
        };
        // ρ · exp(−ρ²/8) · gaussian_z: odd in ρ, even in z.
        let u = sample(
            &grid,
            |r, z| {
                [
                    r * gaussian_rho(r)[0] * gaussian_z(z)[0],
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                ]
            },
            0,
        );
        let accuracy = Order::Four.accuracy();
        let cases = [
            (Direction::Rho, Derivative::First, EVEN),
            (
                Direction::Z,
                Derivative::First,
                Parities {
                    rho: Parity::Odd,
                    z: Parity::Odd,
                },
            ),
            (Direction::Rho, Derivative::Second, input),
            (Direction::Z, Derivative::Second, input),
        ];
        for (direction, derivative, expected) in cases {
            assert_eq!(
                output_parities(input, Some((direction, derivative))),
                expected
            );
            let out = operator
                .derivative(direction, derivative, accuracy, input, &u)
                .unwrap();
            assert_ghost_parity(
                &grid,
                &out,
                expected,
                &format!("{direction} {derivative:?}"),
            );
        }
    }

    // ----- 5: input ghosts are never read ---------------------------------

    /// `values` with every ghost cell replaced by NaN.
    fn with_nan_ghosts(grid: &Grid2d, values: &[f64]) -> Vec<f64> {
        let g = grid.ghost();
        let mut out = values.to_vec();
        for i in 0..grid.nr_total() {
            for j in 0..grid.nz_total() {
                if i < g || j < g {
                    out[grid.idx(i, j)] = f64::NAN;
                }
            }
        }
        out
    }

    #[test]
    fn input_ghosts_are_never_read() {
        let sinh = Map::Sinh {
            scale: 1.0,
            width: 0.3,
        };
        let grid = grid_with(20, 16, sinh, Map::Compactified { scale: 2.0 }, Order::Four);
        let operator = Derivatives::new(&grid).unwrap();
        let u = sample(&grid, |r, z| separable(gaussian_rho, lorentzian, r, z), 0);
        let nan = with_nan_ghosts(&grid, &u);

        let clean = FieldSet::from_vec(&grid, u.repeat(Field::COUNT)).unwrap();
        let dirty = FieldSet::from_vec(&grid, nan.repeat(Field::COUNT)).unwrap();
        let (mut clean_jets, mut dirty_jets) = (Jets::new(&grid), Jets::new(&grid));
        operator.jets_into(&clean, &mut clean_jets).unwrap();
        operator.jets_into(&dirty, &mut dirty_jets).unwrap();
        for field in Field::ALL {
            for component in JetComponent::ALL {
                let values = &dirty_jets[(field, component)];
                assert!(
                    values.iter().all(|v| v.is_finite()),
                    "{field} {component:?}"
                );
                assert_eq!(bits(values), bits(&clean_jets[(field, component)]));
            }
        }

        // The wide order + 2 stencil reaches past the ghost zone, and an odd
        // parity exercises the sign of the mirror rule.
        let six = Accuracy::new(6).unwrap();
        let odd = Parities {
            rho: Parity::Odd,
            z: Parity::Odd,
        };
        for direction in [Direction::Rho, Direction::Z] {
            for derivative in [Derivative::First, Derivative::Second] {
                for parities in [EVEN, odd] {
                    let a = operator
                        .derivative(direction, derivative, six, parities, &u)
                        .unwrap();
                    let b = operator
                        .derivative(direction, derivative, six, parities, &nan)
                        .unwrap();
                    assert!(b.iter().all(|v| v.is_finite()));
                    assert_eq!(
                        bits(&a),
                        bits(&b),
                        "{direction} {derivative:?} {parities:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn jets_match_the_one_dimensional_building_block() {
        let grid = grid_with(
            20,
            18,
            Map::Compactified { scale: 2.0 },
            Map::Sinh {
                scale: 1.0,
                width: 0.3,
            },
            Order::Six,
        );
        let operator = Derivatives::new(&grid).unwrap();
        let u = sample(&grid, |r, z| separable(lorentzian, gaussian_z, r, z), 0);
        let fields = FieldSet::from_vec(&grid, u.repeat(Field::COUNT)).unwrap();
        let mut jets = Jets::new(&grid);
        operator.jets_into(&fields, &mut jets).unwrap();
        for component in DERIVATIVES {
            let (direction, derivative) = split(component);
            let single = operator
                .derivative(direction, derivative, Order::Six.accuracy(), EVEN, &u)
                .unwrap();
            assert_eq!(bits(&single), bits(&jets[(Field::Lambda, component)]));
        }
        let mut value = u.clone();
        grid.fill_ghosts(&mut value, EVEN).unwrap();
        assert_eq!(
            bits(&value),
            bits(&jets[(Field::Lambda, JetComponent::Value)])
        );
    }

    // ----- 6: convergence ---------------------------------------------------

    /// The maximum error over the real cells of each derivative component.
    fn derivative_errors(
        map: impl Fn(usize) -> Map,
        jet: fn(f64, f64) -> [f64; 5],
        order: Order,
        n: usize,
    ) -> [f64; 4] {
        let grid = grid_with(n, n, map(n), map(n), order);
        let operator = Derivatives::new(&grid).unwrap();
        let u = sample(&grid, jet, 0);
        DERIVATIVES.map(|component| {
            let (direction, derivative) = split(component);
            let actual = operator
                .derivative(direction, derivative, order.accuracy(), EVEN, &u)
                .unwrap();
            let exact = sample(&grid, jet, component.index());
            real_cells(&grid)
                .map(|cell| (actual[cell] - exact[cell]).abs())
                .fold(0.0, f64::max)
        })
    }

    /// The observed orders `log2(e_N / e_2N)` must reach `p − 0.3` on each
    /// of the pairs N = 64 → 128 and 128 → 256 whose finer error is above
    /// the roundoff floor at its own N. If neither is, the coarser pair
    /// 32 → 64 is asserted instead. If that one is at roundoff too, the
    /// case is converged to roundoff and passes. Pairs at roundoff are
    /// printed with a flag but not asserted. Prints the table (the three
    /// finest errors and all three rates) before asserting.
    fn assert_converges(name: &str, map: impl Fn(usize) -> Map, jet: fn(f64, f64) -> [f64; 5]) {
        const SIZES: [usize; 4] = [32, 64, 128, 256];
        let mut failures = Vec::new();
        for order in ORDERS {
            let p = f64::from(order.get());
            let errors: Vec<[f64; 4]> = SIZES
                .into_iter()
                .map(|n| derivative_errors(&map, jet, order, n))
                .collect();
            for (c, component) in DERIVATIVES.into_iter().enumerate() {
                let e: Vec<f64> = errors.iter().map(|row| row[c]).collect();
                let (direction, derivative) = split(component);
                // above[k]: e[k] is above the roundoff floor at SIZES[k].
                let above: Vec<bool> = SIZES
                    .into_iter()
                    .zip(&e)
                    .map(|(n, &error)| {
                        let grid = grid_with(n, n, map(n), map(n), order);
                        above_roundoff(error, direction.axis(&grid).step(), derivative)
                    })
                    .collect();
                let rates: Vec<f64> = e.windows(2).map(|w| (w[0] / w[1]).log2()).collect();
                let flag = |k: usize| if above[k + 1] { "" } else { " (roundoff)" };
                println!(
                    "| {name} | {p} | {component:?} | {:.2e} | {:.2e} | {:.2e} | {:.2}{} | {:.2}{} | {:.2}{} |",
                    e[1],
                    e[2],
                    e[3],
                    rates[0],
                    flag(0),
                    rates[1],
                    flag(1),
                    rates[2],
                    flag(2),
                );
                // Assert the 64 → 128 and 128 → 256 rates whose finer error is
                // above roundoff. If neither qualifies, fall back to the
                // coarser 32 → 64 pair (the brief's "use the coarser pair").
                // If that is also at roundoff, the error is already at the
                // roundoff floor at N = 64, which passes: there is no
                // measurable truncation error left to have an order.
                let mut asserted: Vec<f64> = (1..rates.len())
                    .filter(|&k| above[k + 1])
                    .map(|k| rates[k])
                    .collect();
                if asserted.is_empty() && above[1] {
                    asserted.push(rates[0]);
                }
                if asserted.iter().any(|&rate| rate < p - 0.3) {
                    failures.push(format!(
                        "{name}, order {p}, {component:?}: rates {rates:.2?}, above roundoff {above:?}"
                    ));
                }
            }
        }
        assert!(failures.is_empty(), "below order − 0.3: {failures:#?}");
    }

    /// Whether a max error is above the roundoff floor. A stencil
    /// sum loses about `ε · Σ|w| · max|u|` to roundoff before the `h⁻ᵈ`
    /// scaling. With `Σ|w|` up to about 10 in the interior and a margin of
    /// 10, the floor is `100 · ε / h^d`, with `h` the computational step of
    /// that grid (both test functions have `max|u| = 1`). A rate whose finer
    /// error is below it is not asserted.
    fn above_roundoff(error: f64, step: f64, derivative: Derivative) -> bool {
        error > 100.0 * f64::EPSILON / step.powi(derivative.count() as i32)
    }

    fn gaussian_jet(rho: f64, z: f64) -> [f64; 5] {
        separable(gaussian_rho, gaussian_z, rho, z)
    }

    fn lorentzian_jet(rho: f64, z: f64) -> [f64; 5] {
        separable(lorentzian, lorentzian, rho, z)
    }

    #[test]
    fn converges_at_the_order_on_a_uniform_grid() {
        assert_converges(
            "uniform",
            |n| Map::Uniform {
                step: 12.0 / n as f64,
            },
            gaussian_jet,
        );
    }

    #[test]
    fn converges_at_the_order_on_a_compactified_grid() {
        assert_converges(
            "compactified",
            |_| Map::Compactified { scale: 2.0 },
            lorentzian_jet,
        );
    }

    #[test]
    fn converges_at_the_order_on_a_sinh_grid() {
        assert_converges(
            "sinh",
            |_| Map::Sinh {
                scale: 1.0,
                width: 0.3,
            },
            gaussian_jet,
        );
    }

    // ----- 7: errors ----------------------------------------------------------

    fn small_grid() -> Grid2d {
        uniform_grid(10, 9, 0.1, 0.1, Order::Four)
    }

    #[test]
    fn wrong_input_length_is_an_error() {
        let grid = small_grid();
        let operator = Derivatives::new(&grid).unwrap();
        let mut out = vec![0.0; grid.dim()];
        let error = operator
            .derivative_into(
                Direction::Rho,
                Derivative::First,
                Order::Four.accuracy(),
                EVEN,
                &[0.0; 3],
                &mut out,
            )
            .unwrap_err();
        assert_eq!(
            error,
            DerivativeError::InputLength {
                expected: grid.dim(),
                actual: 3
            }
        );
        assert_eq!(
            error.to_string(),
            "the input grid function needs 132 values, got 3"
        );
    }

    #[test]
    fn wrong_output_length_is_an_error() {
        let grid = small_grid();
        let operator = Derivatives::new(&grid).unwrap();
        let input = vec![0.0; grid.dim()];
        let error = operator
            .derivative_into(
                Direction::Z,
                Derivative::Second,
                Order::Four.accuracy(),
                EVEN,
                &input,
                &mut [0.0; 5],
            )
            .unwrap_err();
        assert_eq!(
            error,
            DerivativeError::OutputLength {
                expected: grid.dim(),
                actual: 5
            }
        );
    }

    #[test]
    fn fields_on_another_grid_are_an_error() {
        let grid = small_grid();
        let operator = Derivatives::new(&grid).unwrap();
        let other = uniform_grid(11, 9, 0.1, 0.1, Order::Four);
        let fields = FieldSet::zeros(&other);
        let mut jets = Jets::new(&grid);
        let error = operator.jets_into(&fields, &mut jets).unwrap_err();
        assert_eq!(
            error,
            DerivativeError::Field(FieldError::WrongLength {
                expected: Field::COUNT * grid.dim(),
                actual: Field::COUNT * other.dim()
            })
        );
    }

    #[test]
    fn jets_for_another_grid_are_an_error() {
        let grid = small_grid();
        let operator = Derivatives::new(&grid).unwrap();
        // 12 × 11 and 11 × 12 cells: the same `dim`, a different shape.
        let transposed = uniform_grid(9, 10, 0.1, 0.1, Order::Four);
        assert_eq!(transposed.dim(), grid.dim());
        let mut jets = Jets::new(&transposed);
        let error = operator
            .jets_into(&FieldSet::zeros(&grid), &mut jets)
            .unwrap_err();
        assert_eq!(
            error,
            DerivativeError::JetsShape {
                expected_rho: 12,
                expected_z: 11,
                actual_rho: 11,
                actual_z: 12
            }
        );
        assert_eq!(
            error.to_string(),
            "the jets were built for a 11 × 12 grid, but the grid is 12 × 11"
        );
    }

    #[test]
    fn closure_that_misses_its_own_cell_is_an_error() {
        let grid = uniform_grid(12, 12, 0.1, 0.1, Order::Eight);
        let error =
            Derivatives::with_closure_accuracy(&grid, Accuracy::new(2).unwrap()).unwrap_err();
        assert_eq!(
            error,
            DerivativeError::Stencil(StencilError::ClosureTooShort { row: 3, points: 3 })
        );
    }

    #[test]
    fn on_demand_accuracy_out_of_range_is_an_error() {
        let grid = small_grid();
        let operator =
            Derivatives::with_closure_accuracy(&grid, Accuracy::new(2).unwrap()).unwrap();
        assert_eq!(operator.closure_accuracy().get(), 2);
        // Interior 2 with the drop of 2 would need closure accuracy 0.
        let input = vec![0.0; grid.dim()];
        let error = operator
            .derivative(
                Direction::Rho,
                Derivative::First,
                Accuracy::new(2).unwrap(),
                EVEN,
                &input,
            )
            .unwrap_err();
        assert_eq!(
            error,
            DerivativeError::Stencil(StencilError::InvalidAccuracy(0))
        );
    }

    #[test]
    fn stencil_wider_than_the_axis_is_an_error() {
        // Order 2 allows 6 cells; an accuracy-12 second derivative needs
        // 14-point closures, which cannot fit even with mirror values.
        let grid = uniform_grid(6, 6, 0.1, 0.1, Order::Two);
        let operator = Derivatives::new(&grid).unwrap();
        let input = vec![0.0; grid.dim()];
        let twelve = Accuracy::new(12).unwrap();
        let error = operator
            .derivative(Direction::Z, Derivative::Second, twelve, EVEN, &input)
            .unwrap_err();
        assert_eq!(
            error,
            DerivativeError::StencilTooWide {
                direction: Direction::Z,
                derivative: Derivative::Second,
                accuracy: twelve,
                n_cells: 6
            }
        );
        assert_eq!(
            error.to_string(),
            "a Second-derivative stencil of accuracy 12 does not fit on the z axis of 6 cells"
        );
    }

    #[test]
    fn grid_errors_pass_through() {
        let inner = GridError::WrongLength {
            expected: 4,
            actual: 3,
        };
        let error = DerivativeError::from(inner.clone());
        assert_eq!(error, DerivativeError::Grid(inner.clone()));
        assert_eq!(error.to_string(), inner.to_string());
    }

    #[test]
    fn components_are_in_index_order() {
        for (k, component) in JetComponent::ALL.into_iter().enumerate() {
            assert_eq!(component.index(), k);
        }
        assert_eq!(JetComponent::Value.derivative(), None);
        assert_eq!(Direction::Rho.to_string(), "rho");
    }
}
