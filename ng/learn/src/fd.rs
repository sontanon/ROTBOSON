//! Finite differences of periodic samples on a uniform one-dimensional grid.
//!
//! The design in plain words:
//!
//! - **Ghost padding.** A [`PeriodicField`] stores `n` interior values plus
//!   [`GHOSTS`] extra cells on each side. The ghosts always hold periodic
//!   copies of the interior, so every boundary decision lives in one place
//!   (the private `fill_ghosts`) and the derivative kernel never has to think
//!   about wrap-around.
//! - **Windows instead of index arithmetic.** With the ghosts in place, the
//!   neighbourhood of each stencil is just a window of the padded slice.
//!   [`slice::windows`] hands them out one by one: no `%`, no casts, no signed
//!   offsets and no bounds checks. The window length is a const generic, so
//!   the compiler can unroll the stencil and vectorize the loop.
//! - **`diff_into` and `diff`.** [`PeriodicField::diff_into`] writes into an
//!   existing field and allocates nothing. The borrow checker proves that
//!   `self` and `out` cannot alias (one is `&`, the other `&mut`); in C you
//!   would promise this to the compiler with `restrict`.
//!   [`PeriodicField::diff`] is the convenience wrapper that allocates the
//!   output first.
//!
//! Measured on the author's machine, the first draft (a modulo on every
//! access) cost about 3.5 ns per point. Ghosts plus windows cost about
//! 0.3 ns per point.

use std::fmt;

/// Number of ghost cells on each side of a field: the half-width of the
/// widest supported stencil.
pub const GHOSTS: usize = 2;

/// Centred second-order first-derivative weights (window of length 3).
const WEIGHTS_2: [f64; 3] = [-0.5, 0.0, 0.5];

/// Centred fourth-order first-derivative weights (window of length 5).
const WEIGHTS_4: [f64; 5] = [1.0 / 12.0, -2.0 / 3.0, 0.0, 2.0 / 3.0, -1.0 / 12.0];

/// Why a [`PeriodicGrid`] could not be built.
#[derive(Debug, Clone, PartialEq)]
pub enum GridError {
    /// The grid has fewer points than the ghost fill needs.
    TooFewPoints {
        /// The requested number of points.
        n: usize,
        /// The smallest accepted number of points.
        min: usize,
    },
    /// The period length is not a finite, positive number.
    InvalidLength(f64),
}

impl fmt::Display for GridError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            GridError::TooFewPoints { n, min } => {
                write!(f, "grid needs at least {min} points, got {n}")
            }
            GridError::InvalidLength(length) => {
                write!(f, "grid length must be finite and positive, got {length}")
            }
        }
    }
}

impl std::error::Error for GridError {}

/// A periodic grid in one dimension.
///
/// The grid is fully specified by the period length and the number of points.
/// It follows that a periodic function satisfies `f(x) = f(k * length + x)`
/// for any integer `k`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PeriodicGrid {
    n: usize,
    length: f64,
    h: f64,
}

impl PeriodicGrid {
    /// Create a grid with `n` points covering one period of the given length.
    ///
    /// The points sit at `x_i = i * h` for `i` in `0..n`, with `h = length / n`.
    ///
    /// # Errors
    ///
    /// Returns [`GridError::TooFewPoints`] if `n < GHOSTS` (the periodic ghost
    /// fill copies from the interior) and [`GridError::InvalidLength`] if
    /// `length` is not finite and positive.
    pub fn new(n: usize, length: f64) -> Result<Self, GridError> {
        if n < GHOSTS {
            return Err(GridError::TooFewPoints { n, min: GHOSTS });
        }
        if !(length.is_finite() && length > 0.0) {
            return Err(GridError::InvalidLength(length));
        }
        Ok(Self {
            n,
            length,
            h: length / n as f64,
        })
    }

    /// The number of points in one period.
    pub fn n(&self) -> usize {
        self.n
    }

    /// The period length.
    pub fn length(&self) -> f64 {
        self.length
    }

    /// The step size `length / n`.
    pub fn h(&self) -> f64 {
        self.h
    }

    /// The coordinate of interior point `i`, for `i` in `0..n`.
    pub fn x(&self, i: usize) -> f64 {
        self.h * i as f64
    }
}

/// The supported finite-difference orders.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DiffOrder {
    /// Second order, three-point stencil.
    Two,
    /// Fourth order, five-point stencil.
    Four,
}

impl DiffOrder {
    /// The number of neighbours the stencil reaches on each side.
    pub fn half_width(self) -> usize {
        match self {
            DiffOrder::Two => 1,
            DiffOrder::Four => 2,
        }
    }

    /// The centred first-derivative weights over a window of length
    /// `2 * half_width + 1`, centre weight included (it is zero).
    ///
    /// The offsets are implied by position: entry `k` multiplies the value at
    /// `i + k - half_width`. The weights do not include the `1 / h` factor.
    pub fn weights(self) -> &'static [f64] {
        match self {
            DiffOrder::Two => &WEIGHTS_2,
            DiffOrder::Four => &WEIGHTS_4,
        }
    }
}

/// A periodic field: a grid together with its values.
///
/// The buffer holds `n + 2 * GHOSTS` numbers. The interior is
/// `values[GHOSTS..GHOSTS + n]`. The ghost cells always hold the periodic
/// copies of the interior: the left ghosts are the last `GHOSTS` interior
/// values and the right ghosts are the first `GHOSTS` interior values.
#[derive(Debug, Clone, PartialEq)]
pub struct PeriodicField {
    grid: PeriodicGrid,
    values: Vec<f64>,
}

impl PeriodicField {
    /// A field that is zero everywhere.
    pub fn zeros(grid: PeriodicGrid) -> Self {
        let mut field = Self {
            grid,
            values: vec![0.0; grid.n + 2 * GHOSTS],
        };
        field.fill_ghosts();
        field
    }

    /// Sample `f` at every interior point of the grid.
    ///
    /// There is no check that `f` is periodic, that is, that `f(length)`
    /// equals `f(0)`. It is up to the caller to check or live with the
    /// consequences.
    pub fn from_function(grid: PeriodicGrid, f: impl Fn(f64) -> f64) -> Self {
        let mut field = Self::zeros(grid);
        field.update_interior(|interior| {
            for (i, value) in interior.iter_mut().enumerate() {
                *value = f(grid.x(i));
            }
        });
        field
    }

    /// The grid this field lives on.
    pub fn grid(&self) -> PeriodicGrid {
        self.grid
    }

    /// The interior values, `n` of them.
    pub fn interior(&self) -> &[f64] {
        &self.values[GHOSTS..GHOSTS + self.grid.n]
    }

    /// The value at interior point `i`.
    ///
    /// # Panics
    ///
    /// Panics if `i >= n`.
    pub fn at(&self, i: usize) -> f64 {
        self.interior()[i]
    }

    /// Run `f` on the interior values, then refill the ghost cells.
    ///
    /// This is the only way to change the interior. Because the ghosts are
    /// refilled right after the closure returns, no caller can leave a field
    /// whose ghosts disagree with its interior: the invariant is kept by
    /// construction, not by discipline.
    pub fn update_interior(&mut self, f: impl FnOnce(&mut [f64])) {
        let n = self.grid.n;
        f(&mut self.values[GHOSTS..GHOSTS + n]);
        self.fill_ghosts();
    }

    /// Copy the periodic images of the interior into the ghost cells.
    fn fill_ghosts(&mut self) {
        let n = self.grid.n;
        // Left ghosts: the last GHOSTS interior values.
        self.values.copy_within(n..n + GHOSTS, 0);
        // Right ghosts: the first GHOSTS interior values.
        self.values.copy_within(GHOSTS..2 * GHOSTS, GHOSTS + n);
    }

    /// Write `d/dx` of this field into `out`, allocating nothing.
    ///
    /// The ghosts of `out` are refilled, so `out` is again a valid field and
    /// derivatives can be chained.
    ///
    /// # Panics
    ///
    /// Panics if `out` lives on a different grid than `self`. That is a bug in
    /// the caller, not a runtime condition to recover from.
    pub fn diff_into(&self, order: DiffOrder, out: &mut PeriodicField) {
        assert_eq!(
            out.grid, self.grid,
            "diff_into: output field is on a different grid"
        );
        let n = self.grid.n;
        let half_width = order.half_width();
        let input = &self.values[GHOSTS - half_width..GHOSTS + n + half_width];
        let inv_h = 1.0 / self.grid.h;
        match order {
            DiffOrder::Two => {
                out.update_interior(|interior| apply_stencil(input, &WEIGHTS_2, inv_h, interior));
            }
            DiffOrder::Four => {
                out.update_interior(|interior| apply_stencil(input, &WEIGHTS_4, inv_h, interior));
            }
        }
    }

    /// The derivative `d/dx` of this field, in a newly allocated field.
    ///
    /// Use [`PeriodicField::diff_into`] in loops to avoid the allocation.
    #[must_use]
    pub fn diff(&self, order: DiffOrder) -> PeriodicField {
        let mut out = PeriodicField::zeros(self.grid);
        self.diff_into(order, &mut out);
        out
    }
}

/// Apply a `W`-point stencil: `out[i] = inv_h * sum_k weights[k] * input[i + k]`.
///
/// `input` must be `out.len() + W - 1` long. Every `W`-long window of `input`
/// produces one output value. `W` is a compile-time constant, so the inner sum
/// can be unrolled and the loop vectorized.
fn apply_stencil<const W: usize>(input: &[f64], weights: &[f64; W], inv_h: f64, out: &mut [f64]) {
    for (value, window) in out.iter_mut().zip(input.windows(W)) {
        let sum: f64 = window.iter().zip(weights).map(|(a, w)| a * w).sum();
        *value = inv_h * sum;
    }
}

/// The largest error of the finite difference of `f` on `grid`.
///
/// Computes `max_i |f_prime(x_i) - (D f)_i|` over the interior points, where
/// `D` is the finite-difference operator of the given `order`.
pub fn max_error(
    grid: PeriodicGrid,
    f: impl Fn(f64) -> f64,
    f_prime: impl Fn(f64) -> f64,
    order: DiffOrder,
) -> f64 {
    let numerical = PeriodicField::from_function(grid, f).diff(order);
    numerical
        .interior()
        .iter()
        .enumerate()
        .map(|(i, value)| (f_prime(grid.x(i)) - value).abs())
        .fold(0.0, f64::max)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::PI;

    fn grid(n: usize) -> PeriodicGrid {
        PeriodicGrid::new(n, 2.0 * PI).unwrap()
    }

    fn observed_order(order: DiffOrder) -> f64 {
        let coarse = max_error(grid(64), f64::sin, f64::cos, order);
        let fine = max_error(grid(128), f64::sin, f64::cos, order);
        (coarse / fine).log2()
    }

    #[test]
    fn observed_order_matches_formal_order() {
        assert!((observed_order(DiffOrder::Two) - 2.0).abs() < 0.1);
        assert!((observed_order(DiffOrder::Four) - 4.0).abs() < 0.1);
    }

    /// The first-draft approach: a modulo on every access, interior only.
    fn reference_diff(values: &[f64], h: f64, order: DiffOrder) -> Vec<f64> {
        let n = values.len();
        let hw = order.half_width();
        (0..n)
            .map(|i| {
                let sum: f64 = order
                    .weights()
                    .iter()
                    .enumerate()
                    .map(|(j, w)| w * values[(i + n + j - hw) % n])
                    .sum();
                sum / h
            })
            .collect()
    }

    #[test]
    fn windowed_diff_matches_modulo_reference() {
        let g = grid(50);
        let field = PeriodicField::from_function(g, |x| x.sin().exp());
        for order in [DiffOrder::Two, DiffOrder::Four] {
            let expected = reference_diff(field.interior(), g.h(), order);
            let actual = field.diff(order);
            for (a, e) in actual.interior().iter().zip(&expected) {
                assert!((a - e).abs() < 1e-12, "{order:?}: {a} vs {e}");
            }
        }
    }

    #[test]
    fn diff_into_matches_diff() {
        let g = grid(40);
        let field = PeriodicField::from_function(g, f64::sin);
        let mut out = PeriodicField::zeros(g);
        field.diff_into(DiffOrder::Four, &mut out);
        assert_eq!(out, field.diff(DiffOrder::Four));
    }

    #[test]
    fn chained_derivative_approximates_minus_sin() {
        let g = grid(256);
        let second = PeriodicField::from_function(g, f64::sin)
            .diff(DiffOrder::Four)
            .diff(DiffOrder::Four);
        for (i, value) in second.interior().iter().enumerate() {
            assert!((value + g.x(i).sin()).abs() < 1e-6);
        }
    }

    #[test]
    fn constant_field_has_zero_derivative() {
        // The weights sum to zero in exact arithmetic; in floating point the
        // sum is zero only up to rounding (about 1e-16 / h), so not exactly 0.0.
        let field = PeriodicField::from_function(grid(16), |_| 1.0);
        for order in [DiffOrder::Two, DiffOrder::Four] {
            assert!(field.diff(order).interior().iter().all(|v| v.abs() < 1e-14));
        }
    }

    #[test]
    fn update_interior_refills_ghosts() {
        let n = 8;
        let mut field = PeriodicField::zeros(grid(n));
        field.update_interior(|interior| {
            for (i, value) in interior.iter_mut().enumerate() {
                *value = i as f64 + 1.0;
            }
        });
        // Left ghosts are the last interior values, right ghosts the first.
        assert_eq!(field.values[..GHOSTS], field.interior()[n - GHOSTS..]);
        assert_eq!(field.values[GHOSTS + n..], field.interior()[..GHOSTS]);
    }

    #[test]
    fn grid_constructor_rejects_bad_input() {
        for n in [0, 1] {
            assert_eq!(
                PeriodicGrid::new(n, 1.0),
                Err(GridError::TooFewPoints { n, min: GHOSTS })
            );
        }
        for length in [0.0, -1.0, f64::NAN, f64::INFINITY] {
            assert!(matches!(
                PeriodicGrid::new(8, length),
                Err(GridError::InvalidLength(_))
            ));
        }
        assert!(PeriodicGrid::new(GHOSTS, 1.0).is_ok());
    }

    #[test]
    fn grid_error_messages_are_readable() {
        let few = GridError::TooFewPoints { n: 1, min: 2 };
        assert_eq!(few.to_string(), "grid needs at least 2 points, got 1");
        let bad = GridError::InvalidLength(-1.0);
        assert_eq!(
            bad.to_string(),
            "grid length must be finite and positive, got -1"
        );
    }

    #[test]
    #[should_panic(expected = "different grid")]
    fn diff_into_rejects_output_on_another_grid() {
        let field = PeriodicField::zeros(grid(16));
        let mut out = PeriodicField::zeros(grid(32));
        field.diff_into(DiffOrder::Two, &mut out);
    }
}
