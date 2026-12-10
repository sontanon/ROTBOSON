//! Finite-difference stencils of any even accuracy, built at runtime with
//! Fornberg's algorithm.
//!
//! # What a stencil is
//!
//! A stencil estimates a derivative from nearby grid values. On a grid of
//! step `h`, with integer offsets `s_j`, the `d`-th derivative is
//!
//! ```text
//! u^(d)(x)  ≈  h^-d · Σ_j w_j · u(x + s_j h).
//! ```
//!
//! The weights `w_j` are pure numbers: they do not depend on `h`. They are
//! fixed by asking the sum to be exact for every polynomial of degree below
//! `n` (the number of points). Expanding `u(x + s_j h)` in a Taylor series
//! turns that into the *moment conditions*
//!
//! ```text
//! Σ_j w_j · s_j^m  =  d! · δ_{m,d}        for m = 0, 1, …, n − 1,
//! ```
//!
//! an `n × n` Vandermonde system with a unique solution for distinct
//! offsets. With `n` points the error is `O(h^(n−d))` in general, so the
//! accuracy is `n − d`. A centred stencil for an even derivative gains one
//! order by symmetry: the 5-point centred `u''` is fourth order.
//!
//! # Fornberg's algorithm
//!
//! Solving a Vandermonde system directly is ill-conditioned. Fornberg
//! (Math. Comp. 51, 699, 1988) gives a recursion that adds one node at a time
//! and updates the weights for every derivative order at once. It is cheap,
//! numerically stable, and works for any distinct nodes, not only integers.
//! [`fornberg_weights`] implements it.
//!
//! # Interior and outer closure rows
//!
//! At accuracy `p` the interior rule is centred, on offsets `−p/2 ..= p/2`,
//! for both derivatives. Near the outer edge of the grid that rule would
//! read past the last point, so the last `p/2` rows use *closures*: rules
//! that lean inwards. Number those rows by `k`, the distance from the last
//! grid point (`k = 0` is the last point). With closure accuracy `q`, row
//! `k` uses `n = q + d` points at offsets
//!
//! ```text
//! −(n − 1 − k) ..= k
//! ```
//!
//! so it reaches exactly to the last point. For `k = 0` the rule is fully
//! one-sided; for `k > 0` it is semi-one-sided. At accuracy 4, first
//! derivative, this gives the C solver's `(3, 10, −18, 6, −1)/12` on offsets
//! `+1 ..= −3` for `k = 1`, and `(25, −48, 36, −16, 3)/12` on `0 ..= −4` for
//! `k = 0`. The tests check every closure the C solver uses.
//!
//! The axis and the equator are not handled here: there the grid has
//! ghost points filled by parity, and the interior rule applies unchanged.

use std::fmt;

/// Everything that can go wrong while building a stencil.
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
pub enum StencilError {
    /// The requested accuracy is odd, zero, or above [`Accuracy::MAX`].
    #[error("accuracy {0} is not an even number from 2 to {max}", max = Accuracy::MAX)]
    InvalidAccuracy(u32),
    /// The configuration asked for an order that [`Order`] does not offer.
    #[error("order {0} is not supported: use 2, 4, 6 or 8")]
    UnsupportedOrder(u32),
    /// Fornberg's recursion needs at least `max_derivative + 1` nodes.
    #[error("{nodes} nodes cannot give a derivative of order {max_derivative}: need at least {needed}", needed = max_derivative + 1)]
    TooFewNodes {
        /// How many nodes were given.
        nodes: usize,
        /// The highest derivative that was asked for.
        max_derivative: usize,
    },
    /// Two nodes are at the same place, so the weights are not defined.
    #[error("nodes {first} and {second} are both at {value}")]
    DuplicateNode {
        /// Index of the first of the two equal nodes.
        first: usize,
        /// Index of the second of the two equal nodes.
        second: usize,
        /// Their common position.
        value: f64,
    },
    /// A node or the evaluation point is infinite or NaN.
    #[error("the evaluation point and every node must be finite numbers")]
    NonFinite,
    /// A closure row would not reach its own grid point.
    #[error(
        "closure row {row} needs {points} points ending {row} cells to its right, \
         so it would not contain its own point: raise the closure accuracy"
    )]
    ClosureTooShort {
        /// The row's distance from the last grid point.
        row: usize,
        /// The number of points the closure rule has.
        points: usize,
    },
}

/// The order of accuracy that a configuration file can ask for.
///
/// This is the user-facing choice. Internally the solver may need a higher
/// accuracy (see [`Accuracy`]), for example `order + 2` for the
/// regularization terms.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Order {
    /// Second order.
    Two,
    /// Fourth order (the C solver's production order).
    Four,
    /// Sixth order.
    Six,
    /// Eighth order.
    Eight,
}

impl Order {
    /// The order as a number: 2, 4, 6 or 8.
    pub fn get(self) -> u32 {
        match self {
            Order::Two => 2,
            Order::Four => 4,
            Order::Six => 6,
            Order::Eight => 8,
        }
    }

    /// The internal stencil accuracy that matches this order.
    pub fn accuracy(self) -> Accuracy {
        // Every order is an even number from 2 to 8, so it is a valid
        // accuracy by construction: no check needed.
        Accuracy(self.get())
    }
}

impl TryFrom<u32> for Order {
    type Error = StencilError;

    /// Read an order from a number, as it comes from a TOML file.
    fn try_from(order: u32) -> Result<Self, Self::Error> {
        match order {
            2 => Ok(Order::Two),
            4 => Ok(Order::Four),
            6 => Ok(Order::Six),
            8 => Ok(Order::Eight),
            other => Err(StencilError::UnsupportedOrder(other)),
        }
    }
}

impl From<Order> for u32 {
    /// The order as a number: 2, 4, 6 or 8.
    fn from(order: Order) -> Self {
        order.get()
    }
}

impl fmt::Display for Order {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.get())
    }
}

/// The accuracy of a stencil: any even number from 2 to [`Accuracy::MAX`].
///
/// The field is private, so the only way to build an `Accuracy` is through
/// [`Accuracy::new`] (or [`Order::accuracy`]), which checks the value. Code
/// that receives an `Accuracy` never has to check it again.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Accuracy(u32);

impl Accuracy {
    /// The highest accuracy offered. Order 8 with its `order + 2`
    /// regularization needs 10; 12 leaves one step of headroom. Wider
    /// stencils lose digits to roundoff in f64.
    pub const MAX: u32 = 12;

    /// Check that `p` is an even number from 2 to [`Accuracy::MAX`].
    ///
    /// # Errors
    ///
    /// [`StencilError::InvalidAccuracy`] if it is not.
    pub fn new(p: u32) -> Result<Self, StencilError> {
        if (2..=Self::MAX).contains(&p) && p % 2 == 0 {
            Ok(Accuracy(p))
        } else {
            Err(StencilError::InvalidAccuracy(p))
        }
    }

    /// The accuracy as a number.
    pub fn get(self) -> u32 {
        self.0
    }

    /// This accuracy plus `k`, for example `raised_by(2)` for the
    /// `order + 2` regularization stencils.
    ///
    /// # Errors
    ///
    /// [`StencilError::InvalidAccuracy`] if the result is odd or above
    /// [`Accuracy::MAX`].
    pub fn raised_by(self, k: u32) -> Result<Self, StencilError> {
        // Saturating: an overflow gives u32::MAX, which `new` rejects.
        Accuracy::new(self.0.saturating_add(k))
    }

    /// The half-width of the centred stencil, `p/2`.
    pub fn half_width(self) -> usize {
        (self.0 / 2) as usize
    }
}

impl fmt::Display for Accuracy {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.0)
    }
}

/// Which derivative a stencil approximates.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Derivative {
    /// The first derivative, `u'`.
    First,
    /// The second derivative, `u''`.
    Second,
}

impl Derivative {
    /// How many times the function is differentiated: 1 or 2.
    pub fn count(self) -> usize {
        match self {
            Derivative::First => 1,
            Derivative::Second => 2,
        }
    }
}

/// Fornberg's weights for derivatives `0 ..= max_derivative` at `at`, on the
/// given nodes.
///
/// The result `w` has `max_derivative + 1` rows. `w[m][j]` is the weight of
/// node `j` for the `m`-th derivative, so
/// `u^(m)(at) ≈ Σ_j w[m][j] · u(nodes[j])`. Row 0 holds the interpolation
/// weights. The nodes may be in any order and need not be equally spaced.
///
/// # Errors
///
/// - [`StencilError::TooFewNodes`] if there are fewer than
///   `max_derivative + 1` nodes;
/// - [`StencilError::DuplicateNode`] if two nodes are equal;
/// - [`StencilError::NonFinite`] if `at` or a node is infinite or NaN.
///
/// These checks make every division in the recursion a division by a
/// nonzero difference of nodes.
pub fn fornberg_weights(
    at: f64,
    nodes: &[f64],
    max_derivative: usize,
) -> Result<Vec<Vec<f64>>, StencilError> {
    let n = nodes.len();
    if n < max_derivative + 1 {
        return Err(StencilError::TooFewNodes {
            nodes: n,
            max_derivative,
        });
    }
    if !at.is_finite() || nodes.iter().any(|x| !x.is_finite()) {
        return Err(StencilError::NonFinite);
    }
    if let Some((first, second)) = first_duplicate(nodes) {
        return Err(StencilError::DuplicateNode {
            first,
            second,
            value: nodes[first],
        });
    }

    // `w[m][j]`, all zero to start. The recursion adds node `i` at step `i`,
    // updating the weights of the nodes already seen (`j < i`) and computing
    // those of the new node.
    let mut w = vec![vec![0.0; n]; max_derivative + 1];
    w[0][0] = 1.0;
    // Product of (x_{i-1} - x_j) over j < i-1, from the previous step.
    let mut previous_product = 1.0;
    // Distance from the evaluation point to the current node.
    let mut distance = nodes[0] - at;
    for i in 1..n {
        let highest = i.min(max_derivative);
        let mut product = 1.0;
        let previous_distance = distance;
        distance = nodes[i] - at;
        for j in 0..i {
            // Nonzero: the nodes are distinct.
            let gap = nodes[i] - nodes[j];
            product *= gap;
            if j == i - 1 {
                // Weights of the new node `i`, from those of node `i - 1`.
                for m in (1..=highest).rev() {
                    w[m][i] = previous_product
                        * (m as f64 * w[m - 1][i - 1] - previous_distance * w[m][i - 1])
                        / product;
                }
                w[0][i] = -previous_product * previous_distance * w[0][i - 1] / product;
            }
            // Update the weights of the old node `j`. Going down in `m`
            // reads `w[m - 1][j]` before it is overwritten.
            for m in (1..=highest).rev() {
                w[m][j] = (distance * w[m][j] - m as f64 * w[m - 1][j]) / gap;
            }
            w[0][j] = distance * w[0][j] / gap;
        }
        previous_product = product;
    }
    Ok(w)
}

/// The indices `(i, j)`, `i < j`, of the first pair of equal nodes, if any.
#[expect(
    clippy::float_cmp,
    reason = "exact equality is the point: only an exactly zero gap divides by zero"
)]
fn first_duplicate(nodes: &[f64]) -> Option<(usize, usize)> {
    nodes.iter().enumerate().find_map(|(first, &a)| {
        nodes[first + 1..]
            .iter()
            .position(|&b| b == a)
            .map(|offset| (first, first + 1 + offset))
    })
}

/// One finite-difference rule on consecutive integer offsets at unit step.
///
/// The offsets are `first_offset(), first_offset() + 1, …, last_offset()`,
/// one per weight. On a grid of step `h` the derivative estimate at point
/// `i` is `h^-d · Σ_j weights[j] · u[i + first_offset + j]`.
#[derive(Debug, Clone, PartialEq)]
pub struct Stencil1d {
    first_offset: i32,
    weights: Vec<f64>,
}

impl Stencil1d {
    /// Build the rule for `derivative` on the offsets
    /// `first_offset ..= last_offset`.
    fn on_offsets(
        derivative: Derivative,
        first_offset: i32,
        last_offset: i32,
    ) -> Result<Self, StencilError> {
        let nodes: Vec<f64> = (first_offset..=last_offset).map(f64::from).collect();
        let order = derivative.count();
        let mut all = fornberg_weights(0.0, &nodes, order)?;
        // Keep only the row of the requested derivative. Fornberg returned
        // rows 0..=order, so `order` is the last index and `swap_remove`
        // simply moves that row out, without copying it.
        let weights = all.swap_remove(order);
        Ok(Stencil1d {
            first_offset,
            weights,
        })
    }

    /// The offset of the first weight (the leftmost point).
    pub fn first_offset(&self) -> i32 {
        self.first_offset
    }

    /// The offset of the last weight (the rightmost point).
    pub fn last_offset(&self) -> i32 {
        // A stencil has at most 2·MAX + 1 points, far inside i32.
        self.first_offset + self.weights.len() as i32 - 1
    }

    /// The weights, from the first offset to the last.
    pub fn weights(&self) -> &[f64] {
        &self.weights
    }

    /// The pairs `(offset, weight)`, from the first offset to the last.
    pub fn iter(&self) -> impl Iterator<Item = (i32, f64)> + '_ {
        (self.first_offset..).zip(self.weights.iter().copied())
    }
}

/// Every rule needed for one derivative at one accuracy: the centred
/// interior rule and the outer closure rows, all computed once.
///
/// See the module documentation for the closure layout.
#[derive(Debug, Clone, PartialEq)]
pub struct Stencils {
    derivative: Derivative,
    interior_accuracy: Accuracy,
    closure_accuracy: Accuracy,
    interior: Stencil1d,
    /// `outer[k]` is the row `k` cells from the last grid point.
    outer: Vec<Stencil1d>,
}

impl Stencils {
    /// Build the rules for `derivative` with a centred interior of accuracy
    /// `interior` and outer closures of accuracy `closure`.
    ///
    /// The closure accuracy is usually the same as the interior one; a lower
    /// value gives shorter, better-behaved closures (the `closure_order`
    /// option of the design doc, D5).
    ///
    /// # Errors
    ///
    /// [`StencilError::ClosureTooShort`] if a closure row would have so few
    /// points that it does not contain its own grid point. This happens
    /// when the closure accuracy is far below the interior one.
    pub fn new(
        derivative: Derivative,
        interior: Accuracy,
        closure: Accuracy,
    ) -> Result<Self, StencilError> {
        let half_width = interior.half_width() as i32;
        let interior_rule = Stencil1d::on_offsets(derivative, -half_width, half_width)?;

        let points = closure.get() as usize + derivative.count();
        let outer = (0..interior.half_width())
            .map(|row| {
                if row >= points {
                    return Err(StencilError::ClosureTooShort { row, points });
                }
                let last = row as i32;
                let first = last + 1 - points as i32;
                Stencil1d::on_offsets(derivative, first, last)
            })
            .collect::<Result<Vec<_>, _>>()?;

        Ok(Stencils {
            derivative,
            interior_accuracy: interior,
            closure_accuracy: closure,
            interior: interior_rule,
            outer,
        })
    }

    /// The rules for `derivative` at a configured order, with closures of
    /// the same accuracy as the interior.
    ///
    /// # Errors
    ///
    /// None in practice: every [`Order`] gives valid closures. The `Result`
    /// is kept so this has the same signature as [`Stencils::new`].
    pub fn for_order(derivative: Derivative, order: Order) -> Result<Self, StencilError> {
        let accuracy = order.accuracy();
        Self::new(derivative, accuracy, accuracy)
    }

    /// Which derivative these rules approximate.
    pub fn derivative(&self) -> Derivative {
        self.derivative
    }

    /// The accuracy of the centred interior rule.
    pub fn interior_accuracy(&self) -> Accuracy {
        self.interior_accuracy
    }

    /// The accuracy of the outer closure rows.
    pub fn closure_accuracy(&self) -> Accuracy {
        self.closure_accuracy
    }

    /// The centred interior rule, on offsets `−p/2 ..= p/2`.
    pub fn interior(&self) -> &Stencil1d {
        &self.interior
    }

    /// The closure for the row `k` cells from the last grid point, or
    /// `None` if `k >= half_width()` (that row uses the interior rule).
    pub fn outer(&self, k: usize) -> Option<&Stencil1d> {
        self.outer.get(k)
    }

    /// The half-width `p/2` of the interior rule: also the number of outer
    /// closure rows.
    pub fn half_width(&self) -> usize {
        self.interior_accuracy.half_width()
    }

    /// The rule for cell `row` on an axis of `n_total` cells: the closure
    /// `outer(k)` for the last `half_width()` cells (`k = n_total − 1 −
    /// row`), the interior rule elsewhere. This is the rule every
    /// derivative sweep applies, so the Jacobian can reuse the same choice.
    pub fn rule_for_row(&self, row: usize, n_total: usize) -> &Stencil1d {
        self.outer(n_total - 1 - row)
            .unwrap_or_else(|| self.interior())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Assert that `actual` matches `expected` to `4·EPSILON·max|w|`.
    fn assert_weights(actual: &[f64], expected: &[f64], what: &str) {
        assert_eq!(actual.len(), expected.len(), "{what}: length");
        let scale = expected.iter().fold(0.0_f64, |acc, w| acc.max(w.abs()));
        let tolerance = 4.0 * f64::EPSILON * scale;
        for (j, (a, e)) in actual.iter().zip(expected).enumerate() {
            assert!(
                (a - e).abs() <= tolerance,
                "{what}: weight {j} is {a:e}, expected {e:e} (difference {:e}, tolerance {tolerance:e})",
                (a - e).abs()
            );
        }
    }

    /// Rationals `n/d` as f64, the way the brief writes them.
    fn rationals(pairs: &[(i32, i32)]) -> Vec<f64> {
        pairs
            .iter()
            .map(|&(n, d)| f64::from(n) / f64::from(d))
            .collect()
    }

    /// Integers over a common denominator.
    fn over(numerators: &[i32], denominator: i32) -> Vec<f64> {
        numerators
            .iter()
            .map(|&n| f64::from(n) / f64::from(denominator))
            .collect()
    }

    fn stencils(derivative: Derivative, order: u32) -> Stencils {
        let order = Order::try_from(order).unwrap();
        Stencils::for_order(derivative, order).unwrap()
    }

    #[test]
    fn interior_first_derivative_matches_exact_tables() {
        let cases: [(u32, Vec<f64>); 4] = [
            (2, rationals(&[(-1, 2), (0, 1), (1, 2)])),
            (4, rationals(&[(1, 12), (-2, 3), (0, 1), (2, 3), (-1, 12)])),
            (
                6,
                rationals(&[
                    (-1, 60),
                    (3, 20),
                    (-3, 4),
                    (0, 1),
                    (3, 4),
                    (-3, 20),
                    (1, 60),
                ]),
            ),
            (
                8,
                rationals(&[
                    (1, 280),
                    (-4, 105),
                    (1, 5),
                    (-4, 5),
                    (0, 1),
                    (4, 5),
                    (-1, 5),
                    (4, 105),
                    (-1, 280),
                ]),
            ),
        ];
        for (order, expected) in cases {
            let rule = stencils(Derivative::First, order);
            let half = order as i32 / 2;
            assert_eq!(rule.interior().first_offset(), -half);
            assert_eq!(rule.interior().last_offset(), half);
            assert_eq!(rule.half_width(), half as usize);
            assert_weights(
                rule.interior().weights(),
                &expected,
                &format!("d1 order {order}"),
            );
        }
    }

    #[test]
    fn interior_second_derivative_matches_exact_tables() {
        let cases: [(u32, Vec<f64>); 4] = [
            (2, rationals(&[(1, 1), (-2, 1), (1, 1)])),
            (4, rationals(&[(-1, 12), (4, 3), (-5, 2), (4, 3), (-1, 12)])),
            (
                6,
                rationals(&[
                    (1, 90),
                    (-3, 20),
                    (3, 2),
                    (-49, 18),
                    (3, 2),
                    (-3, 20),
                    (1, 90),
                ]),
            ),
            (
                8,
                rationals(&[
                    (-1, 560),
                    (8, 315),
                    (-1, 5),
                    (8, 5),
                    (-205, 72),
                    (8, 5),
                    (-1, 5),
                    (8, 315),
                    (-1, 560),
                ]),
            ),
        ];
        for (order, expected) in cases {
            let rule = stencils(Derivative::Second, order);
            let half = order as i32 / 2;
            assert_eq!(rule.interior().first_offset(), -half);
            assert_eq!(rule.interior().last_offset(), half);
            assert_weights(
                rule.interior().weights(),
                &expected,
                &format!("d2 order {order}"),
            );
        }
    }

    /// Check one outer row against a C closure. The C writes its weights
    /// from the boundary point inwards (offset `last` first, then down), so
    /// `expected` is in that order and is reversed here.
    fn assert_closure(
        rules: &Stencils,
        k: usize,
        first: i32,
        last: i32,
        boundary_first: &[f64],
        what: &str,
    ) {
        let row = rules.outer(k).unwrap();
        assert_eq!(row.first_offset(), first, "{what}: first offset");
        assert_eq!(row.last_offset(), last, "{what}: last offset");
        let expected: Vec<f64> = boundary_first.iter().rev().copied().collect();
        assert_weights(row.weights(), &expected, what);
    }

    #[test]
    fn outer_closures_reproduce_the_c_solver() {
        let d1_2 = stencils(Derivative::First, 2);
        assert!(d1_2.outer(1).is_none());
        assert_closure(&d1_2, 0, -2, 0, &over(&[3, -4, 1], 2), "o2 d1 k0");

        let d2_2 = stencils(Derivative::Second, 2);
        assert_closure(&d2_2, 0, -3, 0, &over(&[2, -5, 4, -1], 1), "o2 d2 k0");

        let d1_4 = stencils(Derivative::First, 4);
        assert!(d1_4.outer(2).is_none());
        assert_closure(&d1_4, 1, -3, 1, &over(&[3, 10, -18, 6, -1], 12), "o4 d1 k1");
        assert_closure(
            &d1_4,
            0,
            -4,
            0,
            &over(&[25, -48, 36, -16, 3], 12),
            "o4 d1 k0",
        );

        let d2_4 = stencils(Derivative::Second, 4);
        assert_closure(
            &d2_4,
            1,
            -4,
            1,
            &over(&[10, -15, -4, 14, -6, 1], 12),
            "o4 d2 k1",
        );
        assert_closure(
            &d2_4,
            0,
            -5,
            0,
            &over(&[45, -154, 214, -156, 61, -10], 12),
            "o4 d2 k0",
        );
    }

    #[test]
    fn order_six_closures_reproduce_the_c_solver() {
        // The C writes these from the innermost point outwards (offset
        // `first` first), so they are already in our order.
        let d1_6 = stencils(Derivative::First, 6);
        assert!(d1_6.outer(3).is_none());
        let cases: [(usize, i32, i32, [i32; 7]); 3] = [
            (2, -4, 2, [1, -8, 30, -80, 35, 24, -2]),
            (1, -5, 1, [-2, 15, -50, 100, -150, 77, 10]),
            (0, -6, 0, [10, -72, 225, -400, 450, -360, 147]),
        ];
        for (k, first, last, numerators) in cases {
            let row = d1_6.outer(k).unwrap();
            assert_eq!(row.first_offset(), first, "o6 d1 k{k}: first offset");
            assert_eq!(row.last_offset(), last, "o6 d1 k{k}: last offset");
            assert_weights(
                row.weights(),
                &over(&numerators, 60),
                &format!("o6 d1 k{k}"),
            );
        }
    }

    /// Check the moment conditions `Σ_j w_j s_j^m = d!·δ_{m,d}` for
    /// `m = 0 ..= n − 1`.
    fn assert_moments(rule: &Stencil1d, derivative: Derivative, what: &str) {
        let d = derivative.count();
        let factorial = if d == 2 { 2.0 } else { 1.0 };
        let n = rule.weights().len();
        for m in 0..n {
            let power = |s: i32| f64::from(s).powi(m as i32);
            let moment: f64 = rule.iter().map(|(s, w)| w * power(s)).sum();
            let scale: f64 = rule.iter().map(|(s, w)| w.abs() * power(s).abs()).sum();
            let tolerance = if scale == 0.0 { 1e-12 } else { 1e-12 * scale };
            let expected = if m == d { factorial } else { 0.0 };
            assert!(
                (moment - expected).abs() <= tolerance,
                "{what}: moment {m} is {moment:e}, expected {expected} (tolerance {tolerance:e})"
            );
        }
    }

    #[test]
    fn every_rule_satisfies_its_moment_conditions() {
        for p in (2..=Accuracy::MAX).step_by(2) {
            let accuracy = Accuracy::new(p).unwrap();
            for derivative in [Derivative::First, Derivative::Second] {
                let rules = Stencils::new(derivative, accuracy, accuracy).unwrap();
                assert_moments(rules.interior(), derivative, &format!("p={p} interior"));
                for k in 0..rules.half_width() {
                    let row = rules.outer(k).unwrap();
                    assert_eq!(row.last_offset(), k as i32);
                    assert_eq!(row.weights().len(), p as usize + derivative.count());
                    assert_moments(row, derivative, &format!("p={p} outer k={k}"));
                }
                assert!(rules.outer(rules.half_width()).is_none());
            }
        }
    }

    #[test]
    fn lower_closure_accuracy_gives_shorter_closures() {
        let rules = Stencils::new(
            Derivative::First,
            Accuracy::new(6).unwrap(),
            Accuracy::new(4).unwrap(),
        )
        .unwrap();
        for k in 0..3 {
            let row = rules.outer(k).unwrap();
            assert_eq!(row.weights().len(), 5);
            assert_eq!(row.last_offset(), k as i32);
            assert_moments(row, Derivative::First, &format!("p=6 q=4 k={k}"));
        }
    }

    #[test]
    fn closure_that_misses_its_own_point_is_an_error() {
        // p = 8 has 4 closure rows; q = 2 gives 3-point closures, so row 3
        // would be offsets 1..=3 and skip its own point.
        let result = Stencils::new(
            Derivative::First,
            Accuracy::new(8).unwrap(),
            Accuracy::new(2).unwrap(),
        );
        assert_eq!(
            result,
            Err(StencilError::ClosureTooShort { row: 3, points: 3 })
        );
    }

    #[test]
    fn invalid_accuracies_are_rejected() {
        for p in [0, 3, 14] {
            assert_eq!(Accuracy::new(p), Err(StencilError::InvalidAccuracy(p)));
        }
        let ten = Accuracy::new(8).unwrap().raised_by(2).unwrap();
        assert_eq!(ten.get(), 10);
        assert!(Accuracy::new(12).unwrap().raised_by(2).is_err());
        assert!(Accuracy::new(4).unwrap().raised_by(1).is_err());
        assert!(Accuracy::new(4).unwrap().raised_by(u32::MAX).is_err());
    }

    #[test]
    fn unsupported_order_is_rejected() {
        assert_eq!(Order::try_from(5), Err(StencilError::UnsupportedOrder(5)));
        assert_eq!(Order::try_from(10), Err(StencilError::UnsupportedOrder(10)));
    }

    #[test]
    fn order_round_trips_through_u32() {
        for order in [Order::Two, Order::Four, Order::Six, Order::Eight] {
            let number = u32::from(order);
            assert_eq!(Order::try_from(number), Ok(order));
            assert_eq!(order.accuracy().get(), number);
        }
        for number in [2, 4, 6, 8] {
            assert_eq!(u32::from(Order::try_from(number).unwrap()), number);
        }
    }

    #[test]
    fn fornberg_rejects_duplicate_nodes() {
        assert_eq!(
            fornberg_weights(0.0, &[-1.0, 0.0, 1.0, 0.0], 1),
            Err(StencilError::DuplicateNode {
                first: 1,
                second: 3,
                value: 0.0
            })
        );
    }

    #[test]
    fn fornberg_rejects_too_few_nodes() {
        assert_eq!(
            fornberg_weights(0.0, &[0.0, 1.0], 2),
            Err(StencilError::TooFewNodes {
                nodes: 2,
                max_derivative: 2
            })
        );
        assert_eq!(
            fornberg_weights(0.0, &[], 0),
            Err(StencilError::TooFewNodes {
                nodes: 0,
                max_derivative: 0
            })
        );
    }

    #[test]
    fn fornberg_rejects_non_finite_input() {
        assert_eq!(
            fornberg_weights(0.0, &[0.0, f64::NAN, 1.0], 1),
            Err(StencilError::NonFinite)
        );
        assert_eq!(
            fornberg_weights(f64::INFINITY, &[0.0, 1.0], 1),
            Err(StencilError::NonFinite)
        );
    }

    #[test]
    fn fornberg_handles_unequal_spacing_and_off_node_points() {
        // Quadratic interpolation and derivatives at x = 0.5 on 0, 1, 3:
        // exact for u = x², so u = 0.25, u' = 1, u'' = 2.
        let nodes = [0.0, 1.0, 3.0];
        let w = fornberg_weights(0.5, &nodes, 2).unwrap();
        let u: Vec<f64> = nodes.iter().map(|x| x * x).collect();
        let apply = |row: &[f64]| row.iter().zip(&u).map(|(w, u)| w * u).sum::<f64>();
        assert!((apply(&w[0]) - 0.25).abs() < 1e-14);
        assert!((apply(&w[1]) - 1.0).abs() < 1e-14);
        assert!((apply(&w[2]) - 2.0).abs() < 1e-14);
    }

    #[test]
    fn errors_have_readable_messages() {
        assert_eq!(
            StencilError::InvalidAccuracy(3).to_string(),
            "accuracy 3 is not an even number from 2 to 12"
        );
        assert_eq!(
            StencilError::TooFewNodes {
                nodes: 2,
                max_derivative: 2
            }
            .to_string(),
            "2 nodes cannot give a derivative of order 2: need at least 3"
        );
    }
}
