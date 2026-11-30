//! The six unknown fields, their parities, and their storage.
//!
//! # Named fields instead of numbers
//!
//! The solver has six unknowns, `u1 … u6 = log α, β, log h, log a, ψ, λ`.
//! v1 indexes them by a bare `usize`, so `fields.field(2)` means `log h`
//! only by convention. Here they are a [`Field`] enum, and a [`FieldSet`]
//! is indexed by it: `fields[Field::LogH]`.
//!
//! # One flat buffer
//!
//! The storage is still one contiguous `Vec<f64>`, field-major: field `k`
//! occupies `[k·dim, (k+1)·dim)`, byte for byte the v1 and C layout. Newton
//! and the linear algebra need the unknowns as one flat vector, so
//! [`FieldSet::as_slice`] hands it out without copying.
//!
//! # Parity
//!
//! Each field is even or odd under the reflections `ρ → −ρ` and `z → −z`.
//! That decides how its ghost cells are filled (see [`crate::mesh`]). The
//! parity is a property of the field, so it lives here, next to the enum
//! ([`Field::parities`]), and not as an argument at every call site.

use std::fmt;
use std::ops::{Index, IndexMut};

use crate::mesh::{Grid2d, GridError};

/// Everything that can go wrong with a field set.
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
pub enum FieldError {
    /// A flat vector does not have `Field::COUNT · dim` values.
    #[error("a field set on this grid needs {expected} values, got {actual}")]
    WrongLength {
        /// `Field::COUNT · dim`.
        expected: usize,
        /// The length that was passed.
        actual: usize,
    },
    /// A grid operation failed, for example because the field set was built
    /// for a grid of a different size.
    #[error(transparent)]
    Grid(#[from] GridError),
}

/// One of the six unknown fields, in the v1 and C order `u1 … u6`.
///
/// # Parities
///
/// | field | `ρ → −ρ` | `z → −z` |
/// |---|---|---|
/// | `LogAlpha` | even | even |
/// | `Beta` | even | even |
/// | `LogH` | even | even |
/// | `LogA` | even | even |
/// | `Psi` | even | even |
/// | `Lambda` | even | even |
///
/// Every field is even on both axes. That is what the solver uses today:
/// every derivative call in `ng/rbs-elliptic/src/assembly.rs:150–220`
/// passes `Parity::Even`, as the C does. ψ is even because the scalar field
/// is factored as `φ = ρˡ ψ`: the odd (for odd `l`) factor `ρˡ` is pulled
/// out analytically.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Field {
    /// `u1 = log α`, the log of the lapse.
    LogAlpha = 0,
    /// `u2 = β`, the shift.
    Beta = 1,
    /// `u3 = log h`.
    LogH = 2,
    /// `u4 = log a`.
    LogA = 3,
    /// `u5 = ψ`, the scalar field amplitude without its `ρˡ` factor.
    Psi = 4,
    /// `u6 = λ`.
    Lambda = 5,
}

impl Field {
    /// The number of fields.
    pub const COUNT: usize = 6;

    /// Every field, in storage order: `Field::ALL[k].index() == k`.
    pub const ALL: [Field; Field::COUNT] = [
        Field::LogAlpha,
        Field::Beta,
        Field::LogH,
        Field::LogA,
        Field::Psi,
        Field::Lambda,
    ];

    /// The field's position in storage order, `0 .. Field::COUNT`.
    pub fn index(self) -> usize {
        // The discriminants are set explicitly above, 0 to 5.
        self as usize
    }

    /// The field's parity on each axis. See the table on [`Field`].
    pub fn parities(self) -> Parities {
        match self {
            Field::LogAlpha
            | Field::Beta
            | Field::LogH
            | Field::LogA
            | Field::Psi
            | Field::Lambda => Parities {
                rho: Parity::Even,
                z: Parity::Even,
            },
        }
    }
}

impl fmt::Display for Field {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let name = match self {
            Field::LogAlpha => "log(alpha)",
            Field::Beta => "beta",
            Field::LogH => "log(h)",
            Field::LogA => "log(a)",
            Field::Psi => "psi",
            Field::Lambda => "lambda",
        };
        f.write_str(name)
    }
}

/// Whether a function keeps or flips its sign under a reflection.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Parity {
    /// `u(−x) = u(x)`.
    Even,
    /// `u(−x) = −u(x)`.
    Odd,
}

impl Parity {
    /// The sign that relates a ghost value to its mirror: `+1` or `−1`.
    pub fn sign(self) -> f64 {
        match self {
            Parity::Even => 1.0,
            Parity::Odd => -1.0,
        }
    }
}

/// A function's parity under `ρ → −ρ` and under `z → −z`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Parities {
    /// Parity under `ρ → −ρ` (across the axis).
    pub rho: Parity,
    /// Parity under `z → −z` (across the equator).
    pub z: Parity,
}

/// The six fields on one grid, in one flat field-major buffer.
///
/// Index it by [`Field`]: `fields[Field::Psi]` is the ψ grid function, a
/// slice of `dim` values in the grid's `idx(i, j)` order.
#[derive(Debug, Clone, PartialEq)]
pub struct FieldSet {
    dim: usize,
    values: Vec<f64>,
}

impl FieldSet {
    /// Every field zero on `grid`.
    pub fn zeros(grid: &Grid2d) -> Self {
        FieldSet {
            dim: grid.dim(),
            values: vec![0.0; Field::COUNT * grid.dim()],
        }
    }

    /// Wrap a flat field-major vector, for example a Newton iterate.
    ///
    /// # Errors
    ///
    /// [`FieldError::WrongLength`] unless `values.len()` is
    /// `Field::COUNT · grid.dim()`.
    pub fn from_vec(grid: &Grid2d, values: Vec<f64>) -> Result<Self, FieldError> {
        let expected = Field::COUNT * grid.dim();
        if values.len() != expected {
            return Err(FieldError::WrongLength {
                expected,
                actual: values.len(),
            });
        }
        Ok(FieldSet {
            dim: grid.dim(),
            values,
        })
    }

    /// The number of points in one field (the grid's `dim`).
    pub fn dim(&self) -> usize {
        self.dim
    }

    /// All values, flat and field-major (the C `u` vector).
    pub fn as_slice(&self) -> &[f64] {
        &self.values
    }

    /// All values, flat and field-major, mutable.
    pub fn as_mut_slice(&mut self) -> &mut [f64] {
        &mut self.values
    }

    /// All six fields as separate mutable slices, in storage order.
    ///
    /// `fields[Field::Beta]` borrows the whole set, so two fields cannot be
    /// borrowed through it at once if one of them is mutable. This splits
    /// the buffer into six slices that do not overlap, which the borrow
    /// checker can see. Destructure the array to read some fields while
    /// writing others:
    ///
    /// ```
    /// # use rbs_core::field::{Field, FieldSet};
    /// # use rbs_core::mesh::{Axis, Edge, Grid2d, Map};
    /// # use rbs_core::stencil::Order;
    /// # let axis = Axis::new(8, Map::Uniform { step: 0.1 }, Edge::Symmetry, Edge::Outer, Order::Four)?;
    /// # let grid = Grid2d::new(axis.clone(), axis, Order::Four)?;
    /// let mut fields = FieldSet::zeros(&grid);
    /// fields[Field::LogAlpha].fill(0.5);
    /// let [log_alpha, beta, ..] = fields.fields_mut();
    /// for (b, a) in beta.iter_mut().zip(log_alpha.iter()) {
    ///     *b = 2.0 * a;
    /// }
    /// assert!(fields[Field::Beta].iter().all(|&b| b == 1.0));
    /// # Ok::<(), rbs_core::mesh::GridError>(())
    /// ```
    pub fn fields_mut(&mut self) -> [&mut [f64]; Field::COUNT] {
        // The buffer holds exactly `Field::COUNT` chunks of `dim` values,
        // and `dim > 0` on every valid grid, so `next()` always returns a
        // chunk. `unwrap_or_default` (an empty slice) is never taken; it
        // only avoids an `unwrap` in library code. The debug assertions
        // state that invariant, so a broken one fails loudly in tests and
        // parity runs (release keeps debug assertions on) instead of
        // handing out an empty slice.
        debug_assert!(self.dim > 0, "a FieldSet always has dim > 0");
        debug_assert_eq!(
            self.values.len(),
            Field::COUNT * self.dim,
            "a FieldSet holds Field::COUNT fields of dim values"
        );
        let mut chunks = self.values.chunks_exact_mut(self.dim);
        std::array::from_fn(|_| {
            let chunk = chunks.next();
            debug_assert!(chunk.is_some(), "one chunk per field");
            chunk.unwrap_or_default()
        })
    }

    /// Fill the ghost cells of every field by its parity
    /// ([`Field::parities`]).
    ///
    /// # Errors
    ///
    /// [`FieldError::Grid`] (wrapping [`GridError::WrongLength`]) if the set
    /// was built for a grid of a different size.
    pub fn fill_ghosts(&mut self, grid: &Grid2d) -> Result<(), FieldError> {
        for (field, values) in Field::ALL.into_iter().zip(self.fields_mut()) {
            grid.fill_ghosts(values, field.parities())?;
        }
        Ok(())
    }
}

impl Index<Field> for FieldSet {
    type Output = [f64];

    /// The grid function of one field.
    fn index(&self, field: Field) -> &[f64] {
        let start = field.index() * self.dim;
        &self.values[start..start + self.dim]
    }
}

impl IndexMut<Field> for FieldSet {
    /// The grid function of one field, mutable.
    fn index_mut(&mut self, field: Field) -> &mut [f64] {
        let start = field.index() * self.dim;
        &mut self.values[start..start + self.dim]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fields;
    use crate::grid;
    use crate::mesh::{Axis, Edge, Map};
    use crate::stencil::Order;

    fn grid(n_rho: usize, n_z: usize) -> Grid2d {
        let axis = |n| {
            Axis::new(
                n,
                Map::Uniform { step: 0.1 },
                Edge::Symmetry,
                Edge::Outer,
                Order::Four,
            )
            .unwrap()
        };
        Grid2d::new(axis(n_rho), axis(n_z), Order::Four).unwrap()
    }

    #[test]
    fn all_is_in_index_order() {
        assert_eq!(Field::ALL.len(), Field::COUNT);
        for (k, field) in Field::ALL.into_iter().enumerate() {
            assert_eq!(field.index(), k);
        }
        assert_eq!(Field::LogAlpha.to_string(), "log(alpha)");
        assert_eq!(Field::Lambda.to_string(), "lambda");
    }

    #[test]
    fn every_field_is_even() {
        for field in Field::ALL {
            let parities = field.parities();
            assert_eq!(parities.rho, Parity::Even, "{field}");
            assert_eq!(parities.z, Parity::Even, "{field}");
        }
        assert!((Parity::Even.sign() - 1.0).abs() < f64::EPSILON);
        assert!((Parity::Odd.sign() + 1.0).abs() < f64::EPSILON);
    }

    /// The bit patterns of a slice, so `assert_eq!` compares byte for byte.
    fn bits(values: &[f64]) -> Vec<u64> {
        values.iter().map(|v| v.to_bits()).collect()
    }

    #[test]
    fn layout_matches_v1() {
        let v2_grid = grid(10, 8);
        let v1_grid = grid::Grid2d::new(12, 10, 2, 0.1, 0.1);
        assert_eq!(v2_grid.dim(), v1_grid.dim());
        let mut v2 = FieldSet::zeros(&v2_grid);
        let mut v1 = fields::FieldSet::zeros(&v1_grid);
        let value = |k: usize, p: usize| (100 * k + p) as f64 + 0.25;
        for field in Field::ALL {
            let k = field.index();
            for (p, v) in v2[field].iter_mut().enumerate() {
                *v = value(k, p);
            }
            for (p, v) in v1.field_mut(k).iter_mut().enumerate() {
                *v = value(k, p);
            }
        }
        assert_eq!(bits(v2.as_slice()), bits(v1.as_slice()));
        assert_eq!(v2.dim(), v1.dim());
        assert_eq!(bits(&v2[Field::Psi]), bits(v1.field(4)));
    }

    #[test]
    fn fields_mut_gives_disjoint_slices() {
        let g = grid(10, 8);
        let mut set = FieldSet::zeros(&g);
        let dim = set.dim();
        let slices = set.fields_mut();
        for (k, slice) in slices.into_iter().enumerate() {
            assert_eq!(slice.len(), dim);
            slice.fill(k as f64);
        }
        // Each slice wrote its own block, and every block was written once.
        for field in Field::ALL {
            let level = field.index() as f64;
            assert!(set[field].iter().all(|&v| (v - level).abs() < f64::EPSILON));
        }
        assert_eq!(set.as_slice().len(), Field::COUNT * dim);
    }

    #[test]
    fn from_vec_round_trips_and_checks_length() {
        let g = grid(10, 8);
        let n = Field::COUNT * g.dim();
        let values: Vec<f64> = (0..n).map(|p| p as f64).collect();
        let set = FieldSet::from_vec(&g, values.clone()).unwrap();
        assert_eq!(set.as_slice(), values.as_slice());

        let error = FieldSet::from_vec(&g, vec![0.0; n + 1]).unwrap_err();
        assert_eq!(
            error,
            FieldError::WrongLength {
                expected: n,
                actual: n + 1
            }
        );
        assert_eq!(
            error.to_string(),
            "a field set on this grid needs 720 values, got 721"
        );
    }

    #[test]
    fn fill_ghosts_fills_every_field() {
        let g = grid(10, 8);
        let ghost = g.ghost();
        let mut set = FieldSet::zeros(&g);
        for field in Field::ALL {
            for i in 0..g.nr_total() {
                for j in 0..g.nz_total() {
                    let rho = g.rho().coordinate()[i];
                    let z = g.z().coordinate()[j];
                    set[field][g.idx(i, j)] = if i < ghost || j < ghost {
                        f64::NAN
                    } else {
                        field.index() as f64 + rho * rho + z * z
                    };
                }
            }
        }
        set.fill_ghosts(&g).unwrap();
        for field in Field::ALL {
            for i in 0..g.nr_total() {
                for j in 0..g.nz_total() {
                    let rho = g.rho().coordinate()[i];
                    let z = g.z().coordinate()[j];
                    let expected = field.index() as f64 + rho * rho + z * z;
                    let actual = set[field][g.idx(i, j)];
                    assert!(
                        (actual - expected).abs() <= 1e-14 * expected.abs().max(1.0),
                        "{field} at ({i}, {j}): {actual} vs {expected}"
                    );
                }
            }
        }
    }

    #[test]
    fn fill_ghosts_on_the_wrong_grid_is_an_error() {
        let mut set = FieldSet::zeros(&grid(10, 8));
        let other = grid(10, 9);
        let error = set.fill_ghosts(&other).unwrap_err();
        assert_eq!(
            error,
            FieldError::Grid(GridError::WrongLength {
                expected: other.dim(),
                actual: set.dim()
            })
        );
        assert_eq!(
            error.to_string(),
            "a grid function needs 132 values, got 120"
        );
    }
}
