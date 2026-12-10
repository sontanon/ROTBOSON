//! The grid: two mapped axes, their metric factors, and ghost
//! filling by parity.
//!
//! # A cell-centred axis
//!
//! Each axis carries a *computational* coordinate `x` that is uniform, with
//! step `h`. The points sit at cell centres,
//!
//! ```text
//! x_i = h · (i + 0.5 − g),        i = 0, 1, …, n_total − 1,
//! ```
//!
//! so the first real point (`i = g`) is at `x = h/2`, half a step from the
//! symmetry edge, and never on it. The points `i < g` are *ghost* cells:
//! they have `x < 0` and hold mirror copies of the real values (see below).
//!
//! The *physical* coordinate is `R(x)`, given by a [`Map`]. With the
//! uniform map `R(x) = x` and nothing changes. With a stretched map the
//! stencils still act on the uniform `x` grid, where their weights are
//! exact, and the chain rule turns `x`-derivatives into physical ones:
//!
//! ```text
//! u_R  = u_x / R′
//! u_RR = u_xx / R′² − (R″ / R′³) · u_x
//! ```
//!
//! The factors `R`, `1/R′`, `1/R′²` and `R″/R′³` are computed once per cell
//! when the axis is built (see [`Axis`]).
//!
//! # The C sizing quirk
//!
//! The C solver allocates `NrTotal = NrInterior + 2·ghost` points per axis
//! (`src/parser.c:240`), but only the low end has ghosts. The last `ghost`
//! points are real points, and the outer boundary is the very last one,
//! `NrTotal − 1`. So an [`Axis`] here has `n_cells` real cells and `g`
//! ghost cells below them, `n_total = n_cells + g`, and C parity means
//! `n_cells = NrInterior + g`.
//!
//! # The odd extension of the map
//!
//! A ghost cell is the mirror image of a real cell: ghost `g − 1 − k` sits
//! at `x = −x_{g+k}`. For its physical coordinate to be the mirror image as
//! well, the map must be odd, `R(−x) = −R(x)`. The uniform and sinh maps
//! are odd already, and so is the compactified map `L x / (1 − x²)`. Then
//! `R′` is even and `R″` is odd, as for any odd function.
//!
//! Odd is not enough: the map must also be *smooth* across `x = 0`. An even
//! field is then a smooth even function of `x`, and the centred stencil
//! through the ghost cells keeps its full order. The first compactified map
//! tried, `L x / (1 − x)` mirrored by `|x|`, is odd but has a jump in `R″`
//! at `x = 0` (from `−2L` to `+2L`). Even fields then pick up an `|x|³`
//! term, and every order drops to 2 for `u_ρ` and 1 for `u_ρρ` near the axis
//! (measured in NR-20 PR 3).
//!
//! # Ghost filling replaces folded rows
//!
//! Every field has a parity under `ρ → −ρ` and `z → −z` (see
//! [`crate::field::Parity`]). Because the mirror of every real point is a
//! ghost point, the ghost values are known exactly:
//!
//! ```text
//! u[g − 1 − k] = s · u[g + k],      s = ±1,  k = 0 … g − 1.
//! ```
//!
//! Fill them ([`Grid2d::fill_ghosts`]) and the ordinary centred stencil
//! works right up to the symmetry edge. The C instead substitutes
//! the mirror values into the weights by hand, which takes one hand-written
//! row per order, derivative, parity and axis. Filling takes one loop, for
//! every order.

use crate::field::Parities;
use crate::stencil::Order;

/// Everything that can go wrong while building a grid or filling ghosts.
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
pub enum GridError {
    /// The axis is too short for the widest stencil the solver uses.
    #[error(
        "an axis at order {order} needs at least {minimum} cells, got {n_cells} \
         (the order + 2 second-derivative closure must fit)"
    )]
    TooFewCells {
        /// The number of real cells that was asked for.
        n_cells: usize,
        /// The smallest allowed number, `order + 4`.
        minimum: usize,
        /// The order the axis was built for.
        order: Order,
    },
    /// A uniform map's step is zero, negative, infinite or NaN.
    #[error("the uniform step must be a finite number above zero, got {0}")]
    InvalidStep(f64),
    /// A compactified or sinh map's scale is zero, negative, infinite or NaN.
    #[error("the map scale must be a finite number above zero, got {0}")]
    InvalidScale(f64),
    /// A sinh map's width is zero, negative, infinite or NaN.
    #[error("the sinh map width must be a finite number above zero, got {0}")]
    InvalidWidth(f64),
    /// A metric factor came out infinite or NaN, for extreme map parameters.
    #[error("the metric factor {factor} is not finite at cell {cell} (value {value})")]
    NonFiniteMetric {
        /// Which factor, for example `"coordinate"` or `"curvature"`.
        factor: &'static str,
        /// The cell index, ghosts included.
        cell: usize,
        /// The bad value.
        value: f64,
    },
    /// This pair of edges is not supported yet.
    #[error(
        "unsupported edges (inner {inner:?}, outer {outer:?}): \
         only inner Symmetry with outer Outer is supported"
    )]
    UnsupportedEdges {
        /// The edge at low indices.
        inner: Edge,
        /// The edge at high indices.
        outer: Edge,
    },
    /// An axis was built for a different order than the grid.
    #[error(
        "the {axis} axis was built for order {axis_order}, but the grid is order {grid_order}"
    )]
    OrderMismatch {
        /// Which axis: `"rho"` or `"z"`.
        axis: &'static str,
        /// The order the axis was built for.
        axis_order: Order,
        /// The order passed to [`Grid2d::new`].
        grid_order: Order,
    },
    /// A grid function does not have one value per grid point.
    #[error("a grid function needs {expected} values, got {actual}")]
    WrongLength {
        /// The grid's `dim()`.
        expected: usize,
        /// The length that was passed.
        actual: usize,
    },
}

/// What kind of edge an axis has at one of its two ends.
///
/// Only `inner = Symmetry, outer = Outer` is supported today: ρ ∈ [0, ∞)
/// and z ∈ [0, ∞), with reflection symmetry at ρ = 0 and z = 0. The enum
/// exists because a full z ∈ [−L, L] axis, with `Outer` at both ends, is a
/// plausible option for the A5 experiments.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Edge {
    /// A reflection symmetry (the axis ρ = 0 or the equator z = 0). The
    /// ghost cells beyond it are filled by parity.
    Symmetry,
    /// The outer boundary of the domain. There are no ghosts: the last rows
    /// use one-sided closure stencils.
    Outer,
}

/// The map `R(x)` from the uniform computational coordinate `x` to the
/// physical coordinate.
///
/// | variant | step `h` | `R(x)` | `R′(x)` | `R″(x)` |
/// |---|---|---|---|---|
/// | `Uniform { step }` | `step` | `x` | 1 | 0 |
/// | `Compactified { scale: L }` | `1 / n_cells` | `L x / (1 − x²)` | `L (1 + x²) / (1 − x²)²` | `2L x (3 + x²) / (1 − x²)³` |
/// | `Sinh { scale: A, width: σ }` | `1 / n_cells` | `A sinh(x/σ)` | `(A/σ) cosh(x/σ)` | `(A/σ²) sinh(x/σ)` |
///
/// For the compactified and sinh maps `x` runs over `(0, 1)`. The
/// compactified map sends `x = 1` to infinity, but that point is never a
/// cell centre: the last one is `x = 1 − h/2`, at
/// `R = L · 2N(2N − 1) / (4N − 1) ≈ L N` with `N = n_cells`.
/// Ghost cells use the odd extension `R(−x) = −R(x)` (see the module
/// documentation).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Map {
    /// No stretching: the physical coordinate is the computational one,
    /// with step `step`. This is the C solver's grid.
    Uniform {
        /// The grid step, `dr` or `dz` in the C.
        step: f64,
    },
    /// `R = L x / (1 − x²)`: the whole half-line on `x ∈ [0, 1)`, with
    /// spatial infinity at `x = 1`. It is odd and analytic on `(−1, 1)`, so
    /// it is smooth across the symmetry edge, and `R ≈ L x` near the axis.
    /// `1/R = (1 − x²)/(L x)` is smooth at infinity, so power-law fall-off
    /// is resolved there.
    Compactified {
        /// `L`: the map's slope at the axis, `R′(0) = L`.
        scale: f64,
    },
    /// `R = A sinh(x/σ)`: nearly uniform with spacing `A h / σ` near the
    /// origin, then growing geometrically. A finite domain.
    Sinh {
        /// `A`, the overall size.
        scale: f64,
        /// `σ`, the computational width of the nearly uniform core.
        width: f64,
    },
}

/// `R`, `R′` and `R″` at one point.
#[derive(Debug, Clone, Copy, PartialEq)]
struct MapValues {
    value: f64,
    first: f64,
    second: f64,
}

impl Map {
    /// The computational step `h` on an axis of `n_cells` real cells.
    fn step(self, n_cells: usize) -> f64 {
        match self {
            Map::Uniform { step } => step,
            Map::Compactified { .. } | Map::Sinh { .. } => 1.0 / n_cells as f64,
        }
    }

    /// Check that the map's parameters are finite and above zero.
    fn validate(self) -> Result<(), GridError> {
        let positive = |value: f64| value.is_finite() && value > 0.0;
        match self {
            Map::Uniform { step } if !positive(step) => Err(GridError::InvalidStep(step)),
            Map::Compactified { scale } | Map::Sinh { scale, .. } if !positive(scale) => {
                Err(GridError::InvalidScale(scale))
            }
            Map::Sinh { width, .. } if !positive(width) => Err(GridError::InvalidWidth(width)),
            _ => Ok(()),
        }
    }

    /// `R(x)`, `R′(x)` and `R″(x)`, with the odd extension for `x < 0`.
    fn evaluate(self, x: f64) -> MapValues {
        match self {
            Map::Uniform { .. } => MapValues {
                value: x,
                first: 1.0,
                second: 0.0,
            },
            Map::Compactified { scale } => {
                // Odd and analytic on (−1, 1): no sign handling needed.
                let x2 = x * x;
                let gap = 1.0 - x2;
                MapValues {
                    value: scale * x / gap,
                    first: scale * (1.0 + x2) / (gap * gap),
                    second: 2.0 * scale * x * (3.0 + x2) / (gap * gap * gap),
                }
            }
            Map::Sinh { scale, width } => {
                let s = x / width;
                MapValues {
                    value: scale * s.sinh(),
                    first: scale / width * s.cosh(),
                    second: scale / (width * width) * s.sinh(),
                }
            }
        }
    }
}

/// One axis of the grid: its cells, its map, its edges, and the metric
/// factors at every cell.
///
/// # Layout
///
/// An axis has `n_cells` real cells and `g` ghost cells below them, so
/// `n_total = n_cells + g`. Index `0 .. g` are ghosts (mirror images
/// across the symmetry edge), `g .. n_total` are real, and `n_total − 1`
/// is the outer boundary cell. There are no ghosts past the outer edge.
///
/// To reproduce a C run with `NrInterior` interior points, use
/// `n_cells = NrInterior + g`. For example the A0 run (`NrInterior = 64`,
/// `NrTotal = 68` in the C) is `n_cells = 66` with `g = 2` on each axis.
///
/// # Ghost width
///
/// `g` is the half-width of the centred stencil at the grid's order,
/// `order.accuracy().half_width()`: 2 at order 4, as in the C. Some stencils
/// are wider, such as the `order + 2` regularization terms. They are not a
/// reason to add ghosts: the derivative code reads the mirror values it
/// needs by parity instead.
///
/// # Metric factors
///
/// Stored as a structure of arrays, one `Vec<f64>` per factor over
/// `0 .. n_total` (ghosts included), so that a sweep over the axis reads
/// each factor contiguously:
///
/// - [`coordinate`](Axis::coordinate): `R`;
/// - [`inv_jacobian`](Axis::inv_jacobian): `1/R′`;
/// - [`inv_jacobian_sq`](Axis::inv_jacobian_sq): `1/R′²`;
/// - [`curvature`](Axis::curvature): `R″/R′³`;
/// - [`cell_width`](Axis::cell_width): `R′·h`, the local physical spacing.
///
/// `R′` itself is never stored. At the outer edge of a compactified axis
/// it is about `2 L n_cells²`, and the chain rule only ever divides by it.
#[derive(Debug, Clone, PartialEq)]
pub struct Axis {
    n_cells: usize,
    ghost: usize,
    step: f64,
    map: Map,
    inner: Edge,
    outer: Edge,
    order: Order,
    coordinate: Vec<f64>,
    inv_jacobian: Vec<f64>,
    inv_jacobian_sq: Vec<f64>,
    curvature: Vec<f64>,
    cell_width: Vec<f64>,
}

impl Axis {
    /// Build an axis of `n_cells` real cells with the given map and edges,
    /// for stencils of the given order.
    ///
    /// # Errors
    ///
    /// - [`GridError::UnsupportedEdges`] unless `inner` is
    ///   [`Edge::Symmetry`] and `outer` is [`Edge::Outer`];
    /// - [`GridError::InvalidStep`], [`GridError::InvalidScale`] or
    ///   [`GridError::InvalidWidth`] if a map parameter is not a finite
    ///   number above zero;
    /// - [`GridError::TooFewCells`] if `n_cells < order + 4`. The widest
    ///   stencil, the `order + 2` second-derivative closure, has
    ///   `order + 4` points and must fit on the axis;
    /// - [`GridError::NonFiniteMetric`] if a metric factor overflows, for
    ///   extreme map parameters.
    pub fn new(
        n_cells: usize,
        map: Map,
        inner: Edge,
        outer: Edge,
        order: Order,
    ) -> Result<Self, GridError> {
        if !matches!((inner, outer), (Edge::Symmetry, Edge::Outer)) {
            return Err(GridError::UnsupportedEdges { inner, outer });
        }
        map.validate()?;
        let minimum = order.get() as usize + 4;
        if n_cells < minimum {
            return Err(GridError::TooFewCells {
                n_cells,
                minimum,
                order,
            });
        }

        let ghost = order.accuracy().half_width();
        let n_total = n_cells + ghost;
        let step = map.step(n_cells);

        let mut coordinate = Vec::with_capacity(n_total);
        let mut inv_jacobian = Vec::with_capacity(n_total);
        let mut inv_jacobian_sq = Vec::with_capacity(n_total);
        let mut curvature = Vec::with_capacity(n_total);
        let mut cell_width = Vec::with_capacity(n_total);
        for i in 0..n_total {
            // Exactly the C's `dr * (i + 0.5 - ghost)`, so a uniform axis
            // reproduces the C coordinates bit for bit.
            let x = step * (i as f64 + 0.5 - ghost as f64);
            let MapValues {
                value,
                first,
                second,
            } = map.evaluate(x);
            let inverse = 1.0 / first;
            coordinate.push(value);
            inv_jacobian.push(inverse);
            inv_jacobian_sq.push(inverse * inverse);
            curvature.push(second * inverse * inverse * inverse);
            cell_width.push(first * step);
        }

        let axis = Axis {
            n_cells,
            ghost,
            step,
            map,
            inner,
            outer,
            order,
            coordinate,
            inv_jacobian,
            inv_jacobian_sq,
            curvature,
            cell_width,
        };
        axis.check_finite()?;
        Ok(axis)
    }

    /// A safety net: every metric factor must be finite.
    fn check_finite(&self) -> Result<(), GridError> {
        let factors: [(&'static str, &[f64]); 5] = [
            ("coordinate", &self.coordinate),
            ("inv_jacobian", &self.inv_jacobian),
            ("inv_jacobian_sq", &self.inv_jacobian_sq),
            ("curvature", &self.curvature),
            ("cell_width", &self.cell_width),
        ];
        for (factor, values) in factors {
            if let Some((cell, &value)) = values.iter().enumerate().find(|(_, v)| !v.is_finite()) {
                return Err(GridError::NonFiniteMetric {
                    factor,
                    cell,
                    value,
                });
            }
        }
        Ok(())
    }

    /// The number of real cells (ghosts excluded).
    pub fn n_cells(&self) -> usize {
        self.n_cells
    }

    /// The number of ghost cells below the symmetry edge.
    pub fn ghost(&self) -> usize {
        self.ghost
    }

    /// The number of cells, ghosts included: `n_cells + ghost`.
    pub fn n_total(&self) -> usize {
        self.n_cells + self.ghost
    }

    /// The computational step `h`. On a uniform axis it is the physical
    /// step; on a mapped axis it is `1 / n_cells`.
    pub fn step(&self) -> f64 {
        self.step
    }

    /// The map from computational to physical coordinate.
    pub fn map(&self) -> Map {
        self.map
    }

    /// The edge at low indices (the symmetry edge).
    pub fn inner(&self) -> Edge {
        self.inner
    }

    /// The edge at high indices (the outer boundary).
    pub fn outer(&self) -> Edge {
        self.outer
    }

    /// The stencil order the axis was built for.
    pub fn order(&self) -> Order {
        self.order
    }

    /// The physical coordinate `R` of every cell, ghosts included.
    pub fn coordinate(&self) -> &[f64] {
        &self.coordinate
    }

    /// `1/R′` at every cell, ghosts included.
    pub fn inv_jacobian(&self) -> &[f64] {
        &self.inv_jacobian
    }

    /// `1/R′²` at every cell, ghosts included.
    pub fn inv_jacobian_sq(&self) -> &[f64] {
        &self.inv_jacobian_sq
    }

    /// `R″/R′³` at every cell, ghosts included: the coefficient of `u_x`
    /// in the chain rule for `u_RR`.
    pub fn curvature(&self) -> &[f64] {
        &self.curvature
    }

    /// `R′·h` at every cell, ghosts included: the local physical spacing.
    /// On a uniform axis it equals the step exactly.
    pub fn cell_width(&self) -> &[f64] {
        &self.cell_width
    }
}

/// The 2D grid in (ρ, z): a product of two axes with a common order.
///
/// Every value is valid once built, and the fields are private, so code
/// that receives a `Grid2d` never has to check it again.
///
/// Grid functions are stored flat, ρ-major with z contiguous:
/// `idx(i, j) = i · nz_total + j`, exactly the C `IDX` macro.
/// One z-row (fixed `i`) is one contiguous slice.
#[derive(Debug, Clone, PartialEq)]
pub struct Grid2d {
    rho: Axis,
    z: Axis,
    order: Order,
}

impl Grid2d {
    /// Combine a ρ axis and a z axis into a grid of the given order.
    ///
    /// # Errors
    ///
    /// [`GridError::OrderMismatch`] if either axis was built for a
    /// different order.
    pub fn new(rho: Axis, z: Axis, order: Order) -> Result<Self, GridError> {
        for (name, axis) in [("rho", &rho), ("z", &z)] {
            if axis.order() != order {
                return Err(GridError::OrderMismatch {
                    axis: name,
                    axis_order: axis.order(),
                    grid_order: order,
                });
            }
        }
        Ok(Grid2d { rho, z, order })
    }

    /// A uniform grid with the C solver's edges: symmetry at low indices
    /// and the outer boundary at high indices on both axes, steps
    /// `step_rho` and `step_z`.
    ///
    /// `n_cells_rho` and `n_cells_z` count real cells, ghosts excluded. To
    /// reproduce a C run with `NrInterior` interior points, pass
    /// `NrInterior + g` (see [`Axis`]): the A0 run, `NrInterior = 64` at
    /// order 4, is `Grid2d::uniform(66, 66, 0.25, 0.25, Order::Four)`.
    ///
    /// # Errors
    ///
    /// The errors of [`Axis::new`]: [`GridError::TooFewCells`] if either
    /// count is below `order + 4`, and [`GridError::InvalidStep`] if a
    /// step is not a finite number above zero.
    pub fn uniform(
        n_cells_rho: usize,
        n_cells_z: usize,
        step_rho: f64,
        step_z: f64,
        order: Order,
    ) -> Result<Self, GridError> {
        let axis = |n_cells: usize, step: f64| {
            Axis::new(
                n_cells,
                Map::Uniform { step },
                Edge::Symmetry,
                Edge::Outer,
                order,
            )
        };
        Grid2d::new(
            axis(n_cells_rho, step_rho)?,
            axis(n_cells_z, step_z)?,
            order,
        )
    }

    /// The ρ axis (first index `i`).
    pub fn rho(&self) -> &Axis {
        &self.rho
    }

    /// The z axis (second index `j`).
    pub fn z(&self) -> &Axis {
        &self.z
    }

    /// The stencil order.
    pub fn order(&self) -> Order {
        self.order
    }

    /// The ghost width, the same on both axes.
    pub fn ghost(&self) -> usize {
        self.rho.ghost()
    }

    /// The number of ρ cells, ghosts included (`NrTotal` in the C).
    pub fn nr_total(&self) -> usize {
        self.rho.n_total()
    }

    /// The number of z cells, ghosts included (`NzTotal` in the C).
    pub fn nz_total(&self) -> usize {
        self.z.n_total()
    }

    /// The number of points in one grid function: `nr_total · nz_total`.
    pub fn dim(&self) -> usize {
        self.nr_total() * self.nz_total()
    }

    /// The flat index of cell `(i, j)`: `i · nz_total + j`.
    ///
    /// This is on the hot path, so the bounds are only checked in debug
    /// builds. An out-of-range `(i, j)` gives a wrong index in release.
    #[inline]
    pub fn idx(&self, i: usize, j: usize) -> usize {
        debug_assert!(
            i < self.nr_total() && j < self.nz_total(),
            "cell ({i}, {j}) is outside a {} × {} grid",
            self.nr_total(),
            self.nz_total()
        );
        i * self.nz_total() + j
    }

    /// The local physical cell area at `(i, j)`: the product of the two
    /// cell widths. This is the residual row scale of design doc D8; on a
    /// uniform grid it is `dr · dz`.
    pub fn cell_area(&self, i: usize, j: usize) -> f64 {
        self.rho.cell_width[i] * self.z.cell_width[j]
    }

    /// Fill the ghost cells of one grid function by parity.
    ///
    /// With `g` ghosts and signs `s_ρ`, `s_z` from `parities`:
    ///
    /// 1. along ρ, for every `j`: `v[idx(g−1−k, j)] = s_ρ · v[idx(g+k, j)]`;
    /// 2. then along z, for every `i`, ghost rows included:
    ///    `v[idx(i, g−1−k)] = s_z · v[idx(i, g+k)]`,
    ///
    /// for `k` in `0 .. g`. Because the z pass runs second and reads the ρ
    /// ghost rows, each corner ghost gets `s_ρ · s_z` times its real mirror.
    /// Real cells are not touched.
    ///
    /// # Errors
    ///
    /// [`GridError::WrongLength`] if `values.len() != dim()`.
    pub fn fill_ghosts(&self, values: &mut [f64], parities: Parities) -> Result<(), GridError> {
        if values.len() != self.dim() {
            return Err(GridError::WrongLength {
                expected: self.dim(),
                actual: values.len(),
            });
        }
        let ghost = self.ghost();
        let row_length = self.nz_total();

        // Along ρ: whole z-rows are contiguous, so copy row g + k into row
        // g − 1 − k. Splitting the buffer gives one mutable half (the ghost
        // rows) and one shared half (the real rows) at the same time.
        let sign_rho = parities.rho.sign();
        let (ghost_rows, real_rows) = values.split_at_mut(ghost * row_length);
        for k in 0..ghost {
            let source = &real_rows[k * row_length..(k + 1) * row_length];
            let target = &mut ghost_rows[(ghost - 1 - k) * row_length..(ghost - k) * row_length];
            for (t, s) in target.iter_mut().zip(source) {
                *t = sign_rho * s;
            }
        }

        // Along z: within each row (ghost rows included), mirror the first
        // real cells into the ghost cells.
        let sign_z = parities.z.sign();
        for row in values.chunks_exact_mut(row_length) {
            for k in 0..ghost {
                row[ghost - 1 - k] = sign_z * row[ghost + k];
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::field::Parity;

    fn uniform(n_cells: usize, step: f64) -> Axis {
        Axis::new(
            n_cells,
            Map::Uniform { step },
            Edge::Symmetry,
            Edge::Outer,
            Order::Four,
        )
        .unwrap()
    }

    fn mapped(n_cells: usize, map: Map) -> Axis {
        Axis::new(n_cells, map, Edge::Symmetry, Edge::Outer, Order::Four).unwrap()
    }

    fn grid(n_rho: usize, n_z: usize, dr: f64, dz: f64) -> Grid2d {
        Grid2d::new(uniform(n_rho, dr), uniform(n_z, dz), Order::Four).unwrap()
    }

    fn assert_relative(actual: f64, expected: f64, tolerance: f64, what: &str) {
        let error = (actual - expected).abs() / expected.abs();
        assert!(
            error <= tolerance,
            "{what}: {actual:e} vs {expected:e} (relative error {error:e}, tolerance {tolerance:e})"
        );
    }

    /// Assert that two numbers are the same `f64`, bit for bit.
    ///
    /// Comparing `to_bits()` says "bitwise" in the code itself. (Clippy's
    /// `float_cmp` does not look inside `assert_eq!`, so an
    /// `#[expect(clippy::float_cmp)]` there would never be fulfilled.)
    fn assert_same(actual: f64, expected: f64, what: &str) {
        assert_eq!(
            actual.to_bits(),
            expected.to_bits(),
            "{what}: {actual:e} is not bitwise {expected:e}"
        );
    }

    /// A uniform order-4 grid with `N` interior points has the C's sizing
    /// (`NrTotal = N + 4`, ghost 2), the C `IDX` map and the C
    /// coordinates `dr * (i + 0.5 - ghost)`, bit for bit.
    #[test]
    fn uniform_grid_follows_the_c_conventions() {
        let (dr, dz) = (0.125, 0.1);
        // [6, 64]: an order-4 axis needs n_cells ≥ 6 since NR-23.
        for n in [6, 64] {
            let grid = grid(n + 2, n + 2, dr, dz);
            let (nr_total, nz_total) = (n + 4, n + 4);
            assert_eq!(grid.ghost(), 2);
            assert_eq!((grid.nr_total(), grid.nz_total()), (nr_total, nz_total));
            assert_eq!(grid.dim(), nr_total * nz_total);
            for i in 0..nr_total {
                for j in 0..nz_total {
                    assert_eq!(grid.idx(i, j), i * nz_total + j);
                }
            }
            for i in 0..nr_total {
                assert_same(
                    grid.rho().coordinate()[i],
                    dr * (i as f64 + 0.5 - 2.0),
                    &format!("rho, n = {n}, i = {i}"),
                );
            }
            for j in 0..nz_total {
                assert_same(
                    grid.z().coordinate()[j],
                    dz * (j as f64 + 0.5 - 2.0),
                    &format!("z, n = {n}, j = {j}"),
                );
            }
        }
    }

    #[test]
    fn uniform_constructor_matches_two_uniform_axes() {
        let built = Grid2d::uniform(66, 10, 0.25, 0.5, Order::Four).unwrap();
        assert_eq!(built, grid(66, 10, 0.25, 0.5));
        assert_eq!((built.nr_total(), built.nz_total()), (68, 12));
        let error = Grid2d::uniform(66, 7, 0.25, 0.5, Order::Four).unwrap_err();
        assert!(matches!(error, GridError::TooFewCells { n_cells: 7, .. }));
        assert!(matches!(
            Grid2d::uniform(66, 66, 0.0, 0.25, Order::Four),
            Err(GridError::InvalidStep(_))
        ));
    }

    #[test]
    fn uniform_factors_are_exact() {
        let axis = uniform(20, 0.1);
        for i in 0..axis.n_total() {
            assert_same(axis.cell_width()[i], 0.1, "cell width");
            assert_same(axis.inv_jacobian()[i], 1.0, "1/R′");
            assert_same(axis.inv_jacobian_sq()[i], 1.0, "1/R′²");
            assert_same(axis.curvature()[i], 0.0, "R″/R′³");
        }
        let g = grid(20, 12, 0.1, 0.25);
        assert_same(g.cell_area(3, 7), 0.1 * 0.25, "cell area");
    }

    /// The analytic `(R, R′, R″)` from the table in the [`Map`] docs, with
    /// the odd extension.
    fn analytic(map: Map, x: f64) -> (f64, f64, f64) {
        match map {
            Map::Uniform { .. } => (x, 1.0, 0.0),
            Map::Compactified { scale } => (
                scale * x / (1.0 - x.powi(2)),
                scale * (1.0 + x.powi(2)) / (1.0 - x.powi(2)).powi(2),
                2.0 * scale * x * (3.0 + x.powi(2)) / (1.0 - x.powi(2)).powi(3),
            ),
            Map::Sinh { scale, width } => (
                scale * (x / width).sinh(),
                scale / width * (x / width).cosh(),
                scale / width.powi(2) * (x / width).sinh(),
            ),
        }
    }

    fn mapped_axes() -> [(&'static str, Axis); 2] {
        [
            ("compactified", mapped(32, Map::Compactified { scale: 2.0 })),
            (
                "sinh",
                mapped(
                    32,
                    Map::Sinh {
                        scale: 1.0,
                        width: 0.3,
                    },
                ),
            ),
        ]
    }

    #[test]
    fn metric_factors_match_the_analytic_formulas() {
        for (name, axis) in mapped_axes() {
            let h = axis.step();
            assert_relative(h, 1.0 / 32.0, 0.0, name);
            for i in 0..axis.n_total() {
                let x = h * (i as f64 + 0.5 - axis.ghost() as f64);
                let (r, r1, r2) = analytic(axis.map(), x);
                let what = format!("{name}, cell {i}");
                let tolerance = 1e-14;
                assert_relative(axis.coordinate()[i], r, tolerance, &what);
                assert_relative(axis.inv_jacobian()[i], 1.0 / r1, tolerance, &what);
                assert_relative(axis.inv_jacobian_sq()[i], 1.0 / (r1 * r1), tolerance, &what);
                assert_relative(axis.curvature()[i], r2 / r1.powi(3), tolerance, &what);
                assert_relative(axis.cell_width()[i], r1 * h, tolerance, &what);
            }
        }
    }

    #[test]
    fn map_derivatives_match_finite_differences() {
        let delta = 1e-6;
        for (name, axis) in mapped_axes() {
            let map = axis.map();
            for i in 0..axis.n_total() {
                let x = axis.step() * (i as f64 + 0.5 - axis.ghost() as f64);
                let here = map.evaluate(x);
                let plus = map.evaluate(x + delta);
                let minus = map.evaluate(x - delta);
                let what = format!("{name}, cell {i}");
                let first_fd = (plus.value - minus.value) / (2.0 * delta);
                assert_relative(here.first, first_fd, 1e-8, &format!("{what}, R′"));
                let second_fd = (plus.first - minus.first) / (2.0 * delta);
                assert_relative(here.second, second_fd, 1e-6, &format!("{what}, R″"));
            }
        }
    }

    #[test]
    fn ghosts_use_the_odd_extension() {
        for (name, axis) in mapped_axes() {
            let g = axis.ghost();
            for k in 0..g {
                let (ghost, real) = (g - 1 - k, g + k);
                assert_same(
                    axis.coordinate()[ghost],
                    -axis.coordinate()[real],
                    &format!("{name}: R is odd"),
                );
                assert_same(
                    axis.inv_jacobian()[ghost],
                    axis.inv_jacobian()[real],
                    &format!("{name}: R′ is even"),
                );
                assert_same(
                    axis.curvature()[ghost],
                    -axis.curvature()[real],
                    &format!("{name}: R″ is odd"),
                );
            }
        }
    }

    #[test]
    fn compactified_outer_cell_is_finite() {
        let n = 32;
        let scale = 2.0;
        let axis = mapped(n, Map::Compactified { scale });
        let last = axis.n_total() - 1;
        // x = 1 − h/2 with h = 1/N gives R = L · 2N(2N − 1) / (4N − 1).
        let n_f = n as f64;
        let expected = scale * 2.0 * n_f * (2.0 * n_f - 1.0) / (4.0 * n_f - 1.0);
        assert_relative(axis.coordinate()[last], expected, 1e-12, "outer cell");
        for factor in [
            axis.coordinate(),
            axis.inv_jacobian(),
            axis.inv_jacobian_sq(),
            axis.curvature(),
            axis.cell_width(),
        ] {
            assert!(factor[last].is_finite());
        }
    }

    /// Fill the real cells of a grid function from `u(ρ, z)`, set every
    /// ghost to NaN, fill the ghosts, and check every cell against `u`.
    fn check_fill(u: impl Fn(f64, f64) -> f64, parities: Parities) -> (Grid2d, Vec<f64>) {
        let g = grid(10, 12, 0.125, 0.1);
        let ghost = g.ghost();
        let mut values = vec![0.0; g.dim()];
        for i in 0..g.nr_total() {
            for j in 0..g.nz_total() {
                let is_ghost = i < ghost || j < ghost;
                values[g.idx(i, j)] = if is_ghost {
                    f64::NAN
                } else {
                    u(g.rho().coordinate()[i], g.z().coordinate()[j])
                };
            }
        }
        let before = values.clone();
        g.fill_ghosts(&mut values, parities).unwrap();
        for i in 0..g.nr_total() {
            for j in 0..g.nz_total() {
                let index = g.idx(i, j);
                let expected = u(g.rho().coordinate()[i], g.z().coordinate()[j]);
                assert!(
                    (values[index] - expected).abs() <= 1e-14 * expected.abs().max(1.0),
                    "cell ({i}, {j}): {} vs {expected}",
                    values[index]
                );
                if i >= ghost && j >= ghost {
                    assert_eq!(
                        values[index].to_bits(),
                        before[index].to_bits(),
                        "real cell ({i}, {j}) changed"
                    );
                }
            }
        }
        (g, values)
    }

    #[test]
    fn ghost_fill_even_even() {
        let even = Parities {
            rho: Parity::Even,
            z: Parity::Even,
        };
        check_fill(|rho, z| 1.0 + rho * rho + z * z, even);
    }

    #[test]
    fn ghost_fill_odd_even() {
        let odd_even = Parities {
            rho: Parity::Odd,
            z: Parity::Even,
        };
        check_fill(|rho, z| rho * z * z, odd_even);
    }

    #[test]
    fn ghost_fill_odd_odd_corners() {
        let odd_odd = Parities {
            rho: Parity::Odd,
            z: Parity::Odd,
        };
        let (g, values) = check_fill(|rho, z| rho * z, odd_odd);
        // In a corner both coordinates are negative, so ρ·z is positive:
        // the two sign flips cancel. Check it explicitly.
        let ghost = g.ghost();
        for a in 0..ghost {
            for b in 0..ghost {
                let corner = values[g.idx(a, b)];
                let mirror = values[g.idx(2 * ghost - 1 - a, 2 * ghost - 1 - b)];
                assert!(corner > 0.0);
                assert!((corner - mirror).abs() <= 1e-15 * mirror);
            }
        }
    }

    #[test]
    fn ghost_fill_rejects_wrong_length() {
        let g = grid(10, 12, 0.125, 0.1);
        let mut values = vec![0.0; g.dim() - 1];
        let parities = Parities {
            rho: Parity::Even,
            z: Parity::Even,
        };
        let error = g.fill_ghosts(&mut values, parities).unwrap_err();
        assert_eq!(
            error,
            GridError::WrongLength {
                expected: g.dim(),
                actual: g.dim() - 1
            }
        );
        assert_eq!(
            error.to_string(),
            "a grid function needs 168 values, got 167"
        );
    }

    fn axis_error(n_cells: usize, map: Map, inner: Edge, outer: Edge) -> GridError {
        Axis::new(n_cells, map, inner, outer, Order::Four).unwrap_err()
    }

    const UNIT: Map = Map::Uniform { step: 0.1 };

    #[test]
    fn too_few_cells_is_an_error() {
        let error = axis_error(7, UNIT, Edge::Symmetry, Edge::Outer);
        assert_eq!(
            error,
            GridError::TooFewCells {
                n_cells: 7,
                minimum: 8,
                order: Order::Four
            }
        );
        assert_eq!(
            error.to_string(),
            "an axis at order 4 needs at least 8 cells, got 7 \
             (the order + 2 second-derivative closure must fit)"
        );
        assert!(Axis::new(8, UNIT, Edge::Symmetry, Edge::Outer, Order::Four).is_ok());
    }

    #[test]
    fn invalid_step_is_an_error() {
        for step in [0.0, -0.1, f64::INFINITY] {
            let error = axis_error(10, Map::Uniform { step }, Edge::Symmetry, Edge::Outer);
            assert_eq!(error, GridError::InvalidStep(step));
        }
        let error = axis_error(
            10,
            Map::Uniform { step: f64::NAN },
            Edge::Symmetry,
            Edge::Outer,
        );
        assert!(matches!(error, GridError::InvalidStep(s) if s.is_nan()));
        assert_eq!(
            GridError::InvalidStep(-0.1).to_string(),
            "the uniform step must be a finite number above zero, got -0.1"
        );
    }

    #[test]
    fn invalid_scale_is_an_error() {
        let compactified = Map::Compactified { scale: -1.0 };
        let sinh = Map::Sinh {
            scale: 0.0,
            width: 0.3,
        };
        assert_eq!(
            axis_error(10, compactified, Edge::Symmetry, Edge::Outer),
            GridError::InvalidScale(-1.0)
        );
        assert_eq!(
            axis_error(10, sinh, Edge::Symmetry, Edge::Outer),
            GridError::InvalidScale(0.0)
        );
        assert_eq!(
            GridError::InvalidScale(-1.0).to_string(),
            "the map scale must be a finite number above zero, got -1"
        );
    }

    #[test]
    fn invalid_width_is_an_error() {
        let sinh = Map::Sinh {
            scale: 1.0,
            width: f64::NEG_INFINITY,
        };
        assert_eq!(
            axis_error(10, sinh, Edge::Symmetry, Edge::Outer),
            GridError::InvalidWidth(f64::NEG_INFINITY)
        );
        assert_eq!(
            GridError::InvalidWidth(0.0).to_string(),
            "the sinh map width must be a finite number above zero, got 0"
        );
    }

    #[test]
    fn non_finite_metric_is_an_error() {
        // sinh(x/σ) overflows f64 for x/σ above about 710.
        let sinh = Map::Sinh {
            scale: 1.0,
            width: 1e-3,
        };
        let error = axis_error(10, sinh, Edge::Symmetry, Edge::Outer);
        let GridError::NonFiniteMetric {
            factor,
            cell,
            value,
        } = error
        else {
            panic!("expected NonFiniteMetric, got {error:?}");
        };
        assert_eq!(factor, "coordinate");
        assert!(value.is_infinite());
        assert!(cell >= 2);
        assert_eq!(
            error.to_string(),
            format!("the metric factor coordinate is not finite at cell {cell} (value inf)")
        );
    }

    #[test]
    fn unsupported_edges_are_an_error() {
        for (inner, outer) in [
            (Edge::Outer, Edge::Outer),
            (Edge::Symmetry, Edge::Symmetry),
            (Edge::Outer, Edge::Symmetry),
        ] {
            assert_eq!(
                axis_error(10, UNIT, inner, outer),
                GridError::UnsupportedEdges { inner, outer }
            );
        }
        assert_eq!(
            GridError::UnsupportedEdges {
                inner: Edge::Outer,
                outer: Edge::Outer
            }
            .to_string(),
            "unsupported edges (inner Outer, outer Outer): \
             only inner Symmetry with outer Outer is supported"
        );
    }

    #[test]
    fn order_mismatch_is_an_error() {
        let six = Axis::new(12, UNIT, Edge::Symmetry, Edge::Outer, Order::Six).unwrap();
        let error = Grid2d::new(uniform(12, 0.1), six, Order::Four).unwrap_err();
        assert_eq!(
            error,
            GridError::OrderMismatch {
                axis: "z",
                axis_order: Order::Six,
                grid_order: Order::Four
            }
        );
        assert_eq!(
            error.to_string(),
            "the z axis was built for order 6, but the grid is order 4"
        );
    }
}
