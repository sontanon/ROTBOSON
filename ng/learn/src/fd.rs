/// A periodic grid in one dimension.
/// The grid is fully specified by the period length and the number of points.
/// It the follows that a periodic function will have f(x) = f(k * length + x)
/// for any integer k.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PeriodicGrid {
    n: usize,
    length: f64,
    h: f64,
}

impl PeriodicGrid {
    /// Create a new grid with n points for a given periodic length.
    ///
    /// # Panics
    ///
    /// Panics if the number of points or length are not positive.
    #[must_use]
    pub fn new(n: usize, length: f64) -> Self {
        assert!(
            n > 0,
            "number of interior points must be greater than zero (n={n})"
        );
        assert!(
            length > 0.0,
            "length must be greater than zero (length={length})"
        );
        #[allow(clippy::cast_precision_loss)]
        let h = length / (n as f64);
        assert!(h.is_finite() && h > 0.0, "dx must be positive, got {h}");
        Self { n, length, h }
    }
    /// The total number of points.
    #[must_use]
    pub fn n(&self) -> usize {
        self.n
    }
    /// The periodic length.
    #[must_use]
    pub fn length(&self) -> f64 {
        self.length
    }
    /// The step size.
    #[must_use]
    pub fn h(&self) -> f64 {
        self.h
    }
    #[must_use]
    /// Given an integer i, the equivalent integer in the positive interval [0, n-1]
    pub fn idx(&self, i: i64) -> usize {
        i.rem_euclid(self.n as i64) as usize
    }
    /// Given an integer, the equivalent position in the positive interval [0, l-h]
    #[must_use]
    pub fn x_bounded(&self, i: i64) -> f64 {
        self.h * (self.idx(i) as f64)
    }
}

/// The supported finite difference order.
/// Can be two or four.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DiffOrder {
    Two,
    Four,
}

impl DiffOrder {
    /// For a given finite difference order, the associated stencil.
    #[must_use]
    pub fn stencil(self) -> &'static [(i64, f64)] {
        match self {
            DiffOrder::Two => &[(-1, -0.5), (1, 0.5)],
            DiffOrder::Four => &[
                (-2, 1.0 / 12.0),
                (-1, -2.0 / 3.0),
                (1, 2.0 / 3.0),
                (2, -1.0 / 12.0),
            ],
        }
    }
}

/// A periodic field is a grid in addition to a buffer of values.
/// The values has n points with the natural continuation that
/// values[n] = values[0] given periodicity.
pub struct PeriodicField {
    grid: PeriodicGrid,
    values: Vec<f64>,
}

impl PeriodicField {
    /// A zero valued periodic field.
    #[must_use]
    pub fn zeros(grid: PeriodicGrid) -> Self {
        Self {
            grid,
            values: vec![0.0; grid.n],
        }
    }
    /// Given a function in floating point numbers and a grid, produce a field
    /// with the appropriate values.
    /// Notice that there is no checking that f(length) = f(0), it is up to the
    /// user to check or live with the consequences.
    pub fn from_function<F>(grid: PeriodicGrid, f: F) -> Self
    where
        F: Fn(f64) -> f64,
    {
        let values = (0..grid.n).map(|i| f(grid.x_bounded(i as i64))).collect();
        Self { grid, values }
    }
    /// Fetch the value at index i, where the index will be normalized to the
    /// appropriate index in [0, n-1]
    #[must_use]
    pub fn at(&self, i: i64) -> f64 {
        self.values[self.grid.idx(i)]
    }
    /// Set the value at index i to the value specified.
    pub fn set(&mut self, i: i64, value: f64) {
        self.values[self.grid.idx(i)] = value;
    }
    /// Produce the finite difference of the order specified.
    #[must_use]
    pub fn diff(&self, order: DiffOrder) -> Self {
        let stencil = order.stencil();
        let values = (0..self.grid.n as i64)
            .map(|i| {
                let sum: f64 = stencil.iter().map(|&(k, w)| w * self.at(i + k)).sum();
                sum / self.grid.h
            })
            .collect();
        Self {
            grid: self.grid,
            values,
        }
    }
}

/// Given an expression `f`, and its derivative `f_prime`, along with a specified `order`,
/// and the parameters for a grid, calculate the maximum absolute error between the
/// derivative expression and the finite difference on the grid.
pub fn max_error<F, G>(f: F, f_prime: G, order: DiffOrder, n: usize, length: f64) -> f64
where
    F: Fn(f64) -> f64,
    G: Fn(f64) -> f64,
{
    let grid = PeriodicGrid::new(n, length);
    let f = PeriodicField::from_function(grid, f);
    let f_prime = PeriodicField::from_function(grid, f_prime);

    let d = f.diff(order);

    (0..n as i64)
        .map(|k| f64::abs(f_prime.at(k) - d.at(k)))
        .fold(0.0, f64::max)
}

#[cfg(test)]
mod tests {}
