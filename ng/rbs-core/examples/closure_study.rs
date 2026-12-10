//! The closure study for design doc D5: does dropping the outer closure
//! accuracy from `q = p` to `q = p − 2` change the error of a *solution*?
//!
//! A closure of accuracy `q` always shows `h^q` in the max error of the
//! derivative itself. What matters for the solver is the error of the
//! solution of an elliptic problem, which can keep order `p` with a lower
//! closure (Gustafsson). So this solves a 1D model problem with the same
//! structure as the real system, on the ρ axis:
//!
//! ```text
//! u″ + (2/ρ) u′ − u = f(ρ),     exact u = 1/(1 + ρ²)
//! ```
//!
//! `u` is even, with power-law fall-off. The operator is built column by
//! column from the `rbs_core::derivative` operators applied to unit vectors, with a
//! Dirichlet row `u = exact` at the last cell, and solved by dense
//! Gaussian elimination.
//!
//! Run it with
//!
//! ```text
//! cd ng && cargo run --release -p rbs-core --example closure_study
//! ```

use std::fmt::Write as _;

use rbs_core::derivative::{Derivatives, Direction};
use rbs_core::field::{Parities, Parity};
use rbs_core::mesh::{Axis, Edge, Grid2d, Map};
use rbs_core::stencil::{Accuracy, Derivative, Order};

type Error = Box<dyn std::error::Error>;

const EVEN: Parities = Parities {
    rho: Parity::Even,
    z: Parity::Even,
};

const SIZES: [usize; 4] = [32, 64, 128, 256];

/// The exact solution `1/(1 + ρ²)`.
fn exact(rho: f64) -> f64 {
    1.0 / (1.0 + rho * rho)
}

/// The source `f = u″ + (2/ρ) u′ − u` for the exact solution.
fn source(rho: f64) -> f64 {
    let d = 1.0 + rho * rho;
    let first = -2.0 * rho / (d * d);
    let second = (6.0 * rho * rho - 2.0) / (d * d * d);
    second + 2.0 * first / rho - exact(rho)
}

/// One of the three maps of the study, for `n` cells.
#[derive(Clone, Copy)]
enum MapKind {
    Uniform,
    Sinh,
    Compactified,
}

impl MapKind {
    const ALL: [MapKind; 3] = [MapKind::Uniform, MapKind::Sinh, MapKind::Compactified];

    fn map(self, n: usize) -> Map {
        match self {
            MapKind::Uniform => Map::Uniform {
                step: 16.0 / n as f64,
            },
            MapKind::Sinh => Map::Sinh {
                scale: 1.0,
                width: 0.3,
            },
            MapKind::Compactified => Map::Compactified { scale: 2.0 },
        }
    }

    fn name(self) -> &'static str {
        match self {
            MapKind::Uniform => "uniform",
            MapKind::Sinh => "sinh",
            MapKind::Compactified => "compactified",
        }
    }
}

/// The max error of the discrete solution with `n` cells, order `order`
/// and closure accuracy `closure`: over all real cells, and over the
/// outer quarter of the cells, where the closures act.
fn solution_error(
    kind: MapKind,
    order: Order,
    closure: Accuracy,
    n: usize,
) -> Result<[f64; 2], Error> {
    let rho_axis = Axis::new(n, kind.map(n), Edge::Symmetry, Edge::Outer, order)?;
    // The z axis only has to exist: the smallest size the order allows.
    let z_cells = order.get() as usize + 4;
    let z_axis = Axis::new(
        z_cells,
        Map::Uniform { step: 1.0 },
        Edge::Symmetry,
        Edge::Outer,
        order,
    )?;
    let grid = Grid2d::new(rho_axis, z_axis, order)?;
    let operator = Derivatives::with_closure_accuracy(&grid, closure)?;
    let g = grid.ghost();
    let rho = &grid.rho().coordinate()[g..];

    // Column c of the operator is its action on the unit vector of cell c.
    // Only the z-column j = g is used; the mirror rule adds the ghost's
    // contribution by parity.
    let mut matrix = vec![vec![0.0; n]; n];
    let mut unit = vec![0.0; grid.dim()];
    for c in 0..n {
        unit[grid.idx(g + c, g)] = 1.0;
        let accuracy = order.accuracy();
        let first =
            operator.derivative(Direction::Rho, Derivative::First, accuracy, EVEN, &unit)?;
        let second =
            operator.derivative(Direction::Rho, Derivative::Second, accuracy, EVEN, &unit)?;
        unit[grid.idx(g + c, g)] = 0.0;
        for (r, row) in matrix.iter_mut().enumerate().take(n - 1) {
            let cell = grid.idx(g + r, g);
            row[c] = second[cell] + 2.0 / rho[r] * first[cell];
        }
        matrix[c][c] -= if c < n - 1 { 1.0 } else { 0.0 };
    }
    // Dirichlet row at the last cell.
    matrix[n - 1].fill(0.0);
    matrix[n - 1][n - 1] = 1.0;
    let mut rhs: Vec<f64> = rho.iter().map(|&r| source(r)).collect();
    rhs[n - 1] = exact(rho[n - 1]);

    let solution = solve(matrix, rhs).ok_or("singular matrix")?;
    let errors: Vec<f64> = solution
        .iter()
        .zip(rho)
        .map(|(u, &r)| (u - exact(r)).abs())
        .collect();
    let max = |values: &[f64]| values.iter().copied().fold(0.0, f64::max);
    Ok([max(&errors), max(&errors[3 * n / 4..])])
}

/// Solve `A x = b` by Gaussian elimination with partial pivoting. `None`
/// if a pivot is exactly zero.
fn solve(mut a: Vec<Vec<f64>>, mut b: Vec<f64>) -> Option<Vec<f64>> {
    let n = b.len();
    for k in 0..n {
        // Pivot: the row at or below k with the largest |a[i][k]|.
        let pivot = (k..n).max_by(|&i, &j| a[i][k].abs().total_cmp(&a[j][k].abs()))?;
        if a[pivot][k] == 0.0 {
            return None;
        }
        a.swap(k, pivot);
        b.swap(k, pivot);
        // Eliminate below the pivot. `split_at_mut` lends row k and the
        // rows below it at the same time.
        let (upper, lower) = a.split_at_mut(k + 1);
        let pivot_row = &upper[k];
        for (offset, row) in lower.iter_mut().enumerate() {
            let factor = row[k] / pivot_row[k];
            if factor != 0.0 {
                for (x, p) in row[k..].iter_mut().zip(&pivot_row[k..]) {
                    *x -= factor * p;
                }
                b[k + 1 + offset] -= factor * b[k];
            }
        }
    }
    // Back substitution.
    let mut x = vec![0.0; n];
    for k in (0..n).rev() {
        let tail: f64 = a[k][k + 1..]
            .iter()
            .zip(&x[k + 1..])
            .map(|(a, x)| a * x)
            .sum();
        x[k] = (b[k] - tail) / a[k][k];
    }
    Some(x)
}

fn main() -> Result<(), Error> {
    println!("Solution error of u'' + (2/rho) u' - u = f, exact u = 1/(1 + rho^2).");
    for (title, region) in [("all cells", 0), ("outer quarter of the cells", 1)] {
        println!();
        println!("Max error over {title}:");
        println!();
        println!(
            "| p | q | map | e(32) | e(64) | e(128) | e(256) | order 32→64 | 64→128 | 128→256 |"
        );
        println!("|---|---|---|---|---|---|---|---|---|---|");
        for order in [Order::Two, Order::Four, Order::Six, Order::Eight] {
            let p = order.get();
            let closures: Vec<u32> = [p, p.saturating_sub(2)]
                .into_iter()
                .filter(|&q| q >= 2)
                .collect();
            for q in closures {
                let closure = Accuracy::new(q)?;
                for kind in MapKind::ALL {
                    let errors = SIZES
                        .iter()
                        .map(|&n| Ok(solution_error(kind, order, closure, n)?[region]))
                        .collect::<Result<Vec<_>, Error>>()?;
                    let mut line = format!("| {p} | {q} | {} |", kind.name());
                    for e in &errors {
                        write!(line, " {e:.2e} |")?;
                    }
                    for pair in errors.windows(2) {
                        write!(line, " {:.2} |", (pair[0] / pair[1]).log2())?;
                    }
                    println!("{line}");
                }
            }
        }
    }
    Ok(())
}
