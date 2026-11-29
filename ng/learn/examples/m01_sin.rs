//! Module 1: convergence of centred finite differences on sin(x).
//!
//! Differentiates `sin` on a periodic grid over `[0, 2 pi)` with `n = 2^p`
//! points, `p` in 3..=20, at second and fourth order. Prints the grid spacing,
//! the maximum error against `cos`, and the observed convergence rate between
//! neighbouring rows.
//!
//! Run with `cargo run --release --example m01_sin`.

use std::f64::consts::PI;

use learn::fd::{max_error, DiffOrder, PeriodicGrid};

/// One row of the table.
struct Row {
    n: usize,
    h: f64,
    error_2: f64,
    error_4: f64,
}

fn row(p: u32) -> Result<Row, Box<dyn std::error::Error>> {
    let grid = PeriodicGrid::new(1 << p, 2.0 * PI)?;
    Ok(Row {
        n: grid.n(),
        h: grid.h(),
        error_2: max_error(grid, f64::sin, f64::cos, DiffOrder::Two),
        error_4: max_error(grid, f64::sin, f64::cos, DiffOrder::Four),
    })
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let rows = (3..=20).map(row).collect::<Result<Vec<_>, _>>()?;

    println!(
        "{:>8} {:>12} {:>12} {:>12} {:>10} {:>10}",
        "n", "h", "e_2", "e_4", "rate_2", "rate_4"
    );
    println!("{}", "-".repeat(70));

    // The first row has no coarser neighbour, so its rates are "-".
    let first = &rows[0];
    println!(
        "{:>8} {:>12.6} {:>12.3e} {:>12.3e} {:>10} {:>10}",
        first.n, first.h, first.error_2, first.error_4, "-", "-"
    );
    // Each later row's observed order compares it with the previous row.
    for pair in rows.windows(2) {
        let (coarse, fine) = (&pair[0], &pair[1]);
        println!(
            "{:>8} {:>12.6} {:>12.3e} {:>12.3e} {:>10.3} {:>10.3}",
            fine.n,
            fine.h,
            fine.error_2,
            fine.error_4,
            (coarse.error_2 / fine.error_2).log2(),
            (coarse.error_4 / fine.error_4).log2(),
        );
    }
    Ok(())
}
