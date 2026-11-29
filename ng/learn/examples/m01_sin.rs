use std::f64::consts::PI;

use learn::fd::{max_error, DiffOrder, PeriodicField, PeriodicGrid};

struct AnalysisResult {
    n: usize,
    h: f64,
    error: f64,
}

fn analysis(p: usize, order: DiffOrder) -> AnalysisResult {
    let n = 2_usize.pow(p as u32);
    let length = 2.0 * PI;
    let h = length / (n as f64);
    let error = max_error(f64::sin, f64::cos, order, n, length);

    AnalysisResult { n, h, error }
}

fn main() {
    let analyses_2: Vec<AnalysisResult> = (3..=20).map(|k| analysis(k, DiffOrder::Two)).collect();
    let analyses_4: Vec<AnalysisResult> = (3..=20).map(|k| analysis(k, DiffOrder::Four)).collect();

    println!(
        "{:>8} {:>12} {:>12} {:>12} {:>10} {:>10}",
        "n", "h", "e_2", "e_4", "rate_2", "rate_4"
    );
    println!("{}", "-".repeat(70));

    // Each row's observed order compares it with the previous (coarser) grid.
    let mut coarser: Option<&AnalysisResult> = None;
    for finer in &analyses {
        let (rate_2, rate_4) = match coarser {
            Some(coarse) => (
                format!("{:.3}", (coarse.error_2 / finer.error_2).log2()),
                format!("{:.3}", (coarse.error_4 / finer.error_4).log2()),
            ),
            None => ("-".to_string(), "-".to_string()),
        };
        println!(
            "{:>8} {:>12.6} {:>12.3e} {:>12.3e} {:>10} {:>10}",
            finer.n, finer.h, finer.error_2, finer.error_4, rate_2, rate_4
        );
        coarser = Some(finer);
    }
}
