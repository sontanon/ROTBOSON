//! Kernel parity: generated Rust vs `SymPy` references (SAN-56 gate).
//!
//! The fixture (`tests/fixtures/kernel_parity.txt`) is produced by
//! `tools/generate_rust_kernels.py`: seeded random field states plus
//! `SymPy`-evaluated reference values for the physical-jet residual and
//! Jacobian, and for the boundary rows.  Plain `cargo test` runs this
//! without any Python present, so numeric parity holds everywhere the
//! workspace builds.
//!
//! The reference and the generated Rust evaluate the same mathematical
//! expressions in different association orders, so agreement is asserted
//! to the fixture tolerance (a few ULP, not bit-exactness).

use crate::generated::kernels::{
    jacobian_aux_physical, jacobian_physical, residual_boundary, residual_physical, BoundaryPoint,
    JetPoint, AUX_COLS, GNUM, JAC_COLS, JET_COMPONENTS,
};

/// One parsed fixture line: `key value...`.
struct Line {
    key: String,
    values: Vec<f64>,
}

fn parse_line(raw: &str) -> Option<Line> {
    let raw = raw.trim();
    if raw.is_empty() || raw.starts_with('#') {
        return None;
    }
    let mut parts = raw.split_whitespace();
    let key = parts.next()?.to_owned();
    let values = parts
        .map(|t| t.parse::<f64>().expect("fixture float"))
        .collect();
    Some(Line { key, values })
}

fn load_fixture() -> (f64, Vec<Line>) {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/fixtures/kernel_parity.txt"
    );
    let text = std::fs::read_to_string(path).expect("fixture present");
    let lines: Vec<Line> = text.lines().filter_map(parse_line).collect();
    let tolerance = lines
        .iter()
        .find(|l| l.key == "tolerance")
        .expect("tolerance line")
        .values[0];
    (tolerance, lines)
}

/// Compare `got` against the fixture `expect`, returning the worst
/// normalized deviation `|got - expect| / max(1, |expect|)`.
fn worst_deviation(got: &[f64], expect: &[f64]) -> f64 {
    let mut worst = 0.0_f64;
    for (g, e) in got.iter().zip(expect) {
        let dev = (g - e).abs() / e.abs().max(1.0);
        worst = worst.max(dev);
    }
    worst
}

/// The state count of a section header line (`residual 12` etc.).
#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
fn count_of(line: &Line) -> usize {
    let n = line.values[0];
    debug_assert!(n >= 0.0 && n.fract() == 0.0, "section count: {n}");
    n as usize
}

fn arr6(line: &Line) -> [f64; 6] {
    let v: Vec<f64> = line.values.clone();
    v.try_into().expect("six values")
}

#[test]
fn boundary_matches_sympy_references() {
    let (tol, lines) = load_fixture();
    let mut idx = 0;
    while lines[idx].key != "boundary" {
        idx += 1;
    }
    let count = count_of(&lines[idx]);
    idx += 1;
    let mut worst = 0.0_f64;
    for _ in 0..count {
        let u = arr6(&lines[idx]);
        let dr_u = arr6(&lines[idx + 1]);
        let dz_u = arr6(&lines[idx + 2]);
        let base = idx + 3;
        let scal = |i: usize| lines[base + i].values[0];
        let expect: Vec<f64> = lines[base + 8].values.clone();
        idx += 12;
        let p = BoundaryPoint {
            u,
            dr_u,
            dz_u,
            r: scal(0),
            z: scal(1),
            dr: scal(2),
            dz: scal(3),
            l: scal(4),
            m: scal(5),
            w: scal(6),
            rescale: scal(7),
        };
        let got = residual_boundary(&p);
        let dev = worst_deviation(&got, &expect);
        worst = worst.max(dev);
        assert!(
            dev <= tol,
            "boundary deviation {dev:.3e} > {tol:.0e} at state:\n{p:#?}"
        );
    }
    println!("kernel_parity boundary: worst normalized deviation {worst:.3e}");
}

#[test]
fn flat_state_residuals_vanish() {
    // All fields, derivatives, and auxiliaries zero: every bracket
    // collapses (phi = 0, a2_r = 1) and the brackets are exactly zero.
    let p = JetPoint {
        u: [0.0; 6],
        d_rho: [0.0; 6],
        d_z: [0.0; 6],
        d_rho_rho: [0.0; 6],
        d_zz: [0.0; 6],
        rho: 1.0,
        l: 1.0,
        m: 1.0,
        w: 0.5,
        q1: 1.0,
        q2: 1.0,
    };
    assert_eq!(residual_physical(&p, [0.0; 2]), [0.0; 6]);
}

#[test]
fn jacobian_laplacian_coefficients_are_one() {
    // Structural cross-check against the equations: row 0 (the alpha /
    // lapse equation) contains Drr(u1) + Dzz(u1) with unit coefficients,
    // so its own-field d_rho_rho (col 3) and d_zz (col 4) columns are
    // exactly 1 at any state. The assembly multiplies them by the cell
    // area over h^2, which gives the C's dz/dr and dr/dz on a uniform
    // grid (the leading diagonal block in csr_vars.c).
    let p = JetPoint {
        u: [0.3, -0.2, 0.1, 0.05, 0.4, -0.3],
        d_rho: [1.6, -0.8, 2.4, 0.0, -3.2, 0.8],
        d_z: [1.6, 3.2, -4.8, 6.4, 0.0, -3.2],
        d_rho_rho: [32.0, 0.0, -12.8, 6.4, 19.2, -6.4],
        d_zz: [-51.2, 102.4, 0.0, 76.8, -128.0, 51.2],
        rho: 1.5625,
        l: 2.0,
        m: 1.0,
        w: 0.8,
        q1: 1.0,
        q2: 1.0,
    };
    let j = jacobian_physical(&p, [0.7, -0.4]);
    assert_eq!(
        j[0][3].to_bits(),
        1.0_f64.to_bits(),
        "d_rho_rho column: {}",
        j[0][3]
    );
    assert_eq!(
        j[0][4].to_bits(),
        1.0_f64.to_bits(),
        "d_zz column: {}",
        j[0][4]
    );
}

#[test]
fn residual_physical_matches_sympy_references() {
    let (tol, lines) = load_fixture();
    let mut idx = 0;
    while lines[idx].key != "residual_physical" {
        idx += 1;
    }
    let count = count_of(&lines[idx]);
    idx += 1;
    let mut worst = 0.0_f64;
    for _ in 0..count {
        let u = arr6(&lines[idx]);
        let d_rho = arr6(&lines[idx + 1]);
        let d_z = arr6(&lines[idx + 2]);
        let d_rho_rho = arr6(&lines[idx + 3]);
        let d_zz = arr6(&lines[idx + 4]);
        let aux: Vec<f64> = lines[idx + 5].values.clone();
        let base = idx + 6;
        let scal = |i: usize| lines[base + i].values[0];
        let expect: Vec<f64> = lines[base + 6].values.clone();
        idx += 13;
        let p = JetPoint {
            u,
            d_rho,
            d_z,
            d_rho_rho,
            d_zz,
            rho: scal(0),
            l: scal(1),
            m: scal(2),
            w: scal(3),
            q1: scal(4),
            q2: scal(5),
        };
        let got = residual_physical(&p, [aux[0], aux[1]]);
        let dev = worst_deviation(&got, &expect);
        worst = worst.max(dev);
        assert!(
            dev <= tol,
            "residual_physical deviation {dev:.3e} > {tol:.0e} at state:\n{p:#?}"
        );
    }
    println!("kernel_parity residual_physical: worst normalized deviation {worst:.3e}");
}

#[test]
fn jacobian_physical_matches_sympy_references() {
    let (tol, lines) = load_fixture();
    let mut idx = 0;
    while lines[idx].key != "jacobian_physical" {
        idx += 1;
    }
    let count = count_of(&lines[idx]);
    idx += 1;
    let mut worst = 0.0_f64;
    for _ in 0..count {
        let u = arr6(&lines[idx]);
        let d_rho = arr6(&lines[idx + 1]);
        let d_z = arr6(&lines[idx + 2]);
        let d_rho_rho = arr6(&lines[idx + 3]);
        let d_zz = arr6(&lines[idx + 4]);
        let aux: Vec<f64> = lines[idx + 5].values.clone();
        let base = idx + 6;
        let scal = |i: usize| lines[base + i].values[0];
        let expect: Vec<f64> = lines[base + 6].values.clone();
        let expect_aux: Vec<f64> = lines[base + 7].values.clone();
        idx += 14;
        let p = JetPoint {
            u,
            d_rho,
            d_z,
            d_rho_rho,
            d_zz,
            rho: scal(0),
            l: scal(1),
            m: scal(2),
            w: scal(3),
            q1: scal(4),
            q2: scal(5),
        };
        let got = jacobian_physical(&p, [aux[0], aux[1]]);
        let flat: Vec<f64> = got.iter().flat_map(|row| row.iter().copied()).collect();
        assert_eq!(flat.len(), GNUM * JAC_COLS);
        let dev = worst_deviation(&flat, &expect);
        worst = worst.max(dev);
        assert!(
            dev <= tol,
            "jacobian_physical deviation {dev:.3e} > {tol:.0e} at state:\n{p:#?}"
        );
        let got_aux = jacobian_aux_physical(&p);
        let flat_aux: Vec<f64> = got_aux.iter().flat_map(|row| row.iter().copied()).collect();
        assert_eq!(flat_aux.len(), GNUM * AUX_COLS);
        let dev = worst_deviation(&flat_aux, &expect_aux);
        worst = worst.max(dev);
        assert!(
            dev <= tol,
            "jacobian_aux_physical deviation {dev:.3e} > {tol:.0e} at state:\n{p:#?}"
        );
    }
    println!("kernel_parity jacobian_physical: worst normalized deviation {worst:.3e}");
}

#[test]
fn jet_components_match_jet_component_order() {
    use rbs_core::derivative::JetComponent;

    let names: Vec<&str> = JetComponent::ALL
        .into_iter()
        .map(|component| match component {
            JetComponent::Value => "value",
            JetComponent::DRho => "d_rho",
            JetComponent::DZ => "d_z",
            JetComponent::DRhoRho => "d_rho_rho",
            JetComponent::DZZ => "d_zz",
        })
        .collect();
    assert_eq!(&names[..], &JET_COMPONENTS[..]);
}
