"""Domain-truncation study: one l=1 star solved on many grids, to compare two error sources.

The C solver solves the same l=1 boson star (frequency omega held fixed, so the star is the
same physical object on every grid) on a list of grids. The outer radius L and the grid
step h vary. The Komar mass M and angular momentum J are compared:

  * domain sweeps: L varies at fixed h; the reference is the largest L;
  * resolution sweep: h halves at fixed L = 16; the reference is the finest h.

Differences are raw differences against the reference. No Richardson extrapolation.

Usage (from the repo root; the C solver needs the oneAPI environment):
    source /opt/intel/oneapi/setvars.sh && uv run tools/domain_study.py run [--star w0.8495]
    uv run tools/domain_study.py report [--star w0.8495] \
        --doc docs/results/domain-truncation-study.md \
        --figure docs/results/figures/domain-truncation.png

The star is selected with --star (default w0.7069); it fixes the seed solution, the held
frequency, the branch derivatives dM/domega and dJ/domega, the study directory and the sweeps.
"""

import argparse
import csv
import math
import os
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import matplotlib
import numpy as np
from rotboson_io import find_solution_dirs, read_hdf5

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402

REPO = Path(__file__).resolve().parent.parent
BINARY = REPO / "build" / "release" / "ROTBOSON"

# Both seeds are l=1 runbook campaign solutions at h = 0.125, N = 128 (132 points with ghosts).
SOURCE_DR = 0.125
SOURCE_N_TOTAL = 132  # 128 interior points + 2 ghost points on each side
NUM_THREADS = 16

# C parameter key -> dataset name in solution.h5 (and seed file name).
SEED_FIELDS = {
    "log_alpha_i": "log_alpha_f.asc",
    "beta_i": "beta_f.asc",
    "log_h_i": "log_h_f.asc",
    "log_a_i": "log_a_f.asc",
    "psi_i": "psi_f.asc",
    "lambda_i": "lambda_f.asc",
}


@dataclass(frozen=True)
class Case:
    """One grid: step h and N interior points per direction (order 4, 2 ghost points)."""

    h: float
    n: int

    @property
    def name(self) -> str:
        return f"h{self.h:g}_N{self.n}"

    @property
    def outer_radius(self) -> float:
        """L: the solver's outer radius rr_inf = h * (N + 2)."""
        return self.h * (self.n + 2)

    @property
    def boundary_node(self) -> float:
        """Radius of the last grid node, where the boundary conditions are imposed."""
        return self.h * (self.n + 1.5)


@dataclass(frozen=True)
class Star:
    """One star to study: its seed, held frequency, branch derivatives and sweeps."""

    source: Path
    omega: float
    dm_domega: float
    dj_domega: float
    study: Path
    sweeps: dict[str, tuple[Case, ...]]
    may_fail: set[str]
    # Cases excluded from the J power-law fits (the dilute star's L = 12 row sits in the
    # matter tail, outside the asymptotic regime; it is also a MAY_FAIL case).
    fit_exclude: set[str]
    dj_branch_note: str
    seed_note: str


# Each sweep lists its cases in order; the LAST case is the reference.
_SWEEPS_W07069: dict[str, tuple[Case, ...]] = {
    "domain_h0.125": tuple(Case(0.125, n) for n in (62, 94, 126, 158, 190, 222, 254)),
    "domain_h0.25": tuple(Case(0.25, n) for n in (62, 94, 126, 158, 190, 222, 254)),
    "domain_h0.5": tuple(Case(0.5, n) for n in (30, 46, 62, 94, 126, 190, 254)),
    "resolution_L16": (Case(0.5, 30), Case(0.25, 62), Case(0.125, 126), Case(0.0625, 254)),
    "resolution_L32": (Case(0.5, 62), Case(0.25, 126), Case(0.125, 254)),
}
# The dilute star (F2): larger star, so the sweeps start at larger L where useful.
_SWEEPS_W08495: dict[str, tuple[Case, ...]] = {
    "domain_h0.125": tuple(Case(0.125, n) for n in (94, 126, 190, 254)),
    "domain_h0.25": tuple(Case(0.25, n) for n in (62, 94, 126, 190, 254)),
    "domain_h0.5": tuple(Case(0.5, n) for n in (30, 62, 126, 254)),
    "resolution_L16": (Case(0.5, 30), Case(0.25, 62), Case(0.125, 126), Case(0.0625, 254)),
    "resolution_L32": (Case(0.5, 62), Case(0.25, 126), Case(0.125, 254)),
}

STARS: dict[str, Star] = {
    # Step 120 of the l=1 runbook campaign (h = 0.125, N = 128), omega = 0.706917.
    # dM/domega from campaign steps 119 and 121; dJ/domega from steps at omega = 0.704681
    # and 0.709176 (h = 0.125). |Delta M| / dm_domega is the frequency shift changing M so.
    "w0.7069": Star(
        source=REPO
        / "out"
        / "campaigns"
        / "runbook-l1"
        / "l=1,w=7.06917E-01,dr=1.25000E-01,N=0128",
        omega=0.7069,
        dm_domega=1.405,
        dj_domega=1.991,
        study=REPO / "out" / "studies" / "domain-truncation",
        sweeps=_SWEEPS_W07069,
        may_fail={c.name for c in _SWEEPS_W07069["domain_h0.5"]},
        fit_exclude=set(),
        dj_branch_note="campaign steps omega = 0.704681 and 0.709176; dM/dJ = 0.7055 ≈ omega, as",
        seed_note="The star is step 120 of the l=1 runbook campaign (`out/campaigns/runbook-l1`), used as",
    ),
    # Runbook solution at omega = 0.849517. Branch derivatives from campaign steps at
    # omega = 0.847409 and 0.851607 (M 1.25371 -> 1.24612, J 1.30712 -> 1.29822).
    "w0.8495": Star(
        source=REPO
        / "out"
        / "campaigns"
        / "runbook-l1"
        / "l=1,w=8.49517E-01,dr=1.25000E-01,N=0128",
        omega=0.8495,
        dm_domega=-1.807,
        dj_domega=-2.122,
        study=REPO / "out" / "studies" / "domain-truncation-w085",
        sweeps=_SWEEPS_W08495,
        may_fail={c.name for c in _SWEEPS_W08495["domain_h0.5"]} | {Case(0.125, 94).name},
        fit_exclude={Case(0.125, 94).name},
        dj_branch_note="campaign steps omega = 0.847409 and 0.851607; dM/dJ = 0.851 ≈ omega, as",
        seed_note=(
            "The star is the l=1 runbook campaign solution at omega = 0.849517 "
            "(`out/campaigns/runbook-l1/l=1,w=8.49517E-01,dr=1.25000E-01,N=0128`), used as"
        ),
    ),
}


def all_cases(star: Star) -> list[Case]:
    """Every distinct case of a star, smallest grid first."""
    unique = {c for cases in star.sweeps.values() for c in cases}
    return sorted(unique, key=lambda c: (c.n, -c.h))


def export_seed(star: Star, seed_dir: Path) -> None:
    """Write the star's source solution fields as text files the C solver can read."""
    datasets, _ = read_hdf5(star.source / "solution.h5")
    seed_dir.mkdir(parents=True, exist_ok=True)
    for name in SEED_FIELDS.values():
        field = np.asarray(datasets[name], dtype=float)
        if field.shape != (SOURCE_N_TOTAL, SOURCE_N_TOTAL):
            raise SystemExit(f"{name}: shape {field.shape}, expected {SOURCE_N_TOTAL}^2")
        np.savetxt(seed_dir / name, field, fmt="%.18E", delimiter="\t")


def render_params(case: Case, seed_dir: Path, star: Star) -> str:
    """The C parameter file for one case: fixed omega, seeded from the source solution."""
    lines = [
        f"dr = {case.h:.6E}",
        f"dz = {case.h:.6E}",
        f"NrInterior = {case.n}",
        f"NzInterior = {case.n}",
        "order = 4",
        "l = 1",
        "m = 1.0",
        f"w0 = {star.omega:.10E}",
        "fixedPhi = 0",
        "fixedOmega = 1",
        "readInitialData = 3",
    ]
    lines += [f'{key} = "{(seed_dir / name).resolve()}"' for key, name in SEED_FIELDS.items()]
    lines += [
        f"NrTotalInitial = {SOURCE_N_TOTAL}",
        f"NzTotalInitial = {SOURCE_N_TOTAL}",
        "order_i = 4",
        "ghost_i = 2",
        f"dr_i = {SOURCE_DR:.6E}",
        f"dz_i = {SOURCE_DR:.6E}",
        "solverType = 1",
        "localSolver = 1",
        "epsilon = 1.0E-10",
        "maxNewtonIter = 40",
        "lambda0 = 1.0E-03",
        "lambdaMin = 1.0E-06",
        "useLowRank = 0",
        'outputFormat = "hdf5"',
    ]
    return "\n".join(lines) + "\n"


def run_all(star: Star) -> int:
    """Solve every case that has not been run yet, one at a time."""
    if not BINARY.exists():
        raise SystemExit(f"{BINARY} not found; build the C solver first (README.md)")
    seed_dir = star.study / "seed"
    if not (seed_dir / "psi_f.asc").exists():
        export_seed(star, seed_dir)
    env = dict(os.environ, OMP_NUM_THREADS=str(NUM_THREADS), MKL_NUM_THREADS=str(NUM_THREADS))
    codes: dict[str, int] = {}
    for case in all_cases(star):
        case_dir = star.study / "runs" / case.name
        code_file = case_dir / "exit_code.txt"
        if code_file.exists():
            code = int(code_file.read_text())
            # Complete only if a failed run was recorded, or a successful run left its solution.
            complete = code != 0 or (
                len(sol_dirs := find_solution_dirs(case_dir)) == 1
                and (sol_dirs[0] / "solution.h5").exists()
            )
            if complete:
                codes[case.name] = code
                print(f"{case.name}: already run, exit {code}")
                continue
        case_dir.mkdir(parents=True, exist_ok=True)
        (case_dir / "params.toml").write_text(render_params(case, seed_dir, star))
        start = time.monotonic()
        with (case_dir / "run.log").open("w") as log:
            result = subprocess.run(
                [str(BINARY), "params.toml"],
                cwd=case_dir,
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
                check=False,
            )
        code_file.write_text(f"{result.returncode}\n")
        codes[case.name] = result.returncode
        print(f"{case.name}: exit {result.returncode}, {time.monotonic() - start:.0f} s")
    n_ok = sum(1 for code in codes.values() if code == 0)
    print(f"run: {len(codes)} cases, {n_ok} exit 0")
    return 0


@dataclass(frozen=True)
class Result:
    """Observables and diagnostics of one converged case."""

    case: Case
    iterations: int
    mass: float
    angular_momentum: float
    mass_surface: float
    mass_volume: float
    angular_momentum_surface: float
    angular_momentum_volume: float
    alpha_inf_minus_1: float
    beta_inf: float


def far_field_offsets(
    datasets: dict[str, np.ndarray], attrs: dict[str, object], outer_radius: float
) -> tuple[float, float]:
    """Asymptotic lapse and shift offsets (alpha_inf - 1, beta_inf) from monopole fits.

    The spherical-harmonic monopoles of sph_log_alpha_f and sph_beta_f are fitted over
    6 < r < 0.95 L: log_alpha with powers [0, 1, 3, 4] (C0 + A/r + D/r^3 + E/r^4) and
    beta with powers [0, 3, 4, 5]. The constant term of log_alpha gives alpha_inf - 1
    as expm1(C0); the constant term of beta is beta_inf.
    """
    n_r = int(attrs["NrrTotal"])  # ty: ignore[invalid-argument-type]
    n_theta = int(attrs["NthTotal"])  # ty: ignore[invalid-argument-type]
    radii_2d = np.ravel(datasets["sph_rr.asc"]).reshape(n_r, n_theta)
    angles_2d = np.ravel(datasets["sph_th.asc"]).reshape(n_r, n_theta)
    radius = radii_2d[:, 0]
    angles = angles_2d[0]
    weights = np.sin(angles)
    weights = weights / np.trapezoid(weights, angles)

    def monopole(dataset_name: str) -> np.ndarray:
        field = np.ravel(datasets[dataset_name]).reshape(n_r, n_theta)
        return np.trapezoid(field * weights, angles, axis=1)

    selected = (radius > 6.0) & (radius < 0.95 * outer_radius)
    radii = radius[selected]

    def constant_term(dataset_name: str, powers: tuple[int, ...]) -> float:
        design = np.column_stack([np.ones_like(radii) if p == 0 else radii**-p for p in powers])
        coef = np.linalg.lstsq(design, monopole(dataset_name)[selected], rcond=None)[0]
        return float(coef[0])

    log_alpha_offset = constant_term("sph_log_alpha_f.asc", (0, 1, 3, 4))
    beta_offset = constant_term("sph_beta_f.asc", (0, 3, 4, 5))
    return math.expm1(log_alpha_offset), beta_offset


def load_result(case: Case, star: Star) -> Result | None:
    """The converged result of a case, or None if it did not converge."""
    case_dir = star.study / "runs" / case.name
    code_file = case_dir / "exit_code.txt"
    if not code_file.exists():
        raise SystemExit(f"{case.name} has not been run; run `domain_study.py run` first")
    if int(code_file.read_text()) != 0:
        return None
    sol_dirs = find_solution_dirs(case_dir)
    if len(sol_dirs) != 1:
        raise SystemExit(f"{case.name}: expected one solution directory, found {len(sol_dirs)}")
    datasets, attrs = read_hdf5(sol_dirs[0] / "solution.h5")
    omega = float(np.ravel(datasets["w_f.asc"])[0])
    if abs(omega - star.omega) > 1e-12:
        raise SystemExit(f"{case.name}: omega = {omega}, expected {star.omega}")
    if abs(float(attrs["rr_inf"]) - case.outer_radius) > 1e-12:  # ty: ignore[invalid-argument-type]
        raise SystemExit(f"{case.name}: rr_inf = {attrs['rr_inf']}, expected {case.outer_radius}")
    alpha_inf_minus_1, beta_inf = far_field_offsets(datasets, attrs, case.outer_radius)
    return Result(
        case=case,
        iterations=len(np.ravel(datasets["lambda.asc"])),
        mass=float(attrs["M_KOMAR"]),  # ty: ignore[invalid-argument-type]
        angular_momentum=float(attrs["J_KOMAR"]),  # ty: ignore[invalid-argument-type]
        mass_surface=float(np.ravel(datasets["M_Komar1.asc"])[-1]),
        mass_volume=float(np.ravel(datasets["M_Komar2.asc"])[-1]),
        angular_momentum_surface=float(np.ravel(datasets["J_Komar1.asc"])[-1]),
        angular_momentum_volume=float(np.ravel(datasets["J_Komar2.asc"])[-1]),
        alpha_inf_minus_1=alpha_inf_minus_1,
        beta_inf=beta_inf,
    )


def observed_order(m_coarse: float, m_mid: float, m_fine: float) -> float:
    """Convergence order from three levels with h halving: log2 of the ratio of differences."""
    return math.log2(abs(m_coarse - m_mid) / abs(m_mid - m_fine))


def power_law_exponent_triple(
    outer_radii: tuple[float, float, float], values: tuple[float, float, float]
) -> float:
    """Exponent p in values = J_inf + A * L^-p, from three (L, value) points."""
    radius1, radius2, radius3 = outer_radii
    value1, value2, value3 = values
    observed_ratio = (value1 - value2) / (value2 - value3)

    def ratio(exponent: float) -> float:
        return (math.pow(radius1, -exponent) - math.pow(radius2, -exponent)) / (
            math.pow(radius2, -exponent) - math.pow(radius3, -exponent)
        )

    low, high = 0.01, 10.0
    for _ in range(80):
        midpoint = 0.5 * (low + high)
        if ratio(midpoint) < observed_ratio:
            low = midpoint
        else:
            high = midpoint
    return 0.5 * (low + high)


def fit_j_power_law(outer_radii: np.ndarray, values: np.ndarray) -> tuple[float, float, float]:
    """Free-exponent fit values = J_inf + A * L^-p by profile least squares over p.

    For each p the linear least-squares fit of [1, L^-p] is exact, so the residual sum of
    squares is minimised over p (coarse scan, then golden-section refinement).
    Returns (J_inf, A, p).
    """

    def fit_at(exponent: float) -> tuple[float, np.ndarray]:
        design = np.column_stack([np.ones_like(outer_radii), outer_radii**-exponent])
        coef = np.linalg.lstsq(design, values, rcond=None)[0]
        residual = float(np.sum((values - design @ coef) ** 2))
        return residual, coef

    scan = np.linspace(0.1, 8.0, 791)
    best = min(scan, key=lambda p: fit_at(float(p))[0])
    low, high = max(0.05, float(best) - 0.01), float(best) + 0.01
    inv_phi = (math.sqrt(5) - 1) / 2
    inner = high - inv_phi * (high - low)
    outer = low + inv_phi * (high - low)
    for _ in range(80):
        if fit_at(inner)[0] < fit_at(outer)[0]:
            high, outer, inner = outer, inner, high - inv_phi * (high - low)
        else:
            low, inner, outer = inner, outer, low + inv_phi * (high - low)
    exponent = 0.5 * (low + high)
    _, coef = fit_at(exponent)
    return float(coef[0]), float(coef[1]), exponent


def j_domain_error_at_l16(star: Star) -> float | None:
    """|J(L=16) - J_inf| for a star, from its h = 0.125 L^-3 fit (fit_exclude rows dropped).

    Returns None if that star's runs are not available (used only for the dilute star's
    comparison bullet against the compact star).
    """
    try:
        radii: list[float] = []
        values: list[float] = []
        j_at_16: float | None = None
        for case in star.sweeps["domain_h0.125"]:
            result = load_result(case, star)
            if result is None or case.name in star.fit_exclude:
                continue
            radii.append(case.outer_radius)
            values.append(result.angular_momentum)
            if case.outer_radius == 16:
                j_at_16 = result.angular_momentum
        if j_at_16 is None or len(radii) < 3:
            return None
    except SystemExit, OSError, KeyError, ValueError:
        return None
    outer_radii = np.array(radii, dtype=float)
    design = np.column_stack([np.ones_like(outer_radii), outer_radii**-3])
    coef = np.linalg.lstsq(design, np.array(values, dtype=float), rcond=None)[0]
    return abs(j_at_16 - float(coef[0]))


def format_two_significant_figures(value: float) -> str:
    """Format a nonzero number to two significant figures, e.g. 1.7e-4."""
    exponent = math.floor(math.log10(abs(value)))
    mantissa = round(value / 10**exponent, 1)
    if abs(mantissa) >= 10:
        mantissa /= 10
        exponent += 1
    return f"{mantissa:.1f}e{exponent}"


@dataclass(frozen=True)
class SweepRow:
    """One converged case in a sweep: its grid, observables and errors against the reference."""

    sweep: str
    case: str
    L: float
    boundary_node: float
    h: float
    N: int
    iterations: int
    M: float
    J: float
    abs_dM: float
    abs_dJ: float
    omega_equivalent: float


def sweep_table(
    name: str, results: dict[Case, Result | None], star: Star
) -> tuple[list[str], list[SweepRow]]:
    """Markdown lines and CSV rows for one sweep. The reference is the last converged case."""
    cases = star.sweeps[name]
    ref_case = next((c for c in reversed(cases) if results[c] is not None), None)
    if ref_case is None:
        raise SystemExit(f"{name}: no case converged")
    ref = results[ref_case]
    assert ref is not None
    lines = [
        f"### {name} (reference: {ref_case.name}, L = {ref_case.outer_radius:g}, h = {ref_case.h:g})",
        "",
        "| L | boundary node | h | N | Newton iters | M | J | abs(M - M_ref) | abs(J - J_ref) | omega-equivalent (M) | order p (M) | order p (J) |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    rows: list[SweepRow] = []
    for i, case in enumerate(cases):
        res = results[case]
        if res is None:
            lines.append(
                f"| {case.outer_radius:g} | {case.boundary_node:g} | {case.h:g} | {case.n} "
                "| did not converge | | | | | | | |"
            )
            continue
        dm = abs(res.mass - ref.mass)
        dj = abs(res.angular_momentum - ref.angular_momentum)
        order_m = ""
        order_j = ""
        if name.startswith("resolution") and i + 2 < len(cases):
            mid, fine = results[cases[i + 1]], results[cases[i + 2]]
            if mid is not None and fine is not None:
                order_m = f"{observed_order(res.mass, mid.mass, fine.mass):.2f}"
                order_j = f"{observed_order(res.angular_momentum, mid.angular_momentum, fine.angular_momentum):.2f}"
        is_ref = case == ref_case
        lines.append(
            f"| {case.outer_radius:g} | {case.boundary_node:g} | {case.h:g} | {case.n} "
            f"| {res.iterations} | {res.mass:.10f} | {res.angular_momentum:.10f} "
            f"| {'ref' if is_ref else f'{dm:.3e}'} | {'ref' if is_ref else f'{dj:.3e}'} "
            f"| {'ref' if is_ref else f'{dm / abs(star.dm_domega):.3e}'} | {order_m} | {order_j} |"
        )
        rows.append(
            SweepRow(
                sweep=name,
                case=case.name,
                L=case.outer_radius,
                boundary_node=case.boundary_node,
                h=case.h,
                N=case.n,
                iterations=res.iterations,
                M=res.mass,
                J=res.angular_momentum,
                abs_dM=dm,
                abs_dJ=dj,
                omega_equivalent=dm / abs(star.dm_domega),
            )
        )
    return lines + [""], rows


def plot(
    rows: list[SweepRow],
    domain_error_l16: float,
    j_fits: dict[str, tuple[float, float]],
    figure: Path,
    star: Star,
) -> None:
    """Three panels: abs(Delta M) against L, abs(Delta M) against h, and abs(J - J_inf) against L."""
    fig, (ax_l, ax_h, ax_j) = plt.subplots(1, 3, figsize=(18, 5), constrained_layout=True)
    domain_series = (
        ("domain_h0.125", "tab:blue"),
        ("domain_h0.25", "tab:orange"),
        ("domain_h0.5", "tab:red"),
    )
    for sweep, color in domain_series:
        pts = [r for r in rows if r.sweep == sweep and r.abs_dM > 0]
        if not pts:
            continue
        ref_l = max(r.L for r in rows if r.sweep == sweep)
        ax_l.semilogy(
            [r.L for r in pts],
            [r.abs_dM for r in pts],
            "o-",
            color=color,
            label=f"h = {sweep.removeprefix('domain_h')} (ref: L = {ref_l:g})",
        )
    ax_l.set_xlabel("outer radius L")
    ax_l.set_title("Domain sweep: |M(L) - M(L_ref)|")

    pts = [r for r in rows if r.sweep == "resolution_L16" and r.abs_dM > 0]
    hs = np.array([r.h for r in pts])
    ax_h.loglog(
        hs, [r.abs_dM for r in pts], "o-", color="tab:green", label="L = 16 (ref: h = 0.0625)"
    )
    if len(pts) > 0:
        anchor = pts[-1].abs_dM / pts[-1].h ** 4
        ax_h.loglog(hs, anchor * hs**4, "k:", label="slope 4 (guide)")
    ax_h.axhline(
        domain_error_l16,
        color="tab:blue",
        ls="--",
        label="domain error at L = 16, h = 0.125",
    )
    ax_h.set_xlabel("grid step h")
    ax_h.set_title("Resolution sweep: |M(h) - M(h_ref)|")

    for sweep, color in domain_series:
        if sweep not in j_fits:
            continue
        j_inf = j_fits[sweep][0]
        j_pts = [r for r in rows if r.sweep == sweep and abs(r.J - j_inf) > 0]
        ax_j.loglog(
            [r.L for r in j_pts],
            [abs(r.J - j_inf) for r in j_pts],
            "o-",
            color=color,
            label=f"h = {sweep.removeprefix('domain_h')} (J_inf from L^-3 fit)",
        )
    guide_l = np.array([8.0, max(r.L for r in rows)])
    ax_j.loglog(guide_l, abs(j_fits["domain_h0.25"][1]) * guide_l**-3, "k--", label="L^-3")
    ax_j.set_xlabel("outer radius L")
    ax_j.set_title("Domain sweep: |J(L) - J_inf|")
    ax_j.set_ylabel("|J(L) - J_inf|")
    ax_j.grid(alpha=0.3, which="both")
    ax_j.legend(fontsize=9)

    for ax in (ax_l, ax_h):
        ax.set_ylabel("|Delta M| (Komar mass)")
        ax.grid(alpha=0.3, which="both")
        ax.legend(fontsize=9)
        right = ax.secondary_yaxis(
            "right",
            functions=(lambda m: m / abs(star.dm_domega), lambda w: w * abs(star.dm_domega)),
        )
        right.set_ylabel("omega-equivalent |Delta M| / (dM/domega)")
    fig.suptitle(f"l = 1 star at fixed omega = {star.omega} (C solver, order 4)")
    figure.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(figure, dpi=100)


def report(doc: Path, figure: Path, star: Star) -> int:
    """Write the CSV, the figure and the results page from the finished runs."""
    cases = all_cases(star)
    results = {case: load_result(case, star) for case in cases}
    failed = [c.name for c, r in results.items() if r is None]
    if any(name not in star.may_fail for name in failed):
        raise SystemExit(f"unexpected non-converged cases: {failed}")
    print(f"report: {len(cases) - len(failed)} of {len(cases)} runs converged")

    lines_by_sweep: dict[str, list[str]] = {}
    rows: list[SweepRow] = []
    for name in star.sweeps:
        lines, sweep_rows = sweep_table(name, results, star)
        lines_by_sweep[name] = lines
        rows += sweep_rows

    csv_path = star.study / "results.csv"
    with csv_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(asdict(rows[0]).keys()))
        writer.writeheader()
        writer.writerows(asdict(row) for row in rows)
    print(f"wrote {csv_path.relative_to(REPO)}")

    def mass(h: float, n: int) -> float:
        res = results[Case(h, n)]
        if res is None:
            raise SystemExit(f"case h={h} N={n} did not converge")
        return res.mass

    def angular_momentum(h: float, n: int) -> float:
        res = results[Case(h, n)]
        if res is None:
            raise SystemExit(f"case h={h} N={n} did not converge")
        return res.angular_momentum

    def fit_rows(sweep_name: str) -> list[SweepRow]:
        """Converged rows of a sweep used for J fits (fit_exclude rows dropped)."""
        return [r for r in rows if r.sweep == sweep_name and r.case not in star.fit_exclude]

    domain_sweeps = [name for name in star.sweeps if name.startswith("domain_")]

    # Fit J = J_inf + A L^-3 in each domain sweep (columns [1, L^-3]).
    j_fits: dict[str, tuple[float, float]] = {}
    j_free_fits: dict[str, tuple[float, float, float]] = {}
    for sweep_name in domain_sweeps:
        sweep_rows = fit_rows(sweep_name)
        if len(sweep_rows) < 2:
            continue
        outer_radii = np.array([r.L for r in sweep_rows], dtype=float)
        j_values = np.array([r.J for r in sweep_rows], dtype=float)
        design = np.column_stack([np.ones_like(outer_radii), outer_radii**-3])
        coef = np.linalg.lstsq(design, j_values, rcond=None)[0]
        j_fits[sweep_name] = (float(coef[0]), float(coef[1]))
        if len(sweep_rows) >= 3:
            j_free_fits[sweep_name] = fit_j_power_law(outer_radii, j_values)

    # Free-exponent p from consecutive triples in the h = 0.125 and h = 0.25 domain sweeps.
    triple_ps: list[float] = []
    for sweep_name in ("domain_h0.125", "domain_h0.25"):
        sweep_rows = fit_rows(sweep_name)
        for first, second, third in zip(sweep_rows, sweep_rows[1:], sweep_rows[2:], strict=False):
            step1 = first.J - second.J
            step2 = second.J - third.J
            # Skip triples with a sign change, or a last step near the floor (the h = 0.25
            # triples ending at L = 56 and 64 have last steps of about 2e-6 to 3e-6).
            if step1 * step2 <= 0 or abs(step2) < 5e-6 or abs(step1) <= abs(step2):
                continue
            triple_ps.append(
                power_law_exponent_triple(
                    (first.L, second.L, third.L), (first.J, second.J, third.J)
                )
            )

    j_inf_h0125 = j_fits["domain_h0.125"][0]
    a_h025 = j_fits["domain_h0.25"][1]
    domain_j_l16 = abs(angular_momentum(0.125, 126) - j_inf_h0125)
    raw_j_l16_l32 = abs(angular_momentum(0.125, 126) - angular_momentum(0.125, 254))
    tail_j_l32 = abs(a_h025) * 32**-3

    domain_l16 = abs(mass(0.125, 126) - mass(0.125, 254))
    m_domain_h025 = abs(mass(0.25, 62) - mass(0.25, 126))
    m_discrepancy = abs(domain_l16 - m_domain_h025)
    m_bound = max(domain_l16, m_domain_h025)
    resolution_h0125 = abs(mass(0.125, 126) - mass(0.0625, 254))
    resolution_j_raw = abs(angular_momentum(0.125, 126) - angular_momentum(0.0625, 254))
    # The h = 0.5 case is a MAY_FAIL case; the first J order is unavailable if it failed.
    h05_l16 = results[Case(0.5, 30)]
    order_j_first = (
        observed_order(
            h05_l16.angular_momentum, angular_momentum(0.25, 62), angular_momentum(0.125, 126)
        )
        if h05_l16 is not None
        else None
    )
    order_j_last = observed_order(
        angular_momentum(0.25, 62), angular_momentum(0.125, 126), angular_momentum(0.0625, 254)
    )
    order_m_last = observed_order(mass(0.25, 62), mass(0.125, 126), mass(0.0625, 254))
    resolution_j = resolution_j_raw * 2**order_j_last / (2**order_j_last - 1)
    resolution_m = resolution_h0125 * 2**order_m_last / (2**order_m_last - 1)
    ratio_j = domain_j_l16 / resolution_j
    # L where |A| L^-3 equals the J resolution error.
    crossover_l = (abs(a_h025) / resolution_j) ** (1 / 3)
    j_at_l24 = abs(a_h025) * 24**-3
    m_ratio = m_bound / resolution_h0125
    # Spread of M over L = 32..64 at h = 0.25 (the tail floor quoted below).
    m_tail_values = [r.M for r in fit_rows("domain_h0.25") if r.L in (32.0, 48.0, 64.0)]
    m_tail_spread = max(m_tail_values) - min(m_tail_values) if m_tail_values else 0.0
    # Worst-case |dM/dL| near L = 16 from the L = 12 and L = 24 runs (fallback: L = 16 and 24,
    # used when the L = 12 row is excluded from fits as expected-poor).
    if results[Case(0.125, 94)] is not None and Case(0.125, 94).name not in star.fit_exclude:
        slope_l16 = abs(mass(0.125, 190) - mass(0.125, 94)) / (
            Case(0.125, 190).outer_radius - Case(0.125, 94).outer_radius
        )
    else:
        slope_l16 = abs(mass(0.125, 190) - mass(0.125, 126)) / (
            Case(0.125, 190).outer_radius - Case(0.125, 126).outer_radius
        )
    j_slope_l16 = 3 * abs(a_h025) / 16**4
    resolution_rows = [r for r in rows if r.sweep == "resolution_L16"]
    j_shift_pct = 0.0
    m_shift_pct = 0.0
    for upper, lower in zip(resolution_rows, resolution_rows[1:], strict=False):
        shift = abs(lower.boundary_node - upper.boundary_node)
        j_shift_pct = max(j_shift_pct, 100 * j_slope_l16 * shift / abs(upper.J - lower.J))
        m_shift_pct = max(m_shift_pct, 100 * slope_l16 * shift / abs(upper.M - lower.M))
    # A fractional change eps in a difference changes a log2 ratio by about eps / ln(2).
    order_change = (j_shift_pct / 100) / math.log(2)

    # Cross-term test: Delta_L(h) = value(L = 16) - value(L = 32) at each h, fitted as
    # Delta_L(h) = Delta_L(0) + c h^4 over the available h values.
    cross_h: list[float] = []
    cross_dm: list[float] = []
    cross_dj: list[float] = []
    for step in (0.5, 0.25, 0.125):
        at_16 = results[Case(step, int(round(16 / step)) - 2)]
        at_32 = results[Case(step, int(round(32 / step)) - 2)]
        if at_16 is None or at_32 is None:
            continue
        cross_h.append(step)
        cross_dm.append(at_16.mass - at_32.mass)
        cross_dj.append(at_16.angular_momentum - at_32.angular_momentum)

    def cross_fit(deltas: list[float]) -> tuple[float, float, float] | None:
        """Least-squares fit Delta_L(0) + c h^4; returns (Delta_L(0), c, max residual)."""
        if len(deltas) < 2:
            return None
        steps = np.array(cross_h, dtype=float)
        design = np.column_stack([np.ones_like(steps), steps**4])
        values = np.array(deltas, dtype=float)
        coef = np.linalg.lstsq(design, values, rcond=None)[0]
        max_residual = float(np.max(np.abs(values - design @ coef)))
        return float(coef[0]), float(coef[1]), max_residual

    cross_m_fit = cross_fit(cross_dm)
    cross_j_fit = cross_fit(cross_dj)

    # First-law residuals DeltaM - omega DeltaJ for consecutive pairs in each domain sweep.
    first_law_rows: list[tuple[str, float, float, float, float, float]] = []
    for sweep_name in domain_sweeps:
        sweep_rows = [r for r in rows if r.sweep == sweep_name]
        for first, second in zip(sweep_rows, sweep_rows[1:], strict=False):
            dm_pair = first.M - second.M
            dj_pair = first.J - second.J
            first_law_rows.append(
                (sweep_name, first.L, second.L, dm_pair, dj_pair, dm_pair - star.omega * dj_pair)
            )

    # For the dilute star: the compact star's J domain error at L = 16 (same definition).
    compact_j_err = (
        j_domain_error_at_l16(STARS["w0.7069"]) if star is not STARS["w0.7069"] else None
    )

    plot(rows, domain_l16, j_fits, figure, star)
    print(f"wrote {figure}")

    commit = subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"],
        cwd=REPO,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    figure_rel = os.path.relpath(figure, doc.parent)
    star_key = next(key for key, value in STARS.items() if value is star)
    h025_rows = fit_rows("domain_h0.25")
    h025_range = f"{h025_rows[0].L:g}–{h025_rows[-1].L:g}" if h025_rows else "—"
    triple_range = (
        f"p = {min(triple_ps):.1f}–{max(triple_ps):.1f}" if triple_ps else "no usable triples"
    )
    j_order_note = (
        f"For J: {order_j_first:.2f} and {order_j_last:.2f}."
        if order_j_first is not None
        else f"For J: {order_j_last:.2f} (the h = 0.5 case did not converge)."
    )
    page = [
        "# Domain truncation against resolution: one l=1 star",
        "",
        f"Date: {time.strftime('%Y-%m-%d')}",
        f"Commit: {commit}",
        "",
        "The C solver solves one l=1 boson star on several grids, with the coordinate frequency",
        f"held fixed at omega = {star.omega}.",
        "Up to boundary effects this is the same physical star on every grid.",
        "The Robin outer conditions leave the asymptotic lapse and shift slightly off their flat",
        "values (by about L^-3 and L^-4), so the physical frequency differs between grids by a",
        "tiny amount. That is the main mechanism of the domain error below.",
        f"{star.seed_note}",
        "the initial guess. The observables are the Komar mass M and angular momentum J.",
        "",
        "- **L** is the solver's outer radius `rr_inf` = h (N + 2). The boundary conditions are",
        '  imposed at the last grid node, at h (N + 1.5) (column "boundary node").',
        "- **abs(M - M_ref)** is the raw difference from the sweep's reference case (its last converged row).",
        "  No Richardson extrapolation.",
        f"- **omega-equivalent** (M only) is abs(M - M_ref) / (dM/domega), with dM/domega = {star.dm_domega:g} on the",
        "  branch at this omega: the frequency shift that changes M by the same amount. For J use",
        f"  dJ/domega = {star.dj_domega:g} ({star.dj_branch_note}",
        "  the first law requires).",
        "- **order p** (M only) = log2 of the ratio of two consecutive differences (three levels, h halving).",
        f"  {j_order_note}",
        "",
        "## Reproduce",
        "",
        f"    source /opt/intel/oneapi/setvars.sh && uv run tools/domain_study.py run --star {star_key}",
        f"    uv run tools/domain_study.py report --star {star_key} --doc {doc} \\",
        f"        --figure {figure}",
        "",
        f"Run outputs: `{star.study.relative_to(REPO)}/` (not in git).",
        "",
        "## Figure",
        "",
        f"![abs(Delta M) against L, abs(Delta M) against h, and abs(J - J_inf) against L]({figure_rel})",
        "",
        "## Tables",
        "",
    ]
    for name in star.sweeps:
        page += lines_by_sweep[name]
    page += [
        "## Numbers side by side",
        "",
        f"- **J (clean observable).** The domain error falls off as L^-3: a fit J_inf + A L^-3 gives A = {a_h025:.2f} (h = 0.25, L = {h025_range}) and free-exponent fits from triples give {triple_range} in the h = 0.125 and h = 0.25 sweeps. At the production grid (L = 16, h = 0.125) the domain error is {format_two_significant_figures(domain_j_l16)} (omega-equivalent {format_two_significant_figures(domain_j_l16 / abs(star.dj_domega))}). The raw L = 16 vs L = 32 difference is {format_two_significant_figures(raw_j_l16_l32)}, because the L = 32 reference still carries about {format_two_significant_figures(tail_j_l32)}.",
        f"- **J resolution error** at h = 0.125, L = 16: {format_two_significant_figures(resolution_j_raw)} raw, {format_two_significant_figures(resolution_j)} Richardson (p = {order_j_last:.2f}). **J domain / resolution ≈ {ratio_j:.1f}.** The domain error equals the resolution error at L ≈ {crossover_l:.0f}; L = 24 gives {format_two_significant_figures(j_at_l24)}.",
        f"- **M.** The L = 16 vs L = 32 difference is {format_two_significant_figures(domain_l16)} at h = 0.125 but {format_two_significant_figures(m_domain_h025)} at h = 0.25 (discrepancy {format_two_significant_figures(m_discrepancy)}). **Bound: |M domain error| ≲ {format_two_significant_figures(m_bound)} at L = 16** (the larger of the two differences), against an M resolution error of {format_two_significant_figures(resolution_h0125)} raw ({format_two_significant_figures(resolution_m)} Richardson). So M domain / resolution ≲ {m_ratio:.2f}. The cross-term test below separates the h-dependent part of the L = 16 vs 32 difference from its h = 0 value.",
        f"- **Tail at L = 32.** J: about {format_two_significant_figures(tail_j_l32)}. M: spread {format_two_significant_figures(m_tail_spread)} over L = 32–64 at h = 0.25.",
        f"- **Boundary-node shift** in the resolution sweep (h·(N + 1.5) moves by h/2 per level): at most {j_shift_pct:.1f}% of the J differences and at most {m_shift_pct:.2f}% of the M differences (worst-case slopes near L = 16). It changes the observed order by ≤ {order_change:.2f}.",
    ]
    if compact_j_err is not None:
        page.append(
            f"- **Dilute vs compact (J at L = 16).** The J domain error at L = 16, by the same "
            f"h = 0.125 L^-3-fit definition as the first bullet, is "
            f"{format_two_significant_figures(domain_j_l16)} for omega = {star.omega} and "
            f"{format_two_significant_figures(compact_j_err)} for omega = 0.7069, a ratio of "
            f"{domain_j_l16 / compact_j_err:.1f}x, against about 15x predicted from "
            f"(star size / L)^3 scaling in the follow-up spec."
        )
    if failed:
        page.append(f"- Did not converge: {', '.join(failed)}.")

    page += [
        "",
        "## Cross-term test",
        "",
        "Delta_L(h) = M(16) - M(32) (signed), and the same definition for J:",
        "",
    ]
    for step, delta_m, delta_j in zip(cross_h, cross_dm, cross_dj, strict=True):
        page.append(f"- h = {step:g}: ΔM = {delta_m:.3e}, ΔJ = {delta_j:.3e}.")
    if cross_m_fit is not None and cross_j_fit is not None:
        page.append(
            f"- Fit Δ_L(h) = Δ_L(0) + c h^4 (least squares over the available h): "
            f"M: Δ_L(0) = {cross_m_fit[0]:.3e}, c = {cross_m_fit[1]:.3e} "
            f"(max residual {cross_m_fit[2]:.3e}); "
            f"J: Δ_L(0) = {cross_j_fit[0]:.3e}, c = {cross_j_fit[1]:.3e} "
            f"(max residual {cross_j_fit[2]:.3e})."
        )
    else:
        page.append("- Fewer than two h values converged at both L = 16 and L = 32, so no fit.")

    page += [
        "",
        "## J power law on each domain sweep",
        "",
        "Free fit J = J_inf + A L^-p (profile least squares over p) and fixed fit "
        "J_inf + A L^-3, per domain sweep:",
        "",
        "| sweep | L range | points | free J_inf | free A | free p | L^-3 fit A |",
        "|---|---|---|---|---|---|---|",
    ]
    for sweep_name in domain_sweeps:
        sweep_rows = fit_rows(sweep_name)
        if not sweep_rows or sweep_name not in j_fits:
            continue
        l_range = f"{sweep_rows[0].L:g}–{sweep_rows[-1].L:g}"
        if sweep_name in j_free_fits:
            free_inf, free_a, free_p = j_free_fits[sweep_name]
            page.append(
                f"| {sweep_name} | {l_range} | {len(sweep_rows)} | {free_inf:.10f} "
                f"| {free_a:.4g} | {free_p:.2f} | {j_fits[sweep_name][1]:.4g} |"
            )
        else:
            page.append(
                f"| {sweep_name} | {l_range} | {len(sweep_rows)} | | | | "
                f"{j_fits[sweep_name][1]:.4g} |"
            )
    if star.fit_exclude:
        excluded = ", ".join(sorted(star.fit_exclude))
        page.append(
            f"- Excluded from these fits: {excluded} (the row expected to be poor, "
            "where the matter tail still reaches the boundary)."
        )
    for sweep_name in domain_sweeps:
        sweep_rows = fit_rows(sweep_name)
        j_steps = [b.J - a.J for a, b in zip(sweep_rows, sweep_rows[1:], strict=False)]
        if j_steps and min(j_steps) < 0 < max(j_steps):
            page.append(
                f"- In {sweep_name} the J values are non-monotone in L "
                f"(range {max(r.J for r in sweep_rows) - min(r.J for r in sweep_rows):.3e}), "
                "so the free fit there is degenerate."
            )

    page += [
        "",
        "## Diagnostics",
        "",
        "M_Komar1 (surface) and M_Komar2 (volume) are reported separately; their split is a "
        "free quadrature-error estimate. The far-field offsets are monopole fits over "
        "6 < r < 0.95 L of `sph_log_alpha_f` (C0 + A/r + D/r^3 + E/r^4, with "
        "alpha_inf - 1 = expm1(C0)) and `sph_beta_f` (C0 + A/r^3 + B/r^4 + C/r^5):",
        "",
        "| case | L | h | M_Komar1 - M_Komar2 | J_Komar1 - J_Komar2 | alpha_inf - 1 | beta_inf |",
        "|---|---|---|---|---|---|---|",
    ]
    for case in cases:
        result = results[case]
        if result is None:
            continue
        page.append(
            f"| {case.name} | {case.outer_radius:g} | {case.h:g} "
            f"| {result.mass_surface - result.mass_volume:.3e} "
            f"| {result.angular_momentum_surface - result.angular_momentum_volume:.3e} "
            f"| {result.alpha_inf_minus_1:.3e} | {result.beta_inf:.3e} |"
        )
    page += [
        "",
        "No M estimator here is fundamentally less boundary-sensitive, because the surface "
        "and volume Komar integrals move together with L, so the improvement lever is the "
        "boundary condition itself (the next asymptotic order for ln alpha and ln a/ln h), "
        "not the choice of estimator.",
        "",
        "First-law residuals ΔM - omega ΔJ for consecutive domain differences "
        "(a pure frequency shift along the branch gives 0):",
        "",
        "| sweep | L1 -> L2 | ΔM | ΔJ | ΔM - omega ΔJ |",
        "|---|---|---|---|---|",
    ]
    for sweep_name, l1, l2, dm_pair, dj_pair, residual in first_law_rows:
        page.append(
            f"| {sweep_name} | {l1:g} -> {l2:g} | {dm_pair:.3e} | {dj_pair:.3e} | {residual:.3e} |"
        )
    page.append("")
    doc.parent.mkdir(parents=True, exist_ok=True)
    doc.write_text("\n".join(page))
    print(f"wrote {doc}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = parser.add_subparsers(dest="command", required=True)
    star_parent = argparse.ArgumentParser(add_help=False)
    star_parent.add_argument(
        "--star", choices=sorted(STARS), default="w0.7069", help="which star to study"
    )
    sub.add_parser("run", parents=[star_parent], help="solve every case not run yet")
    rep = sub.add_parser(
        "report", parents=[star_parent], help="write the CSV, figure and results page"
    )
    rep.add_argument("--doc", type=Path, required=True)
    rep.add_argument("--figure", type=Path, required=True)
    args = parser.parse_args()
    star = STARS[args.star]
    if args.command == "run":
        return run_all(star)
    return report(args.doc, args.figure, star)


if __name__ == "__main__":
    sys.exit(main())
