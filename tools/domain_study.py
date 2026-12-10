"""Domain-truncation study: one l=1 star solved on many grids, to compare two error sources.

The C solver solves the same l=1 boson star (frequency omega held fixed, so the star is the
same physical object on every grid) on a list of grids. The outer radius L and the grid
step h vary. The Komar mass M and angular momentum J are compared:

  * domain sweeps: L varies at fixed h; the reference is the largest L;
  * resolution sweep: h halves at fixed L = 16; the reference is the finest h.

Differences are raw differences against the reference. No Richardson extrapolation.

Usage (from the repo root; the C solver needs the oneAPI environment):
    source /opt/intel/oneapi/setvars.sh && uv run tools/domain_study.py run
    uv run tools/domain_study.py report --doc docs/results/domain-truncation-study.md \
        --figure docs/results/figures/domain-truncation.png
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
STUDY = REPO / "out" / "studies" / "domain-truncation"

# The star: step 120 of the l=1 runbook campaign (h = 0.125, N = 128), omega = 0.706917.
SOURCE = REPO / "out" / "campaigns" / "runbook-l1" / "l=1,w=7.06917E-01,dr=1.25000E-01,N=0128"
SOURCE_DR = 0.125
SOURCE_N_TOTAL = 132  # 128 interior points + 2 ghost points on each side
OMEGA = 0.7069  # held fixed in every solve
# dM/domega on the branch near omega = 0.7069, from campaign steps 119 and 121 (h = 0.125).
# |Delta M| / DM_DOMEGA is the frequency shift that changes M by the same amount.
DM_DOMEGA = 1.405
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


# Each sweep lists its cases in order; the LAST case is the reference.
SWEEPS: dict[str, tuple[Case, ...]] = {
    "domain_h0.125": tuple(Case(0.125, n) for n in (62, 94, 126, 190, 254)),
    "domain_h0.25": tuple(Case(0.25, n) for n in (62, 126, 190, 254)),
    "resolution_L16": (Case(0.5, 30), Case(0.25, 62), Case(0.125, 126), Case(0.0625, 254)),
}
# The only case allowed to fail (too coarse: about 4 points across the star's half-width).
MAY_FAIL = "h0.5_N30"


def all_cases() -> list[Case]:
    """Every distinct case, smallest grid first."""
    unique = {c for cases in SWEEPS.values() for c in cases}
    return sorted(unique, key=lambda c: (c.n, -c.h))


def export_seed(seed_dir: Path) -> None:
    """Write the source solution's six fields as text files the C solver can read."""
    datasets, _ = read_hdf5(SOURCE / "solution.h5")
    seed_dir.mkdir(parents=True, exist_ok=True)
    for name in SEED_FIELDS.values():
        field = np.asarray(datasets[name], dtype=float)
        if field.shape != (SOURCE_N_TOTAL, SOURCE_N_TOTAL):
            raise SystemExit(f"{name}: shape {field.shape}, expected {SOURCE_N_TOTAL}^2")
        np.savetxt(seed_dir / name, field, fmt="%.18E", delimiter="\t")


def render_params(case: Case, seed_dir: Path) -> str:
    """The C parameter file for one case: fixed omega, seeded from the source solution."""
    lines = [
        f"dr = {case.h:.6E}",
        f"dz = {case.h:.6E}",
        f"NrInterior = {case.n}",
        f"NzInterior = {case.n}",
        "order = 4",
        "l = 1",
        "m = 1.0",
        f"w0 = {OMEGA:.10E}",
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


def run_all() -> int:
    """Solve every case that has not been run yet, one at a time."""
    if not BINARY.exists():
        raise SystemExit(f"{BINARY} not found; build the C solver first (README.md)")
    seed_dir = STUDY / "seed"
    if not (seed_dir / "psi_f.asc").exists():
        export_seed(seed_dir)
    env = dict(os.environ, OMP_NUM_THREADS=str(NUM_THREADS), MKL_NUM_THREADS=str(NUM_THREADS))
    codes: dict[str, int] = {}
    for case in all_cases():
        case_dir = STUDY / "runs" / case.name
        code_file = case_dir / "exit_code.txt"
        if code_file.exists():
            codes[case.name] = int(code_file.read_text())
            print(f"{case.name}: already run, exit {codes[case.name]}")
            continue
        case_dir.mkdir(parents=True, exist_ok=True)
        (case_dir / "params.toml").write_text(render_params(case, seed_dir))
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
    """Observables of one converged case."""

    case: Case
    iterations: int
    mass: float
    angular_momentum: float


def load_result(case: Case) -> Result | None:
    """The converged result of a case, or None if it did not converge."""
    case_dir = STUDY / "runs" / case.name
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
    if abs(omega - OMEGA) > 1e-12:
        raise SystemExit(f"{case.name}: omega = {omega}, expected {OMEGA}")
    if abs(float(attrs["rr_inf"]) - case.outer_radius) > 1e-12:  # ty: ignore[invalid-argument-type]
        raise SystemExit(f"{case.name}: rr_inf = {attrs['rr_inf']}, expected {case.outer_radius}")
    return Result(
        case=case,
        iterations=len(np.ravel(datasets["lambda.asc"])),
        mass=float(attrs["M_KOMAR"]),  # ty: ignore[invalid-argument-type]
        angular_momentum=float(attrs["J_KOMAR"]),  # ty: ignore[invalid-argument-type]
    )


def observed_order(m_coarse: float, m_mid: float, m_fine: float) -> float:
    """Convergence order from three levels with h halving: log2 of the ratio of differences."""
    return math.log2(abs(m_coarse - m_mid) / abs(m_mid - m_fine))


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


def sweep_table(name: str, results: dict[Case, Result | None]) -> tuple[list[str], list[SweepRow]]:
    """Markdown lines and CSV rows for one sweep."""
    cases = SWEEPS[name]
    ref = results[cases[-1]]
    if ref is None:
        raise SystemExit(f"{name}: the reference case {cases[-1].name} did not converge")
    lines = [
        f"### {name} (reference: {cases[-1].name}, L = {cases[-1].outer_radius:g}, h = {cases[-1].h:g})",
        "",
        "| L | boundary node | h | N | Newton iters | M | J | abs(M - M_ref) | abs(J - J_ref) | omega-equivalent | order p |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    rows: list[SweepRow] = []
    for i, case in enumerate(cases):
        res = results[case]
        if res is None:
            lines.append(
                f"| {case.outer_radius:g} | {case.boundary_node:g} | {case.h:g} | {case.n} "
                "| did not converge | | | | | | |"
            )
            continue
        dm = abs(res.mass - ref.mass)
        dj = abs(res.angular_momentum - ref.angular_momentum)
        order = ""
        if name.startswith("resolution") and i + 2 < len(cases):
            mid, fine = results[cases[i + 1]], results[cases[i + 2]]
            if mid is not None and fine is not None:
                order = f"{observed_order(res.mass, mid.mass, fine.mass):.2f}"
        is_ref = case == cases[-1]
        lines.append(
            f"| {case.outer_radius:g} | {case.boundary_node:g} | {case.h:g} | {case.n} "
            f"| {res.iterations} | {res.mass:.10f} | {res.angular_momentum:.10f} "
            f"| {'ref' if is_ref else f'{dm:.3e}'} | {'ref' if is_ref else f'{dj:.3e}'} "
            f"| {'ref' if is_ref else f'{dm / DM_DOMEGA:.3e}'} | {order} |"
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
                omega_equivalent=dm / DM_DOMEGA,
            )
        )
    return lines + [""], rows


def plot(rows: list[SweepRow], domain_error_l16: float, figure: Path) -> None:
    """Two panels: abs(Delta M) against L, and abs(Delta M) against h."""
    fig, (ax_l, ax_h) = plt.subplots(1, 2, figsize=(12, 5), constrained_layout=True)
    for sweep, color in (("domain_h0.125", "tab:blue"), ("domain_h0.25", "tab:orange")):
        pts = [r for r in rows if r.sweep == sweep and r.abs_dM > 0]
        ax_l.semilogy(
            [r.L for r in pts],
            [r.abs_dM for r in pts],
            "o-",
            color=color,
            label=f"h = {sweep.removeprefix('domain_h')} (ref: largest L)",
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

    for ax in (ax_l, ax_h):
        ax.set_ylabel("|Delta M| (Komar mass)")
        ax.grid(alpha=0.3, which="both")
        ax.legend(fontsize=9)
        right = ax.secondary_yaxis(
            "right", functions=(lambda m: m / DM_DOMEGA, lambda w: w * DM_DOMEGA)
        )
        right.set_ylabel("omega-equivalent |Delta M| / (dM/domega)")
    fig.suptitle(f"l = 1 star at fixed omega = {OMEGA} (C solver, order 4)")
    figure.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(figure, dpi=100)


def report(doc: Path, figure: Path) -> int:
    """Write the CSV, the figure and the results page from the finished runs."""
    cases = all_cases()
    results = {case: load_result(case) for case in cases}
    failed = [c.name for c, r in results.items() if r is None]
    if any(name != MAY_FAIL for name in failed):
        raise SystemExit(f"unexpected non-converged cases: {failed}")
    print(f"report: {len(cases) - len(failed)} of {len(cases)} runs converged")

    lines_by_sweep: dict[str, list[str]] = {}
    rows: list[SweepRow] = []
    for name in SWEEPS:
        lines, sweep_rows = sweep_table(name, results)
        lines_by_sweep[name] = lines
        rows += sweep_rows

    csv_path = STUDY / "results.csv"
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

    domain_l16 = abs(mass(0.125, 126) - mass(0.125, 254))
    tail_l32 = abs(mass(0.25, 126) - mass(0.25, 254))
    resolution_h0125 = abs(mass(0.125, 126) - mass(0.0625, 254))
    slope_l16 = abs(mass(0.125, 190) - mass(0.125, 94)) / (
        Case(0.125, 190).outer_radius - Case(0.125, 94).outer_radius
    )
    node_shift = abs(Case(0.125, 126).boundary_node - Case(0.0625, 254).boundary_node)

    plot(rows, domain_l16, figure)
    print(f"wrote {figure}")

    commit = subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"],
        cwd=REPO,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    figure_rel = os.path.relpath(figure, doc.parent)
    page = [
        "# Domain truncation against resolution: one l=1 star",
        "",
        f"Date: {time.strftime('%Y-%m-%d')}",
        f"Commit: {commit}",
        "",
        "The C solver solves one l=1 boson star on several grids. The frequency is held fixed at",
        f"omega = {OMEGA}, so every grid solves for the same physical star. The star is step 120 of",
        "the l=1 runbook campaign (`out/campaigns/runbook-l1`), used as the initial guess.",
        "The observables are the Komar mass M and angular momentum J.",
        "",
        "- **L** is the solver's outer radius `rr_inf` = h (N + 2). The boundary conditions are",
        '  imposed at the last grid node, at h (N + 1.5) (column "boundary node").',
        "- **abs(M - M_ref)** is the raw difference from the sweep's reference case (its last row).",
        "  No Richardson extrapolation.",
        f"- **omega-equivalent** is abs(M - M_ref) / (dM/domega), with dM/domega = {DM_DOMEGA} on the",
        "  branch at this omega: the frequency shift that changes M by the same amount.",
        "- **order p** = log2 of the ratio of two consecutive differences (three levels, h halving).",
        "",
        "## Reproduce",
        "",
        "    source /opt/intel/oneapi/setvars.sh && uv run tools/domain_study.py run",
        "    uv run tools/domain_study.py report --doc docs/results/domain-truncation-study.md \\",
        "        --figure docs/results/figures/domain-truncation.png",
        "",
        "Run outputs: `out/studies/domain-truncation/` (not in git).",
        "",
        "## Figure",
        "",
        f"![abs(Delta M) against L and against h]({figure_rel})",
        "",
        "## Tables",
        "",
    ]
    for name in SWEEPS:
        page += lines_by_sweep[name]
    page += [
        "## Numbers side by side",
        "",
        f"- Domain error at the production grid (L = 16 against L = 32, h = 0.125): abs(Delta M) = {domain_l16:.3e} (omega-equivalent {domain_l16 / DM_DOMEGA:.3e}).",
        f"- Resolution error at the production grid (h = 0.125 against h = 0.0625, L = 16): abs(Delta M) = {resolution_h0125:.3e} (omega-equivalent {resolution_h0125 / DM_DOMEGA:.3e}).",
        f"- Ratio domain / resolution at the production grid: {domain_l16 / resolution_h0125:.3g}.",
        f"- Domain error left in an L = 32 reference (L = 32 against L = 64, h = 0.25): abs(Delta M) = {tail_l32:.3e}.",
        f"- Slope abs(dM/dL) near L = 16 (L = 12 and L = 24 runs, h = 0.125): {slope_l16:.3e}. The boundary node of the h = 0.125 and h = 0.0625 runs differs by {node_shift:g}; slope times shift = {slope_l16 * node_shift:.3e}.",
    ]
    if failed:
        page.append(f"- Did not converge: {', '.join(failed)}.")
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
    sub.add_parser("run", help="solve every case not run yet")
    rep = sub.add_parser("report", help="write the CSV, figure and results page")
    rep.add_argument("--doc", type=Path, required=True)
    rep.add_argument("--figure", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "run":
        return run_all()
    return report(args.doc, args.figure)


if __name__ == "__main__":
    sys.exit(main())
