# Plan: Initial Data (Linear project "Initial Data", team NR)

Agreed 2026-11-27. Decision record: `docs/adr/0002-initial-data-scope.md`.

## Goal

A pure-Rust solver for rotating boson star initial data that we are proud to ship on `master`:

- **v1.0** reproduces the paper's fold points (the minimum frequency ω_min on each branch) for l = 1..6, **each with an error bar**.
- **v1.1** improves the numerics (compactified radial coordinate, 6th/8th-order stencils) so the same answers need smaller grids.

Its output file format is the **interface** a future evolution code will read (defined in A1).

## Principles

1. **Physics and numerics results are the gates, not code metrics.** Every milestone ends with a result you can show: a table, a figure, a converged fold.
2. **The C code is the oracle.** It is frozen. Rust results are compared against it until Rust surpasses it.
3. **Precision is configurable per component.** Residuals and convergence tests are always fp64 for fold work; preconditioner factors may be fp32; an all-fp32 mode exists for exploration.
4. **No Python compatibility after A2.** The Rust driver replaces `tools/sweep_driver.py`.
5. **Small, exact issues.** Most issues go to a small local model. See `docs/plan/issue-template.md`.

## Milestones

| Milestone | Goal | Exit check | Demo (what you can look at) |
|---|---|---|---|
| **A0 · Consolidate** | One clean, green `master`. Settle the open Rust PRs, build the C oracle on this machine, remove out-of-scope code, format the workspace. | CI green (build, test, clippy, codegen check); C `ctest` passes locally; no stale PRs. | An l=1 star solved from scratch in Rust (`cargo run --release -p rbs-elliptic --example l1_star`), opened in ParaView, and a figure of the six fields plus φ = ρ^l ψ next to the C oracle's solution of the same problem, with their difference. `docs/results/A0-demo.md`. |
| **A0.5 · Near-fold solver spike** | Does the BlockFieldKrylov solver still work near the fold? Compare three preconditioners. | Table: Krylov iterations against distance to the fold (N=128, 256); one Newton solve converging at the closest state; verdict. | `docs/results/A0.5-near-fold.md` with three figures: the l=1 fold curve (ω against ψ0, and mass against ω) with the test states marked; Krylov iterations against distance to the fold, one line per preconditioner; the smallest Jacobian eigenvalue against ψ0, fixed-ω against fixed-φ (the fixed-ω one goes to zero at the fold). |
| **A0.9 · Core v2** | Rewrite the core as idiomatic Rust before A1 builds on it: mapped grids (room for A5 compactification), stencils of order 2–8 and 2D derivatives, `Result` constructors, a `Field` enum, a derivative-operator object, one stencil source for F and J; the assembly on top; Newton with the factorization as a value. v2 is built next to v1. | The C parity tests and the A0 demo pass on core v2 with v1 deleted; the A0.5 Newton result reproduces. | The design doc in `docs/design/`, and the same A0 demo figure, now produced by core v2. |
| **A1 · Single-solve CLI** | `rbs solve config.toml` writes `solution.h5`, with the C contract. Precision designed in (stencil order and mapped grids come from A0.9). Initial-data format v1 written down. | Matches the C oracle at N=64 and N=128. | `rbs solve` and `rbs plot` on any config; fp64 against fp32-factor runs side by side. |
| **A2 · Continuation to the fold** | Rust driver runs real solves; the Python driver retires. | l=1 down-campaign at N=256 reaches the turning point, matching C. | The l=1 fold curve drawn by the Rust driver, overlaid on the C campaign. |
| **A3 · Scaling and benchmark** | Rayon over blocks and assembly; measure. | Time and memory table, N=128..512, C (fp64, fp32+IR) against Rust (fp64, fp32 factors), at the initial guess and near the fold. | Time and memory against N, log-log, C against Rust. |
| **A4 · Reproduction with error bars → v1.0** | ω_min for l=1..6 with a resolution study (Richardson, check order p≈4) and a domain-size study. | Table of ω_min ± error against paper Table IX.1; figures; tag v1.0. | Fold curves for l=1..6 with error bars; convergence plots. |
| **A5 · Numerics beyond the paper → v1.1** | Compactification (after a ρz-vs-rθ spike), then order 6/8, via the mapped-grid abstraction. | Smaller error bars at smaller N than A4; tag v1.1; C and Python retire to a tag. | Error against N for orders 4, 6, 8, with and without compactification. |

Specs: `docs/specs/<milestone>-*.md`. A0 and A0.5 are written; A0.9 is specified by its design doc in `docs/design/`. The others are written when their milestone is next.

## Parked (not in this project)

- **Multigrid** (per-block, as a drop-in for block LU). Only if we need N > 512.
- **Time evolution, mesh refinement.** A separate future project that consumes the A1 file format.
- **Spectral methods** (as in Kadath/LORENE). Revisit if A4 shows finite differences struggle at the fold.

## Decision log

| Date | Decision |
|---|---|
| 2026-11-27 | Rust, not C, for all new work. The speed win measured so far comes from the algorithm (block-preconditioned Krylov against global sparse LU), not the language. |
| 2026-11-27 | The ω constraint is **not** eliminated exactly (Keller bordering is unstable at the fold, where the fixed-ω Jacobian is singular). Instead the bordered structure may be used inside the preconditioner. Tested in A0.5. |
| 2026-11-27 | Python byte-compatibility of the driver's JSON is dropped once the Rust driver works (A2). |
| 2026-11-27 | Release split: v1.0 = faithful reproduction with error bars, v1.1 = better numerics. |
| 2026-11-27 | Linear: new team NR; old projects ROTBOSON and RBS-NG closed. |
| 2026-11-27 | **A0.5 verdict: GO.** BlockFieldKrylov is the linear solver for A1 and A2, with the bordered block-Jacobi preconditioner (the ψ block factored together with the frequency slot). Plain block Jacobi fails at every converged state because the ψ block is singular there. See `docs/notes/bordered-omega-system.md`. |
| 2026-11-28 | **Core v2 before A1.** Working through the tutoring exercises, the owner found that `rbs-core` and the Newton layer carry C habits: free functions with a `u32` order, panicking constructors, `usize` field indices, stencil weights duplicated between F and J, hidden factor state, an index-based history. They will be rewritten as idiomatic Rust, bottom up, with the C parity tests green throughout (milestone A0.9, NR-19 to NR-23). The mapped-grid and stencil-order abstraction moves there from A1. `rbs-driver` is unchanged. The owner designs and reviews; subagents implement. |
| 2026-12-09 | **Closure policy (D5): full order at the outer edge.** Closures keep accuracy q = p at every order. In the NR-20 closure study (PR #48) the global solution error was identical for q = p and q = p − 2, so there was no reason to drop order. `Derivatives::with_closure_accuracy` stays as a knob, to revisit in A5. |
| 2026-12-09 | **Compactified map is R = Lx/(1 − x²).** The map must be odd and smooth across the symmetry edge. The mirrored Lx/(1 − x) has a jump in R″ at the axis, which capped convergence at order 2 for u_ρ and order 1 for u_ρρ (found in NR-20 PR #48, fixed in #47). |
| 2026-12-09 | **Sequencing: ship sooner.** NR-22 (Newton redesign) moves to after A1 and before A2. It does not block A1, it matters most for continuation, and it gets a full design pass as a showcase of idiomatic Rust. Order of work: NR-21 → NR-23 → NR-24 → A1 → NR-22 → A2. A domain-size study (outer-boundary truncation against resolution) runs in parallel with the C solver, to decide whether compactification should come before order 6/8 in A5. Tutoring becomes just-in-time: PR review guides serve as lessons, and each remaining module runs right before the milestone that needs it. |
| 2026-12-10 | **J λ rows exact; C parity of J relaxed for λ (NR-24).** The Jacobian's λ rows are built from the same order + 2 regularization chain as the residual (the generator holds the auxiliaries fixed and emits `dR/d(aux)`; the assembly adds the chain's exact derivative), so J is the derivative of F in every row. `fixedphi_jacobian_parity` keeps every other row, and the λ-row entries off the log α / log h columns, bitwise-close to the C (1e-13 of the row scale) and checks the λ stencil rows against central differences of F, one parity orbit at a time (1e-9 of the row scale; the old order-p fold was off by 0.36). The pattern grows by (Nz+1)(16(Nr+1) − 46) entries (+7.4 % at N = 64). Ghost columns stay; only the chain's virtual cells (m < 0) fold onto mirror columns; whole-system ghost removal is not done. A0 demo: same 13 events, 11 iterations, ω rel. diff to C 3.959e-14. |

## Owner feedback ledger

Feedback from the tutoring sessions and PR reviews, and where each item landed. Add a row when new feedback comes in; update "Where" when an item lands.

| Feedback | Where |
|---|---|
| Panicking constructors → `Result`, "parse, don't validate" | Core v2 D1, `mesh.rs` (#47) |
| `usize` field indices → `Field` enum with `Index<Field>` | Core v2 D9, `field.rs` (#47) |
| Free `diff*` functions with a `u32` order → a derivative operator built once; runtime `Order` enum | Core v2 D3, D10, `derivative.rs` (#48), `stencil.rs` (#46) |
| Stencil weights duplicated between F and J → one source | Core v2 D4 (#46, #48); J side in NR-21 |
| Per-access modulo is ~15× slower than ghost padding + `windows` (module 1 benchmark) | The z sweep in `derivative.rs` (#48) |
| `debug_assert!` on every "never taken" fallback that avoids `unwrap` | `field.rs` (#47); a standing review rule |
| Discussion over paperwork in tutoring | How tutoring runs |
| `FieldSet` does not hold its grid; equal-`dim` grids pass the length check | Core v2 D9 note: store the shape, later maybe `Arc<Grid2d>` |
| Hidden −F sign, `History` memory (~650 MB at N = 400), 300-line `nleq_err` | NR-22 |
| `assemble_residual` allocates per call and hard-codes order 4 | NR-21 |
| λ rows of J are not the exact derivative of F | NR-24 |
| Rayon over rows and blocks; measure first | A3 |
| Outer-boundary truncation (Robin at r ≈ 16) may dominate the error, not the stencil order | Domain-size study (2026-12-09) |
| Compactification gives exact boundary conditions: possibly the biggest win | A5; the order inside A5 is decided by the domain-size study |
| (r, θ) grid and whether a periodic axis is needed | A5 ρz-vs-rθ spike spec |
| Antisymmetric centred form w_k (f[i+k] − f[i−k]): exact on constants, half the multiplies | Open: small option for NR-21 or later |
