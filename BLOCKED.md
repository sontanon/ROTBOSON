# BLOCKED — NR-21 PR 4c (Jacobian assembly onto core v2): entrywise tolerance

Branch: `a09/nr-21-jacobian-v2` (from `origin/master` f24711c, worktree `.claude/worktrees/nr21-4c`).
Implemented per the completed brief (`out/salvaged-2026-12-09/nr21-brief-complete.md` §2/4c)
in `ng/rbs-elliptic/src/assembly.rs` only. **Stopped per AGENTS.md** ("a number seems wrong →
stop and ask"; brief §2/4c "Stop if: … entrywise >1e-13") — no tolerance was tuned.

## What is implemented (all §2/4c items verified in place)

- `JacobianPattern::new(&Grid2dV2, …) -> Result` (Err `UnsupportedOrder` for order ≠ 4) and the
  facade `JacobianPattern::build(&Grid2d, …)` share one internal `build_pattern(nr_total,
  nz_total, ghost, first, second, params)` — the facade builds from totals + `Stencils` only,
  **no v2 `Grid2d` is constructed** (`pattern_counts_match_the_c_formula`, N=4 ⇒ 6 cells, passes).
- Pattern from `Stencils::for_order(First/Second, Four)`: BTreeMap over `(di, dj)` offsets with
  physical weights `[value, d_rho, d_z, d_rho_rho, d_zz]`; membership `JACOBIAN_STRUCTURE[row][5g+k]
  && w[k] != 0.0`. **Emit-equality gate passes**: new emits == old table emits `(g, di, dj)` for all
  4 classes × 6 rows, weights ≤ 4 ULP (test `stencil_emits_match_the_v1_tables`) — this also
  re-verifies the order-4 centre-zero assumption. Ghost columns and Sym rows kept exactly as the
  C emits them (owner decision 2026-12-09); pattern `ia`/`ja`/nnz vs C pass.
- Beyond-ghost fold helper `column_index(m, ghost, parity)`: identity for `m >= 0`, mirror
  `2g−1−m` × parity sign only for virtual `m < 0`, merged by addition in `merged_emits`
  (BTreeMap by column). Unit-tested directly (brief cases) and with an order-6 stencil on a
  ghost-2 row reaching `m = −1` (offset −3 folds and merges with offset +2).
- Values via `jacobian_physical` with the analytic order-`p` λ chain intact (λ rows stay C-like;
  exactness is NR-24 — the FD tests pass with unchanged tolerances, gap did not grow).
  Multiplication order exactly as brief §2/4c: per-point scaled partials
  `D0 = area·P0`, `D1 = a_r·(P1·ι_r − P3·κ_r)`, `D3 = a_rr·(P3·ι²_r)` (z likewise),
  scatter `Σ_k w[k]·Dk` in k-order skipping `w[k] == 0`, ω column `(area · dw/dξ)·P30` scaled
  exactly once; **J has no `DRIVER_RESCALE`, F does**. `Assembler::jacobian_values_into` /
  `jacobian` added; facade `assemble_jacobian[_values]` routed through them.
- Boundary-row weights sourced from `Stencils` first-derivative rules at accuracy 4
  (`interior()`, `outer(0)`, `outer(1)`; centre merges = offset-0 weights), offset structure and
  every arithmetic expression preserved; `ri`/`zi` computed as `i + 0.5 − ghost` directly.
- Deletions (non-test code, verified by grep): `JAC_NZ`, `KernelKind` (entire enum — zero uses
  outside assembly.rs), `KernelEmits`/`pt_has_entry`, `step_scale`, `Workspace::recompute` and
  the derivative buffers/accessors, `D1_4/S1_4/SO1_4`, v1 `diff`/`stencils` imports and
  `jacobian_subtypes`/`JacobianPoint` imports. Facade `Workspace` keeps only the v2 `Assembler`
  + copied fields. Old values live only in the `#[cfg(test)] mod reference_v1` copy
  (recompute over `rbs_core::diff`, table emits, `JAC_NZ` copy, `step_scale_ref`, old scatter,
  old boundary values) driving the entrywise residual/Jacobian tests. `src/`,
  `ng/rbs-elliptic/src/generated/`, `ng/rbs-elliptic/tests/`, `src/newton.rs`: diffs empty.

## The blocker: two entries at 1.10–1.14e-13 against a 1e-13 gate

Full workspace suite (`cargo test --workspace --release --no-fail-fast -- --include-ignored`):
**281 passed, 2 failed** (283 total = 279 baseline + 4 new tests). The two failures are the
same entry class, both λ rows, source field LogH, ρ-offset +1, first interior row `i = 2`:

1. New test `assembly::tests::jacobian_v2_matches_v1_entrywise` (totals-12 rich):
   worst λ ratio **1.137e-13** at row 752 (field 5, i=2, j=8, entry 15038), gate 1e-13.
2. Pre-existing guard `fixedphi_jacobian_parity` (unchanged code/tolerance): **1 entry beyond
   1e-13**, worst ratio **1.100e-13** at entry 9250 — row 522 (field 5, i=2, j=2), col 232
   (src field 2, offset (+1, 0)); C value 1.55083171706252188, Rust 1.55083171706269241
   (diff 1.70e-13). Pattern `ia`/`ja`/nnz equality vs C passes; only this one value is over.

### Diagnostic (brief §3 recipe, temporary in-test harness, removed afterwards)

For failure (1) (`ref = 7.25889054552339985e-2`):

- Terms: k=1 `−174.591981295645724`, k=3 `+174.664570201100958` — the entry 0.0726 is a
  cancellation of ±174 terms (amplification ≈2400×). Same structure for failure (2).
- Jets vs v1 `diff`: **zero** — physical kernel at v1-diff jets and at v2 jets give bit-identical
  scaled partials at this point (`D_new − D_b = 0` for k=1, k=3).
- Kernel vs `jacobian_subtypes` (same inputs): k=1 scaled partial differs by **+1.137e-13**
  absolute on −261.888 (relative 4.3e-16 ≈ 2 ULP) — pure monomial-association difference
  between the shipped physical kernel and the step-scaled kernel; k=3 identical.
- Emit weights vs `STENCIL_4TH_*`: k=1 bit-identical; k=3 differs 1 ULP (2.22e-16 →
  term diff +2.84e-14). Gate (≤4 ULP everywhere) passes.
- Multiplication grouping: grids are pow2 (`dr=dz=0.25`), `ι=1, κ=0, ι²=1` exactly, so every
  grouping of the brief's `D_k` formula coincides bit-for-bit; the drift is in the kernel
  values and the Fornberg weights themselves, which the brief mandates. No brief-compliant
  regrouping changes either.

So the mandated combination — physical kernel (4a) + Fornberg `Stencils` weights + brief
`D_k` grouping — misses the 1e-13 gate by ~10–14% on these cancelling λ entries, in both
the new entrywise test and the unchanged C guard. Fixing it means changing a number the
brief/AGENTS.md reserve for the owner (e.g. re-baselining the guard tolerance to ~2e-13,
or re-baselining a single-entry allowance), so I stopped instead of tuning.

### Everything else passes (evidence)

- `cargo fmt --all -- --check` clean; `cargo clippy --workspace --all-targets -- -D warnings` clean.
- `fixedphi_n64_parity` (2) and `l1_smoke_n64_parity` (1) pass at their 1e-10 tolerances.
- In-file FD tests pass with unchanged tolerances (λ gap did not grow);
  emit gate, fold tests, residual entrywise all pass.
- A0 demo (`cargo run --release -p rbs-elliptic --example l1_star -- ../out/demo/nr21c`):
  events exactly RejectB, EnterQnerr, ExitQnerr, RejectA, Accept, Accept, EnterQnerr,
  QnerrAccept×5, ConvergedC; **11 iterations**; ω = 0.883256645852303, relative diff to C
  0.883256645851883 is **4.8e-13 ≤ 1e-12**.
- Nearfold (run alone, N=128 step 164, bordered): **converged, 5 iterations**,
  ω = 0.6470796299556756 vs C 0.6470796299558079 (rel. diff ≈2.0e-13 ≤ 1e-10),
  interior max rel. diff **3.399e-12 ≤ 1e-10** (4b baseline 3.355e-12).

## Decision needed from the owner

One of: (a) re-baseline `fixedphi_jacobian_parity` tolerance 1e-13 → e.g. 2e-13 (and the new
entrywise test likewise), recording the cancellation analysis above; (b) keep 1e-13 and
accept a targeted allowance for the λ/LogH first-row entries; (c) direct a different
computation for those entries (would deviate from the brief's one-stencil/physical-kernel
design). Until then this branch is not PR-ready: the suite is red on exactly the two
entries above.
