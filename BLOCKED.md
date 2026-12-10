# NR-24 blocked at C2 step 5: release suite fails one absolute field gate

Branch `a09/nr-24-exact-lambda`, stacked on `origin/a09/nr-23-remove-core-v1`
at `a08ed84`. C1 is `68919c7`, C2 is `95297cb`. No PR has been created.
This file is the stop-and-report required by the brief ("C2 has any
failure" / "If the solution or ω assertions fail anywhere: stop") and by
AGENTS.md (a tolerance that seems wrong: stop and ask, do not improvise).

## The failure

Release suite (C2 step 5, `--include-ignored --nocapture`, behind
`nr23-wait-heavy.sh`; log in `out/nr24/suite.log`, not in git):

```
thread 'n64_l1_fixedphi_from_scratch_matches_the_c_oracle' panicked at
  rbs-elliptic/tests/fixedphi_n64_parity.rs:145:9:
log_a_f: absolute deviation 5.357e-14
test result: FAILED. 1 passed; 1 failed
```

The gate at that line is part of `assert_fields_match_oracle`: every
field must have field-relative deviation < 1e-10 **and** absolute
deviation < 5e-14 against the C oracle fixture. For the failing field:

- `log_a_f`: field-rel 2.561e-13 (passes 1e-10 by ~390×),
  max|diff| 5.357e-14 (fails 5e-14 by 7.1%)
- ω: rel diff to the oracle 4.085e-14 (passes its 1e-10 gate)
- Newton converged (iter 10, norm_du 4.057e-13); the other fields pass:
  log_alpha_f 4.458e-14, beta_f 6.835e-16, log_h_f 4.208e-14,
  psi_f 3.591e-16, lambda_f 1.427e-15 (all absolute)
- The companion seeded test in the same binary passes
  (worst abs 4.066e-14, just under the same gate).

Reproduced deterministically: rerunning that single test alone in
release (`--ignored --nocapture --test-threads=1`, log
`out/nr24/fixedphi-n64-rerun.log`) gives byte-identical numbers and the
same panic. It is not a flake and not a parallel-test artefact.

The suite command has no `--no-fail-fast`, so cargo stopped after this
test binary. The remaining release binaries — including
`l1_smoke_n64_parity` in release — were **not** run, so the release
totals are incomplete (not `260 0`). No further heavy run was started
after the failure.

## Why I did not fix it here

Loosening the 5e-14 absolute gate is a tolerance change. The brief
acceptance table only names a 1e-10 field criterion for
`fixedphi_n64`, and neither `nr24-c1.patch` nor `nr24-c2-v2.patch`
touches this gate (release was not run by the coordinator or the
reviewer). Per AGENTS.md and the brief's stop list, the number is the
owner's to choose; I did not edit the test.

Evidence relevant to that choice (not a recommendation of a value):

- The new solution is essentially the NR-23 fixed point: the A0 field
  gate (`nr24-a0-fieldgate.py`, new vs NR-23 `solution.txt`, tol 1e-10)
  passes with worst max|diff| 4.025e-15 (`log_a_f`; others ≤ 1.8e-15).
  Note A0 uses the Krylov example solve, while this test uses
  `FaerSparseLu` with `epsilon = 1e-12`, so this is supporting
  evidence, not a direct measurement for this test.
- 5.357e-14 is at the stopping-scatter level of a solve converged at
  norm_du 4.057e-13 against a C oracle converged at its own tolerance.
  The baseline (NR-23) release suite passed this gate
  (`out/nr23/suite.log`: 258 passed / 0 failed, without `--nocapture`,
  so the baseline absolute value was not recorded).

## Decision needed from the owner

1. **New Q6 (this blocker):** loosen the absolute gate in
   `assert_fields_match_oracle` (test-only re-baseline, like the nnz
   re-baseline in C2), keep it at 5e-14 and investigate the final
   iterate instead, or another course. If loosening, the value is the
   owner's to pick.
2. Q1–Q4 as in the brief §5 (coordinator accepts the brief's
   recommendations as defaults; Q4 gets a follow-up note to add a
   `# Panics` doc to `rule_for_row`).
3. Q5 as amended by the reviewer: new A0/nearfold Newton counts are
   acceptable only if the ω gate, the field gate
   (`nr24-a0-fieldgate.py`) and the `ConvergedC` ending all pass, and
   Newton iterations do not exceed A0 ≤ 12 or nearfold ≤ 6; otherwise
   stop without pushing C2. (Both heavy gates pass here; see below.
   Linear-solve and Krylov counts are recorded only.)

After the decision: apply it, delete this file, rerun the full release
suite behind `nr23-wait-heavy.sh` (expected `260 0`), then push
(normal push, never force) and open the draft PR stacked on
`a09/nr-23-remove-core-v1` per the brief.

## What passed before the blocker

- Before FD (base): λ worst 3.894e-4 (flat), 7.075e-4 (rich).
- C1 python checks: ruff format/check, ty, both generator `--check`s,
  `sympy_check.py` all pass. Generated-file sha256 match the brief
  exactly; only the λ row of `jacobian_physical` changes
  (`grep -c '^-        \['` = 1).
- C1 fmt + clippy `-D warnings` clean. C1 debug suite: exactly the two
  expected failures (`pattern_counts_match_the_c_formula`,
  `fixedphi_jacobian_matches_the_c_dump`), 248 passed.
- C1 FD λ worst: 4.195e-8 flat, 6.568e-6 rich, 8.606e-8 rough (plain
  rows unchanged: 8.415e-7, 9.582e-5, 9.910e-8). Every-order chain
  test passes. Spikes: nearfold clippy exit 0, faer-lu 7 warnings.
- A0 (HEAVY, on C1): converged, same 13 events as baseline
  (RejectB, EnterQnerr, ExitQnerr, RejectA, Accept, Accept,
  EnterQnerr, 5× QnerrAccept, ConvergedC), 11 Newton iterations,
  ω = 0.883256645851848 (rel to C 3.959e-14, gate PASS, ≤ 12),
  field gate PASS (worst 4.025e-15), wall 4.4 s vs 4.2 s baseline,
  `solution.txt` sha256
  `dea12ba006096d9f6b68197972de9c398fe8cc8099507fd7282f9a00af110ba9`
  (baseline `28c661ca…a70a2`). Because the ω printout changed vs the
  §3 baseline (…846 → …848), C2 step 3 was applied: the A0-demo log
  block and ω line in `docs/results/A0-demo.md` are updated (figures
  not regenerated, as the brief allows).
- Nearfold N=128 step 164 (HEAVY, on C1): converged (GATE PASS),
  Newton 4 (baseline 5, bound ≤ 6), linear solves 7 (baseline 11),
  Krylov 143 (baseline 212), ω rel 1.939e-13, interior diff 3.330e-12.
- C2 fmt + clippy clean; C2 debug suite `250 0` (10 ignored).
