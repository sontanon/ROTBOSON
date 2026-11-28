# Learning track progress

Resume from here. The curriculum and format are in `README.md`.

## Status

| # | Module | Lesson | Check questions | Toy | Tour | Done |
|---|---|---|---|---|---|---|
| 1 | Physics, finite differences, order | written | all answered | not started | in lesson | no |
| 2 | Newton | – | – | – | – | no |
| 3 | Mapped grids, compactification | – | – | – | – | no |
| 4 | Folds and continuation | – | – | – | – | no |
| 5 | Linear solvers | – | – | – | – | no |
| 6 | Bordering | – | – | – | – | no |
| 7 | Richardson extrapolation | – | – | – | – | no |

**After module 3:** tell the owner the A1 spec can resume in the main project
session.

## Setup done

- 2026-11-27: `docs/learn/README.md`, this file, and lesson 1 written.
- `ng/learn/` scaffolded as an empty standalone crate (own `[workspace]`,
  pedantic clippy, `/target` ignored), and added to `exclude` in
  `ng/Cargo.toml`. The owner writes everything in `ng/learn/src/` and
  `ng/learn/examples/`.

## Module 1 log

- Lesson: `01-physics-and-finite-differences.md`.
- Check questions: eigenvalue/pin row; counting stars at ω = 0.70 and 0.60 on
  the fold figure; order-4 error at h/2 and the 0.35 tolerance in
  `diff.rs:792`; borrowing two fields at once.
- Answers:
  - Q1 (eigenvalue): correct. ω is an extra unknown; the pin row is the extra
    equation that keeps the system square; fixing both overdetermines it.
    Tutor added: the pin also removes the amplitude-scaling freedom (ψ → cψ),
    which is what would otherwise make the Jacobian singular. Preview of
    module 6.
  - Q2 (fold): counts correct (one star at 0.70 on the branch shown, none at
    0.60). Good instinct that the branch may come back later (spiral; not
    computed for l=1 in this repo). **Misconception corrected:** said "two
    solutions make the problem singular". Two well-separated solutions are
    each fine; singularity comes from the two solutions *merging* at the fold
    (zero eigenvalue along the branch tangent). Also: just below ω_min there
    are zero solutions, not two. Used the scalar model x² = ω − ω_min, whose
    Jacobian 2x = ±2√(ω − ω_min) → 0. Revisit in module 4.
  - Q3 (order): 16x smaller error (~6e-10): correct. Tolerance reason given
    as roundoff: **not the main cause** (errors in that test are ~1e-3, far
    above roundoff). Corrected: higher-order terms C h^p + D h^(p+2) (not yet
    asymptotic), one-sided boundary rows in the "global" max, and the test
    keeps n = 96 fixed so halving h halves the domain (different max|f'''|).
  - Q4 (Rust): recalled the idea of disjoint borrows but not the name.
    Given: `split_at_mut`, `chunks_exact_mut`, and `get_disjoint_mut`
    (stable in Rust 1.86, above the workspace MSRV of 1.85).
  - Owner has opinions on rbs-core keeping C conventions vs idiomatic Rust;
    wants to discuss (feeds the A1 design, module 3).
- Toy: (pending) periodic sin(x) derivative at orders 2 and 4, error table,
  order test, roundoff floor at large n.
- Struggled with: "two solutions" vs "merging solutions" as the cause of
  singularity at a fold.

## Notes for the tutor

- Owner is a returning numerical relativist (~4 years out), roughly
  undergraduate in solver math, learning idiomatic Rust. Do not write the toys;
  give hints on request; review like a PR.
- Modules 1 and 2 may go fast if the answers are solid.
- Commit lessons and toys to the tutoring branch; open a PR only when asked.
