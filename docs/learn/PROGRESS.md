# Learning track progress

Resume from here. The curriculum and format are in `README.md`.

## Status

| # | Module | Lesson | Check questions | Toy | Tour | Done |
|---|---|---|---|---|---|---|
| 1 | Physics, finite differences, order | written | asked, not answered | not started | in lesson | no |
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
- Answers: (pending)
- Toy: (pending) periodic sin(x) derivative at orders 2 and 4, error table,
  order test, roundoff floor at large n.
- Struggled with: (nothing yet)

## Notes for the tutor

- Owner is a returning numerical relativist (~4 years out), roughly
  undergraduate in solver math, learning idiomatic Rust. Do not write the toys;
  give hints on request; review like a PR.
- Modules 1 and 2 may go fast if the answers are solid.
- Commit lessons and toys to the tutoring branch; open a PR only when asked.
