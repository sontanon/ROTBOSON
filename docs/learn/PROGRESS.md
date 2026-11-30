# Learning track progress

Resume from here. The curriculum and format are in `README.md`.

## Status

| # | Module | Lesson | Check questions | Toy | Tour | Done |
|---|---|---|---|---|---|---|
| 1 | Physics, finite differences, order | written | all answered | final (73941e6) | in lesson + discussion | yes, pending owner's read of the final code |
| 2 | Newton | written | Q1-Q3 answered, Q4 pending | paused (resumes on core v2) | in lesson | no |
| 3 | High-order stencils, mapped grids (core v2 theory) | written | asked | none (design doc instead) | in lesson | no |
| 4 | Folds and continuation | – | – | – | – | no |
| 5 | Linear solvers | – | – | – | – | no |
| 6 | Bordering | – | – | – | – | no |
| 7 | Richardson extrapolation | – | – | – | – | no |

**Direction change (2026-11-29):** the owner decided the core is rewritten as
idiomatic Rust *before* A1 continues (goal: idiomatic Rust, not a C port).
Bottom-up: stencils -> grid/maps -> derivatives/jets -> kernels + assembly ->
delete old -> Newton. Design: `docs/design/core-v2.md` (decisions D1-D14 await
the owner). Owner wants control of the design, not hands-on implementation:
subagents implement PRs, owner reviews on GitHub. Main session told (it owns
the plan and Linear re-sequencing). The Bratu toy is paused and will be the
first client of core v2. **After PR 5 of core v2:** A1 resumes in the main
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
- Toy, first review (2026-11-28): `ng/learn/src/fd.rs` + `examples/m01_sin.rs`.
  Works: observed orders 2.000 / 4.000; order-4 floor ~1e-13 at h ~ 1.5e-3,
  order-2 floor at h ~ 1e-5, then slope -1 (eps/h): matches lesson 2.4.
  Good: `DiffOrder` enum, stencil as `&[(i64, f64)]` data, `rem_euclid` wrap,
  `from_function` with a generic `F: Fn(f64) -> f64`, `Option` for the previous
  row in the table. Feedback given: test asserts nothing (step 5 missing);
  grid takes `n` and `dx` independently (inconsistent state possible: take the
  length); `DiffOrder` should derive `Copy` and own its stencil; i64/usize
  casts (use `wrapping_add_signed`, or allow `cast_precision_loss` in
  Cargo.toml as `ng` does); clippy pedantic fails (16 lints); no doc comments;
  mean error vs max error; move the error measurement into the library so
  test and example share it. Asked to interpret the roundoff rows.
- Owner's response (2026-11-28): skips the order test (same content as the
  example: accepted) and doc-comment polish; read the floors correctly
  (order 4 at h ~ 1.5e-3, order 2 at h ~ 1e-5). Wants **discussion over
  paperwork**: adjust the format accordingly (fewer polish tasks, more design
  talk). `ng/learn` lints relaxed to default clippy (no pedantic).
- Discussion topics opened: (1) integer types and casts for stencil offsets;
  (2) panics vs `Result` in constructors; (3) allocate-and-return vs write into
  a caller buffer. Benchmark run for (3), 4th-order periodic d/dx, ns/point,
  same at n = 1e3..1e6: alloc + rem_euclid 3.5; into + rem_euclid 4.5;
  ghosts + `windows(5)` into buffer 0.28; same but allocating 0.31.
  Lesson: the per-access modulo costs ~15x; allocation ~10% (allocator reuses
  the freed block in a loop). These feed the A1 core API.
- Final toy (2026-11-28): the owner asked for a production-quality version of
  the agreed design instead of polishing it themself. Owner's draft kept as
  1941e74; a Sonnet agent wrote 73941e6 from a tutor brief: ghost padding with
  an always-valid invariant (`update_interior` refills ghosts), `DiffOrder`
  owns its weights, const-generic `apply_stencil<W>` over `windows(W)`,
  `diff_into` + allocating `diff`, usize-only indices, `PeriodicGrid::new ->
  Result<_, GridError>` (Display + Error by hand), pedantic lints with
  commented allows, 9 tests (order, vs modulo reference, into == diff,
  chaining, constants, ghosts, errors, wrong-grid panic). diff_into measured
  0.27 / 0.37 ns per point (order 2 / 4) at n = 1e6.
- Review points raised with the owner on the final code: constants give
  ~1e-16/h not exact 0 (the antisymmetric form w_k (f[i+k] - f[i-k]) used by
  `rbs-core/src/diff.rs` is exact and does half the multiplies); a runtime
  enum feeding a const generic needs one `match` arm per W (static
  dispatch); `PartialEq` on a grid with f64 fields is sound only because the
  constructor rejects NaN.
- Struggled with: "two solutions" vs "merging solutions" as the cause of
  singularity at a fold.

## Module 2 log

- Lesson: `02-newton.md` (Newton from Taylor, quadratic convergence and its
  constant C = |F''/2F'|, Bratu with exact solution and fold at
  lambda_c ~ 3.51383, residual vs error-based damping and affine invariance,
  QNERR, the A0 log read line by line, tour of `newton.rs`).
- Tour "what I would change": hidden -F sign in `rhs_into`; History keeps
  4(max+1) full vectors (~650 MB at N = 400); `assemble_residual` allocates
  a Vec per call; stencil order hard-coded to 4 in `assemble_residual`.
- Check questions: e after two steps from 1e-3; is the A0 QNERR tail
  quadratic (it is not: frozen Jacobian); affine invariance under scaling
  the psi row; borrowing `&'a mut S` vs owning vs `dyn`.
- Side question before answering (2026-11-28): why 1 - t/4, and a geometric
  picture of the simplified step and Theta. Explained: Armijo sufficient
  decrease (linear model predicts (1 - t)||F||; c must be in (0, 1); 1e-4 in
  Nocedal-Wright vs 1/4 in Deuflhard); delta_bar as "old-ruler distance to the
  root"; the natural level function ||J_k^-1 F(u)|| ~ ||u - u*|| (spheres) vs
  ||F|| (ellipsoids stretched by J); the bound Theta(t) <= 1 - t + h t^2 / 2
  with h = omega ||delta||, giving t_opt = 1/h, Theta <= 1 - t/2 there, and
  the test's 1 - t/4 as a factor-2 margin; mu' at `newton.rs:702` as the
  estimate 1/h from delta_bar - (1 - t) delta. Interactive 1D arctan widget
  (u_k = 1.5: full step rejected, Theta ~ 1.06, predicted t ~ 0.47). Caveat
  noted: equation scaling cancels, unknown scaling does not. Offered to fold
  this into lesson 3.2 (not done yet).
- Answers (2026-11-29):
  - Q1: correct (1e-6, then 1e-12; F' -> 0 at a fold). Tutor refined: near a
    fold F' is small but nonzero, so C is large and the quadratic region
    (C e < 1) shrinks in proportion to |F'|; exactly at a double root Newton
    is linear with rate 1/2.
  - Q2: correct in substance (not quadratic; the win is not refactoring;
    only valid in the local region). Tutor refined with the numbers:
    e_{k+1}/e_k^2 = 1.0 on the first tail step (it uses a freshly factored J,
    so it is an ordinary Newton step), then 1e3 to 1e7: not quadratic. But
    e_{k+1}/e_k = 0.10, 0.011, 0.061, 0.031, 0.002 trends to zero:
    superlinear, as Broyden-type secant updates are, and better than the
    linear rate of a plain frozen Jacobian (toy experiment b).
  - Q3: correct ((b) and (c) change; (a) and (d) do not). Wording slip
    corrected: the question scales an equation (row of F), not a field
    (unknown). Scaling an unknown would change the components of delta and
    the norm behind Theta: affine invariance covers equations only.
  - Q4: (pending, owner answering with the coding part)
- Toy: (pending) trait + Bratu (Thomas) + generic Newton; experiments a-d.

## Module 3 log

- Lesson: `03-high-order-stencils-and-mapped-grids.md` (Vandermonde/Fornberg
  weights with exact tables for orders 2-8 and their error constants; cost
  table; symmetry edges by ghost fill vs the C's folded weights; one-sided
  closure growth, e.g. order-8 u'' one-sided sum|w| 667 vs 6.5 centred;
  domain-truncation error of the Robin rows; mapped grids, chain rule, maps
  uniform / compactified / sinh; square at infinity vs r-theta; the
  three-ingredient architecture for F and J; gap table for today's code,
  including the step-scaled jet as the deepest C habit).
- Check questions: 4 short ones, asked.
- Design doc: `docs/design/core-v2.md`, accepted 2026-11-29 (PR #45). Owner
  calls: enum maps, runtime `Order` enum, regenerate kernels in the physical
  jet, add `thiserror`, PRs straight to master. Keep the regularization at
  order + 2: a toy measurement shows the 1/r chain has an error constant 10-70x
  that of u_rr at the same order. A follow-up makes the J lambda rows exact.
- Owner's reading comments on lesson 03 (2026-11-29), answered in chat:
  Fornberg at runtime vs tables; mixed derivatives (tensor product = the 2D
  answer; aside added to the lesson); the fixed-N payoff (lesson corrected: LU
  cost scales with the stencil width cubed, and the win grows with the target
  accuracy); ghost fill vs folding (J still folds columns generically); closure
  order vs outer-boundary error (owner's intuition: the Robin truncation
  dominates; measure with a domain sweep at fixed h); compactification as
  exact BCs (owner: one of the biggest wins); (r, theta) and whether a periodic
  axis is needed.
- 2026-11-29: lesson 03 section 3.2 corrected. The compactified map is now
  R = Lx/(1 - x^2), and there is a new teaching point: a map must be odd and
  smooth across a symmetry edge. The mirrored Lx/(1 - x) has a jump in R'' at
  the axis, gives |x|^3 terms in even fields, and capped the order at 2/1 (found
  in NR-20 PR #48). Possible check question: why does Lx/(1 - x^2) pass while
  Lx/(1 - x) fails?

## Notes for the tutor

- Owner is a returning numerical relativist (~4 years out), roughly
  undergraduate in solver math, learning idiomatic Rust. Do not write the toys;
  give hints on request; review like a PR.
- Modules 1 and 2 may go fast if the answers are solid.
- Commit lessons and toys to the tutoring branch; open a PR only when asked.

## Owner's rbs-core critique (2026-11-28): input for the A1 design

The owner read `rbs-core` and wants it made idiomatic, since it is the core
of the project. Points raised, with the tutor's classification:
(a) keep for now, (b) fix any time, (c) decide in the A1 design (module 3).

| Point | Class | Agreed direction |
|---|---|---|
| `Grid2d::new` panics | (c) | `Result<Grid2d, GridError>`, "parse, don't validate": fields stay private, so a constructed grid is valid forever; only the config loader handles the error, with `?`. Keep `debug_assert!` in `idx` (hot path). |
| `uf` cast helper in `grid.rs:7` | (b) | Redundant: `ng/Cargo.toml` already allows `cast_precision_loss`. Delete it. |
| `FieldSet` indexed by bare `usize` | (b) | `enum Field` + `Index<Field>`/`IndexMut<Field>`; a named disjoint-borrow view built with `chunks_exact_mut`. **Keep** the contiguous buffer: Newton and the linear solver need one flat vector (+ ξ). |
| `diff*` free functions with `order: u32`, `Parity`, `out: &mut [f64]` | (c) | An operator value built once (grid + order) instead of five free functions; `enum Order`. The `out` parameter is fine (allocation-free, declared in the signature); maybe add a returning convenience. Parity is always `Even` in production (`assembly.rs:11`). |
| Stencil weights live twice | (c) | `diff.rs` hand-written weights feed the **residual**; `stencils.rs` tables feed the **Jacobian** (`assembly.rs:529`). One source of stencil data for both. Guarded today by `assembly.rs:1383` (J vs finite-difference of F), which documents an O(h⁴) gap from the order+2 regularization terms. |
| Rayon | later | Derivative sweeps are parallel over ρ rows (`par_chunks_mut(nz)`); likely memory-bound, measure first. |

Refactors must keep the C parity tests green; they are the safety net.
Mapped grids (module 3) will reshape the derivative API, so design (c) items
there, not before.
