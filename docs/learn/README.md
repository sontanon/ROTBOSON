# Learning track: solver numerics and Rust, through this repo

This track rebuilds the numerics behind the rotating boson star solver from
undergraduate level. Each module pairs one numerics idea with a tour of the
real Rust code in `ng/` that uses it. You write a small "toy" in Rust to make
the idea concrete, then read the production code with fresh eyes.

The A1 spec (`rbs solve`, the initial-data file format, the mapped-grid
abstraction) waits until module 3 is done, so that you make those design
decisions yourself.

## The modules

| # | Numerics | Your toy | Codebase tour | Rust ideas |
|---|---|---|---|---|
| 1 | The physics (boson star, ω as an eigenvalue, the fold); finite differences; order of accuracy | differentiate sin(x) at orders 2 and 4, measure the error slope | `ng/rbs-core`: `Grid2d`, `FieldSet`, `Stencil`, `Parity` | `Vec` vs `&[f64]` / `&mut [f64]`; `field_mut` and the borrow checker; data-driven stencils; convergence-order tests; generated code that is checked in |
| 2 | Newton for systems: Jacobian, quadratic convergence, damping | Newton on 1D Bratu, −u″ = λeᵘ | `ng/rbs-elliptic/src/newton.rs` | traits (`NewtonSystem`); generics with bounds and lifetimes; `NewtonKind`; config structs with `Default`; `Result` |
| 3 | Mapped grids and compactification (r = x/(1−x)); chain-rule terms; why compactified (ρ, z) gives a square at infinity | Bratu on a stretched grid, then a compactified one | you sketch the A1 grid/stencil abstraction | trait vs enum vs generic; zero-cost abstractions; public API design |
| 4 | Folds and continuation: fixed-λ vs fixed-amplitude (the analogue of fixed-ω vs fixed-φ) | walk the Bratu branch through its fold both ways | `ng/rbs-driver` | enums for state (`StopReason`); serde; pure logic apart from I/O; typed errors |
| 5 | Linear solvers: LU and fill-in, conditioning, GMRES, preconditioning | write GMRES; compare with faer LU at growing N | `ng/rbs-linalg`: `LinearSolver`, `CsrMatrix`, `FaerSparseLu` | trait objects vs generics; `Display` + `Error`; wrapping a dependency behind your own types; rayon |
| 6 | Bordering (the A0.5 finding) | two-field Bratu with a singular block: block Jacobi fails, bordered works | `ng/rbs-linalg/src/block_field.rs`, `ng/spikes/nearfold` | data-carrying enums (`PreconditionerData`); buffer reuse; test helpers; library vs binary crate; workspace `exclude` |
| 7 | Richardson extrapolation and error bars | extrapolate the Bratu fold to h → 0 | `ng/rbs-io` | writer traits; cargo features (`#[cfg(feature = "hdf5")]`); examples vs integration tests |

## How each module works

1. **Read the lesson** `docs/learn/NN-<topic>.md`. It explains the idea
   plainly, ties it to a figure, test or result in this repo, and ends with a
   toy task and 3–4 check questions.
2. **Answer the check questions** in the chat. Short answers are fine. Wrong
   answers are useful: they tell the tutor where to slow down.
3. **Write the toy** in `ng/learn/`. Ask for hints whenever you want them. The
   tutor does not write the toy for you.
4. **Code review.** The tutor reviews your toy like a pull request: numerics
   first, then idiomatic Rust.
5. **Codebase tour.** Read the production code the lesson points to, with
   file:line references. The tour also says what we would change.
6. `PROGRESS.md` records what was covered, your answers, what was hard, and
   what comes next. Any later session can resume from it.

## The toy crate `ng/learn/`

`ng/learn/` is a standalone crate, not a member of the `ng` workspace. It has
its own empty `[workspace]` table and is listed in `exclude` in
`ng/Cargo.toml`, the same way the spikes are. So nothing in it can break the
real build, and it can pick its own dependencies.

Suggested layout (you may change it):

```
ng/learn/
  Cargo.toml
  src/lib.rs          // pub mod fd; pub mod bratu; ... one module per topic
  src/fd.rs           // module 1
  examples/m01_sin.rs // a runnable driver per module: cargo run --example m01_sin
```

Run it from its own directory:

```bash
cd ng/learn && cargo test && cargo run --release --example m01_sin
```

Hold the toys to the same bar as the real code (see `AGENTS.md`): `cargo fmt`,
`cargo clippy -- -D warnings`, doc comments on public items, tests in a
`#[cfg(test)] mod tests` at the bottom of each file.

## Files

- `README.md`: this page.
- `PROGRESS.md`: where we are.
- `01-physics-and-finite-differences.md`, `02-newton.md`, ...: one lesson per
  module, written when the module starts.
