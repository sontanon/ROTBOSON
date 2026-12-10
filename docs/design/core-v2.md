# Design: core v2 (idiomatic `rbs-core`, one stencil source, any order, mapped grids)

Status: **accepted** (owner review, 2026-11-29). D2, D3, D8, D12 and the branch strategy were approved explicitly; the other decisions had no objection. D5 waits for PR 3 data, and D14 is direction only.
Linear: NR-19 (this doc), milestone A0.9 · Core v2. Implementation: NR-20 to NR-23.

Theory: lesson `docs/learn/03-high-order-stencils-and-mapped-grids.md` on the learning-track
branch `claude/learn-tutoring-521b97`. That lesson has the exact stencil tables for orders 2–8, the
closure growth numbers quoted here, and the chain rule for mapped grids.

## Why

`rbs-core` and the assembly are a faithful port of the C, and they inherit its habits:

- uniform grids only, with the step baked into the physics kernels;
- orders hard-coded as `match order { 2, 4, 6 }`, with hand-written parity-folded rows;
- two independent copies of the stencil weights, one for F (`diff.rs`) and one for J (`stencils.rs`);
- panicking constructors and fields indexed by bare `usize`.

The goal of the project is an idiomatic Rust solver, not a port. Order 6/8 and compactification
(v1.1) should be configuration of the core, not a rewrite of it. So the core is redesigned now,
bottom-up, before A1 continues.

## Non-goals

- `rbs-driver` keeps its design.
- `rbs-linalg` changes only where a new seam forces it.
- No change to the physics (the system in `tools/sympy_system.py`), only to how its kernels receive derivatives.
- The (ρ, z) vs (r, θ) choice stays open (A5 spike). Core v2 offers **separable per-axis maps** ρ = R(x), z = Z(y). An (r, θ) grid is not such a map of (ρ, z): it would be a system re-derived in sympy, with its own two axes. The core supports it as "a different pair of axes and a different generated kernel", not as a new `Map`.

## Invariant for every PR

The C parity tests stay green: `fixedphi_n64_parity`, `fixedphi_jacobian_parity`, and
`l1_smoke_n64_parity` (gates at 1e-10 relative), plus the J-vs-FD test in `assembly.rs`.
New code lands alongside the old code, and callers move over one at a time. The old modules are deleted only when
nothing uses them.

## Architecture

```
            ┌──────────────┐   ┌──────────────┐
 config ──► │ Axis (ρ), (z)│   │ Order        │
            │ n, Map, Edges│   │ 2 | 4 | 6 | 8│
            └──────┬───────┘   └──────┬───────┘
                   └──── Grid2d ──────┘            (Result constructor; valid forever)
                            │
                  Derivatives::new(&grid)          (Fornberg tables + metric factors, once)
                            │
   FieldSet ──fill ghosts──►│──stencils on uniform x──► computational jet ──map──► physical jet
                            │                                                       │
                            │                 generated pointwise kernel ◄──────────┘
                            │                       │              │
                            │                 residual F     ∂F/∂(physical jet)
                            │                                      │ (transpose of the map, then the same stencil weights)
                            └──────────────────────────────────────► Jacobian values
```

There is one stencil table and one set of metric factors, and both F and J use them.

## Decisions

| # | Topic | Recommendation | Alternatives | Owner |
|---|---|---|---|---|
| D1 | Grid shape | `Grid2d` = two `Axis` values plus `Order`. Each axis has `n_interior`, a `Map`, an inner `Edge` and an outer `Edge`. Ghost count is p/2 (2 at order 4, as in the C). Wider stencils (the order + 2 regularization terms) read mirror values by parity instead of adding ghost cells, so the index layout never depends on them. `Grid2d::new -> Result<_, GridError>`; fields private; `debug_assert!` only in hot indexing. | Keep `Grid2d::new(nr, nz, ghost, dr, dz)` and add maps later (we would redesign twice). | ✅ (no objection) |
| D2 | Map | `enum Map { Uniform { step }, Compactified { scale }, Sinh { scale, width } }`. Compactified is R = Lx/(1 − x²), not Lx/(1 − x): the map must be odd **and smooth** across the symmetry edge, or even fields lose order there (Lx/(1 − x) mirrored by |x| has a jump in R″ at the axis, which capped every order at 2 for u_ρ and 1 for u_ρρ in the PR 3 measurement; owner, 2026-11-30). Metric factors (r, 1/R′, R″/R′³, 1/R′²) precomputed per cell centre at construction. | A `trait CoordinateMap` with generics. More open, but every type gets a generic parameter, and maps are a closed set read from TOML. Enum now; a trait is easy to add later if needed. | ✅ |
| D3 | Order | `enum Order { Two, Four, Six, Eight }` in config. Internally the stencil builder accepts any even order, because the order + 2 regularization terms need order 10 when the order is 8. | `u32` (today); const generic `Grid<const P: usize>`. Its gain is fixed-size `[f64; 2P+1]` weights and unrolled loops, but stencil sweeps are not the cost (kernels and the sparse LU are), the parameter leaks into every type, and a TOML order needs a runtime `match` to pick the instantiation anyway. `N = 2P + 1` also needs the unstable `generic_const_exprs`. | ✅ |
| D4 | Stencil source | One `Stencils` value per (order, axis): interior centred rows plus outer closure rows, built at runtime by Fornberg in f64. Tests compare it against exact rational tables (orders 2–8, from `docs/learn/03`) and against today's C weights at order 4. Then `diff.rs`' hand-written weights and `stencils.rs` are deleted. | Generate tables with `tools/` (sympy rationals) into checked-in Rust. That means more generated code, and adding a closure means regenerating. | ✅ (no objection) |
| D5 | Closure policy at the outer edge | Order 4: exactly the C's offsets (parity). Orders 6/8: same pattern (semi-one-sided, then one-sided, at full order), with a `closure_order` knob to drop one order. Decided by convergence tests in PR 3, not up front. | Fix one closure policy now. | deferred to PR 3 data |
| D6 | Symmetry edges | Fill ghosts by parity at the axis and the equator, then apply the centred stencil everywhere. Remove the parity-folded rows. The Jacobian still folds, but generically: a stencil weight that lands on a ghost is added (times the parity) to the column of its mirror unknown, in one loop. | Keep folding (one hand-written row per order × derivative × parity). | ✅ (no objection) |
| D7 | Jet | Physical jet. Today it is (u, u_ρ, u_z, u_ρρ, u_zz): the (ρ, z) system has no mixed derivative, and with separable maps none appears. The **component list comes from the generator's spec** (emitted next to the kernels), not a hard-coded 5, so a re-derived system (for example (r, θ)) can ask for other components, including a mixed one. Stored as structure of arrays: `Jets` = 6 fields × 5 components × dim, so derivative sweeps vectorize. ρ-derivatives as weighted sums of whole z-rows (contiguous axpy), z-derivatives as `windows` over each row. `diff2rz` is dropped unless something needs it. | Array of structs `[Jet; dim]`: nicer per point, worse sweeps. | ✅ (no objection) |
| D8 | Kernel interface | Regenerate the sympy kernels to take the **physical** jet and coordinates, instead of the step-scaled dRu = dr·∂_r u with dr, dz baked in. The Jacobian chain becomes ∂F/∂(phys) → map transpose → stencil weights. The change is to the generator (`tools/generate_rust_kernels.py`); `generated/` is never hand-edited. **Row scaling:** today every residual row is f = dr·dz·R (`tools/sympy_system.py:237`, `dr2*dzodr`), then ×(−1). Physical-jet kernels return R, so the rows must get an explicit scale: the **local cell area** (R′h_x)(Z′h_y). On a uniform grid this is exactly dr·dz, so the rows, the FGMRES relative tolerance, the block-Jacobi blocks and the NLEQ-ERR monitors are unchanged, and the exact-event-sequence guard stays meaningful. On a mapped grid it keeps the leading u_xx, u_yy coefficients O(1) where cells are near square. LU-backed Newton is invariant under row scaling anyway; the Krylov path is not. | Keep step-scaled kernels and fake a "local dr" per point (works for the diagonal of the chain rule but not the R″ u_x term). Scale rows by computational h_x·h_y only (O(1) in x-space, but not equal to dr·dz on uniform grids with dr ≠ 1, so the guards would move). | ✅ |
| D9 | Fields | `enum Field { LogAlpha, Beta, LogH, LogA, Psi, Lambda }` with `Index<Field>` / `IndexMut<Field>` on `FieldSet`; one contiguous buffer kept (Newton and linalg need a flat vector); a disjoint-borrow helper for "read some fields, write others". Per-field `Parity` lives next to the enum, not as call arguments. `FieldSet` does not hold its grid: the grid is passed alongside. If that becomes friction, first store the shape (nr_total, nz_total) instead of only `dim` and check it (today two grids with equal `dim` but different shapes pass the length check), and later consider `Arc<Grid2d>` (cheap clones, `Arc::ptr_eq` for the same-grid check). | Keep `usize` indices. | ✅ (no objection) |
| D10 | Derivative API | `Derivatives::new(&Grid2d)`, then `jets_into(&self, &FieldSet, &mut Jets)` (allocation-free, used by Newton), plus allocating conveniences for tests and tools, the same `_into` pair as module 1. 1D building blocks (`d1_into(axis, …)`) are public for tests and toys. | Free functions with an order argument (today). | ✅ (no objection) |
| D11 | Outer boundary condition | `enum OuterCondition { Robin, Decay, Asymptotic }` per field: Robin/Decay for finite uniform domains (C parity), Asymptotic (known value at infinity) for compactified axes. The core only provides the edge and closure; the elliptic crate owns the condition rows. **A5 risk:** on a compactified axis the last cell centres sit at r ~ LN. The kernels contain 1/r, r² and r²m²φ² terms, so evaluating them there can give inf·0 = NaN. Mitigations to test in A5: precompute 1/R′ (not R′), as D2 does; let the outer rows use the asymptotic condition instead of the interior kernel; and if needed generate a large-r form of the kernel. | Decide at A5. | ✅ (no objection) |
| D12 | Errors | One `GridError` enum per crate, derived with **`thiserror`** (`#[derive(Debug, thiserror::Error)]`, `#[error("...")]` per variant). The owner approved the new workspace dependency (2026-11-29): it is standard, small, and leaves no trace in the public API. Add it once in `[workspace.dependencies]`. | Hand-written `Display` + `Error` (as `ng/learn`). | ✅ |
| D13 | Precision | f64 only in the core. The fp32 factor work stays in `rbs-linalg`. | Generic over `T: Float`, which is not needed. | ✅ (no objection) |
| D14 | Newton layer (phase 3) | `trait NonlinearSystem { type Factors: Factored; fn residual_into(..); fn linearize(..) -> Result<Self::Factors, _>; }`. The factorization is a value, so QNERR's frozen Jacobian is explicit. Return F, not −F. The history keeps only what QNERR needs. The driver is a small state machine instead of one 300-line function. Detailed design when NR-22 starts. | Keep `NewtonSystem` with hidden factor state. | ✅ (direction only) |

## PR plan

Each PR goes to a subagent with a brief written from this doc. The owner reviews on GitHub. NR-20
is split into three PRs, because each one is a pure addition that can be reviewed on its own.

| PR | Issue | Content | New tests in the PR |
|---|---|---|---|
| 1 | NR-20 | `rbs-core::stencil`: Fornberg, `Order`, `Stencils` (interior and closures) | exact rational tables for orders 2–8; the C order-4 closures (3, 10, −18, 6, −1)/12 and (25, −48, 36, −16, 3)/12 reproduced |
| 2 | NR-20 | grid v2: `Axis`, `Map`, `Edge`, `Grid2d::new -> Result`, metric factors; `Field` enum and `FieldSet` indexing; ghost fill by parity | metric factors against analytic R′, R″; parity fill; constructor errors |
| 3 | NR-20 | `Derivatives` + `Jets` on uniform and mapped grids. Closure policy (D5) settled with data. | convergence p ≈ 2, 4, 6, 8 on uniform, compactified and sinh maps (table in the PR body); agreement with v1 `diff1r/1z/2r/2z` at order 4 on a uniform grid to 1e-14 relative |
| 4 | NR-21 | kernels in the physical jet (generator change); assembly moved to `Derivatives` for F and J | none new: the parity guards below are the test |
| 5 | NR-22 | Newton redesign (D14), short design note first | unit tests of the new driver pieces |
| 6 | NR-23 | delete v1 (`diff.rs`, `stencils.rs`, `uf`, old `Grid2d`); linalg only if a seam forces it; BorderedBlockJacobi as the fixed-φ default; architecture doc | none new |

After PR 6, A1 continues on core v2. Order 6/8 and compactification then need no core work, only
A5 experiments and the outer-condition rows (D11).

## Parity guards per step

"Green" means: unchanged test code, unchanged tolerances, and passing with
`cargo test --workspace --release -- --include-ignored` (from `ng/`).

| Guard | What it checks | Tolerance today | PR 1–3 | PR 4 (NR-21) | PR 5 (NR-22) | PR 6 (NR-23) |
|---|---|---|---|---|---|---|
| `rbs-elliptic/tests/fixedphi_jacobian_parity.rs` | Jacobian values against the C oracle | as in the test | green (untouched code) | **must stay green**: the main check of the F/J chain | green | green |
| `rbs-elliptic/tests/l1_smoke_n64_parity.rs` | the CI smoke solve against the C | as in the test | green | **must stay green** | **must stay green** | green |
| `rbs-elliptic/tests/fixedphi_n64_parity.rs` (2 tests) | fixed-φ N=64 solution and ω against the C fixture | fields 1e-10 relative, ω 1e-10 relative, residual rms < 1e-14 | green | **must stay green** | **must stay green** | green |
| J-vs-FD test in `rbs-elliptic/src/assembly.rs` (`jacobian_is_the_residual_derivative_on_symmetric_states` and its siblings) | J is the derivative of F | as in the test | green | **must stay green**. The documented O(h⁴) regularization gap may shrink, but must not grow | green | green |
| `rbs-elliptic/src/kernel_parity.rs` | generated kernels against SymPy-evaluated reference values (`tests/fixtures/kernel_parity.txt`) | as in the test | green | **must stay green** after regeneration, with the fixture regenerated from the physical-jet SymPy expressions (same few-ULP tolerance), plus a check that the uniform-grid physical-jet kernel times dr·dz equals the old step-scaled kernel | green | green |
| `rbs-elliptic/tests/newton_machinery_parity.rs` (5 tests) | the NLEQ-ERR / QNERR path against the oracle (event sequence, λ, Θ) | as in the test | green | green | **must stay green**: the main Newton guard | green |
| `rbs-elliptic/tests/newton_fault_injection.rs` (2 tests) | failure statuses and the `Err` vs status split | as in the test | green | green | **must stay green** | green |
| `newton.rs` unit tests, including `row_scaling_is_affine_invariant` | Newton machinery on `DenseSystem` | as in the test | green | green | ported to the new trait, assertions unchanged | green |
| A0 demo: `cargo run --release -p rbs-elliptic --example l1_star` | end-to-end l=1, N=64 | numbers from `docs/results/A0-demo.md` | – | **same event sequence** (RejectB, EnterQnerr, ExitQnerr, RejectA, Accept, Accept, EnterQnerr, 5× QnerrAccept, ConvergedC), **11 Newton iterations**, ω = 0.883256645852585 with relative difference to the C ω (0.883256645851883) ≤ 1e-12 | same as PR 4 | same as PR 4 |
| A0.5 newton experiment: `ng/spikes/nearfold` (`nearfold-spike newton --preconditioner bordered`, command in `docs/results/A0.5-near-fold.md`) | Newton near the fold with the bordered preconditioner | the `## newton` table of `docs/results/A0.5-near-fold.md` | – | **PR 4 ports the spike** to the new assembly API (it calls `assemble_residual`, `assemble_jacobian`, `Workspace` and the v1 `Grid2d`, which PR 4 changes). Then: N=128, step 164: converged, **5 Newton iterations**, ω relative difference to ω_c ≤ 1e-10, interior max relative field difference ≤ 1e-10 | same, plus N=256, step 166 (4 iterations): one heavy run, started alone | already ported in PR 4; check that it still builds and that the N=128 run still passes |

Reading the table:

- **PRs 1–3 add code and change no caller**, so every existing guard passes trivially. Their own new tests are what matter.
- **PR 4 is the risky step**, because it changes the kernels and the assembly. All the F/J guards and the A0 numbers apply to it.
- **PR 5 changes only Newton**, so the Newton guards and the two end-to-end runs apply to it.
- **NR-24 (after PR 6)** makes the λ rows of J exact (resolved question 2). It re-baselines two
  guards on purpose: `fixedphi_jacobian_parity` compares every non-λ row with the C as before, and
  the λ-row entries off the log α / log h columns too; it checks the λ stencil rows against
  central differences of F instead, and the J-vs-FD tests drop
  the λ-row slack (1e-2) to the plain-row tolerances. The C-count `nnz` checks gain the chain's
  extra columns (`nnz_regularization_chain_4th`).

## Resolved questions (owner, 2026-11-29)

1. **D1–D14:** accepted, as marked in the table. D12 changed to `thiserror`.
2. **Regularization order: keep order + 2.** The history does not say why it was chosen
   (commit `2a607d7`, 2020-10-21, the same day `diff1r` got its order-6 weights). A toy
   measurement explains it. The chain (1/r)∂_r(∂_r u / r) still converges at order p, because parity
   makes both divisions by r harmless. But composing two first-derivative stencils with 1/r in
   between gives an error constant 10–70× that of the PDE's own u_rr term at the same order. One
   test profile, u = e^{−r²}(1 + 0.3r²), r < 2.5, max error:

   | h | chain at p=4 | chain at p=6 | u_rr at p=4 | chain at p=8 | chain at p=10 | u_rr at p=8 |
   |---|---|---|---|---|---|---|
   | 0.25 | 1.3e-2 | 7.2e-3 | 1.6e-3 | 2.9e-3 | 1.1e-3 | 4.4e-5 |
   | 0.125 | 1.2e-3 | 1.6e-4 | 1.1e-4 | 1.8e-5 | 2.1e-6 | 2.6e-7 |
   | 0.0625 | 7.9e-5 | 2.8e-6 | 7.0e-6 | 8.0e-8 | 2.4e-9 | 1.1e-9 |

   At order + 2, the chain's error drops to the level of the main truncation error. Order 10 at
   order 8 is cheap: four extra first-derivative sweeps with 11-point stencils, no extra ghost cells (mirror values are read by parity),
   and order-10 closures only for these auxiliaries. So it is not overkill. The real problem is
   elsewhere. Today **J folds the chain at order p while F uses p + 2**, so the λ rows of J are not
   the exact derivative of F (the documented O(h⁴) gap in the J-vs-FD test). That breaks this doc's
   invariant. PR 4 keeps the C behaviour so that `fixedphi_jacobian_parity` and the A0 event
   sequence stay comparable. A follow-up after PR 6 makes the λ rows exact (J built from the same
   p + 2 stencils) and re-baselines those two guards. It is a separate commit, so any change in
   Newton behaviour can be traced to it.
3. **Branch strategy:** each PR goes straight to `master`.
