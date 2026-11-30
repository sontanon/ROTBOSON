# Design: core v2 (idiomatic `rbs-core`, one stencil source, any order, mapped grids)

Status: **proposed**. Owner decisions are pending, marked ☐ below.
Theory: `docs/learn/03-high-order-stencils-and-mapped-grids.md`.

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
- The (ρ, z) vs (r, θ) choice stays open (A5 spike). The core must allow both.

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
| D1 | Grid shape | `Grid2d` = two `Axis` values plus `Order`. Each axis has `n_interior`, a `Map`, an inner `Edge` and an outer `Edge`. Ghost count is derived from the order (p/2, or more if a closure needs it). `Grid2d::new -> Result<_, GridError>`; fields private; `debug_assert!` only in hot indexing. | Keep `Grid2d::new(nr, nz, ghost, dr, dz)` and add maps later (we would redesign twice). | ☐ |
| D2 | Map | `enum Map { Uniform { step }, Compactified { scale }, Sinh { scale, width } }`. Metric factors (r, 1/R′, R″/R′³, 1/R′²) precomputed per cell centre at construction. | A `trait CoordinateMap` with generics. More open, but every type gets a generic parameter, and maps are a closed set read from TOML. Enum now; a trait is easy to add later if needed. | ☐ |
| D3 | Order | `enum Order { Two, Four, Six, Eight }` in config. Internally the stencil builder accepts any even order, because the order + 2 regularization terms need order 10 when the order is 8. | `u32` (today); const generic `Grid<const P: usize>` (static, but a generic parameter leaks into every type, and the order would have to be known at compile time). | ☐ |
| D4 | Stencil source | One `Stencils` value per (order, axis): interior centred rows plus outer closure rows, built at runtime by Fornberg in f64. Tests compare it against exact rational tables (orders 2–8, from `docs/learn/03`) and against today's C weights at order 4. Then `diff.rs`' hand-written weights and `stencils.rs` are deleted. | Generate tables with `tools/` (sympy rationals) into checked-in Rust. That means more generated code, and adding a closure means regenerating. | ☐ |
| D5 | Closure policy at the outer edge | Order 4: exactly the C's offsets (parity). Orders 6/8: same pattern (semi-one-sided, then one-sided, at full order), with a `closure_order` knob to drop one order. Decided by convergence tests in PR 3, not up front. | Fix one closure policy now. | ☐ (defer to PR 3 data) |
| D6 | Symmetry edges | Fill ghosts by parity at the axis and the equator, then apply the centred stencil everywhere. Remove the parity-folded rows. | Keep folding (one hand-written row per order × derivative × parity). | ☐ |
| D7 | Jet | Physical jet (u, u_ρ, u_z, u_ρρ, u_zz). No mixed derivative: the PDE does not use u_ρz (the generated kernels have 5 subtypes). Stored as structure of arrays: `Jets` = 6 fields × 5 components × dim, so derivative sweeps vectorize. ρ-derivatives as weighted sums of whole z-rows (contiguous axpy), z-derivatives as `windows` over each row. `diff2rz` is dropped unless something needs it. | Array of structs `[Jet; dim]`: nicer per point, worse sweeps. | ☐ |
| D8 | Kernel interface | Regenerate the sympy kernels to take the **physical** jet and coordinates, instead of the step-scaled dRu = dr·∂_r u with dr, dz baked in. The Jacobian chain becomes ∂F/∂(phys) → map transpose → stencil weights. The change is to the generator (`tools/generate_rust_kernels.py`); `generated/` is never hand-edited. | Keep step-scaled kernels and fake a "local dr" per point (works for the diagonal of the chain rule but not the R″ u_x term). | ☐ |
| D9 | Fields | `enum Field { LogAlpha, Beta, LogH, LogA, Psi, Lambda }` with `Index<Field>` / `IndexMut<Field>` on `FieldSet`; one contiguous buffer kept (Newton and linalg need a flat vector); a disjoint-borrow helper for "read some fields, write others". Per-field `Parity` lives next to the enum, not as call arguments. | Keep `usize` indices. | ☐ |
| D10 | Derivative API | `Derivatives::new(&Grid2d)`, then `jets_into(&self, &FieldSet, &mut Jets)` (allocation-free, used by Newton), plus allocating conveniences for tests and tools, the same `_into` pair as module 1. 1D building blocks (`d1_into(axis, …)`) are public for tests and toys. | Free functions with an order argument (today). | ☐ |
| D11 | Outer boundary condition | `enum OuterCondition { Robin, Decay, Asymptotic }` per field: Robin/Decay for finite uniform domains (C parity), Asymptotic (known value at infinity) for compactified axes. The core only provides the edge and closure; the elliptic crate owns the condition rows. | Decide at A5. | ☐ |
| D12 | Errors | One `GridError` enum with hand-written `Display` + `Error` (as `ng/learn`). | Add `thiserror` (a new dependency for the workspace; standard and small). | ☐ |
| D13 | Precision | f64 only in the core. The fp32 factor work stays in `rbs-linalg`. | Generic over `T: Float`, which is not needed. | ☐ |
| D14 | Newton layer (phase 3) | `trait NonlinearSystem { type Factors: Factored; fn residual_into(..); fn linearize(..) -> Result<Self::Factors, _>; }`. The factorization is a value, so QNERR's frozen Jacobian is explicit. Return F, not −F. The history keeps only what QNERR needs. The driver is a small state machine instead of one 300-line function. Detailed design when phase 3 starts. | Keep `NewtonSystem` with hidden factor state. | ☐ (direction only) |

## PR plan

Each PR goes to a subagent with a brief written from this doc. The owner reviews on GitHub.

| PR | Content | Gate |
|---|---|---|
| 1 | `rbs-core::stencil`: Fornberg, `Order`, `Stencils` (interior + closures), exact-table tests for orders 2–8 and the C order-4 closures | unit tests; clippy; no caller changes |
| 2 | `rbs-core::grid` v2: `Axis`, `Map`, `Edge`, `Grid2d::new -> Result`, metric factors; `Field` enum and `FieldSet` indexing; ghost fill by parity | unit tests (metric factors against analytic R′, R″; parity fill) |
| 3 | `Derivatives` + `Jets`: 2D jets on uniform and mapped grids; convergence tests p ≈ 2, 4, 6, 8 on uniform, compactified and sinh maps; bit-for-bit or 1e-14 agreement with today's `diff*` at order 4 on uniform grids. Closure policy (D5) settled with data. | convergence table in the PR body |
| 4 | Kernels in the physical jet (generator change), and the assembly moved to `Derivatives` for both F and J | **all C parity tests green**; J-vs-FD test green |
| 5 | Delete `diff.rs`, `stencils.rs`, `uf`, the old `Grid2d` | workspace builds, all tests green |
| 6+ | Newton redesign (D14), its own short design note first | `newton_machinery_parity`, fault-injection tests green |

After PR 5, A1 continues on core v2. Order 6/8 and compactification then need no core work, only
A5 experiments and the outer-condition rows (D11).

## Open questions for the owner

1. Approve or amend D1–D13. The ones that matter most are D2 (enum maps), D3 (runtime `Order`), D8 (regenerate kernels) and D12 (thiserror or not).
2. Should the regularization auxiliaries keep order + 2 (so order 10 at order 8), or use the same order? It is easy either way with Fornberg; it changes accuracy only near the axis.
3. Branch strategy: one long-lived `core-v2` branch with stacked PRs, or each PR straight to `master` (possible because old and new code live side by side until PR 5)? I recommend straight to `master`.
