# rbs-core

**Role.** The discretization vocabulary that every other crate uses (design: `../../docs/design/core-v2.md`):

- `stencil`: Fornberg finite-difference weights of any even order, with closure rules at the outer edge (`Order`, `Stencils`);
- `mesh`: the (ρ, z) grid, two axes with coordinate maps (uniform, compactified, sinh), ghost cells at the symmetry edges, and the metric factors (`Grid2d`, `Axis`, `Map`, `Edge`);
- `field`: the six unknowns as an enum and their field-major storage (`Field`, `FieldSet`);
- `derivative`: physical derivatives with the chain rule of the map, and the jets the kernels read (`Derivatives`, `Jets`).

On a uniform order-4 grid the conventions match the C oracle exactly: the `NrTotal = N + 4` sizing with 2 ghost cells, the `IDX(i, j)` index map (`src/tools.h`), the coordinate map `r = dr · (i + 0.5 − ghost)`, the layout `u[k·dim + IDX(i, j)]` and the order-4 stencil weights. `Grid2d::uniform(N + 2, N + 2, dr, dz, Order::Four)` is the grid of a C run with `N` interior points. The field order is u1 = log α, u2 = β, u3 = log h, u4 = log a, u5 = ψ, u6 = λ (`tools/sympy_system.py`).

**Tests** (`cargo test -p rbs-core`) check that:
- the stencil weights equal exact rational tables (orders 2–8) and reproduce the C's order-4 and order-6 closures;
- the derivatives are exact on even polynomials up to the order, and converge at the design order on uniform, compactified and sinh grids;
- ghost cells follow the field parities, input ghosts are never read, and the uniform grid follows the C's index and coordinate conventions;
- invalid grids, stencils and buffers are errors, not panics.

When it was built (NR-20), its order-4 derivatives agreed with the earlier port of the C operators to 1e-13 of max|u|/h^d. That port was removed in NR-23.
