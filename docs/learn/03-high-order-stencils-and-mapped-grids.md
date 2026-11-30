# Module 3: High-order stencils and mapped grids

This module is the theory behind the core v2 redesign (`docs/design/core-v2.md`):

- **Part 1:** where stencil weights come from at any order, and what higher order costs.
- **Part 2:** the boundaries: the axis, the equator, and the outer edge.
- **Part 3:** mapped grids and compactification.
- **Part 4:** why these ideas together give one architecture, and how far today's `rbs-core` is from it.

All the weights and error constants below were computed exactly, with rational arithmetic, from the
Taylor conditions in 1.1.

---

## Part 1. Stencil weights at any order

### 1.1 One linear system gives every stencil

Pick a set of offsets s₀, …, s_{n−1} (in grid steps) and ask for weights w_k such that

    h^d · u⁽ᵈ⁾(x)  ≈  Σ_k w_k u(x + s_k h).

Expand each u(x + s_k h) in a Taylor series and match the powers of h. The sum reproduces
the d-th derivative exactly for every polynomial of degree < n if

    Σ_k w_k s_k^m / m!  =  δ_{m,d}        for m = 0, 1, …, n − 1.

This is an n × n Vandermonde system. For any offsets you choose, it has a unique solution. That one fact covers the whole module:

- **Centred interior stencil:** the offsets −p/2 … p/2.
- **One-sided closure:** the offsets 0, −1, …, −(n−1).
- **Semi-one-sided closure:** the C uses +1, 0, −1, −2, −3 at order 4.
- **Non-integer offsets:** these work too, but we will not need them (see Part 3).

**Fornberg's algorithm** solves the same system with a recursion that is numerically stable and
gives all derivative orders at once. It is what `tools/generate_kernels.py` used, and what
`tests/fornberg.c` checks. The Vandermonde form is easier to understand, and Fornberg is better to
implement.

**The error constant.** The first moment that is *not* matched, m = n, gives the leading error:

    D_h u − u⁽ᵈ⁾  =  h^{n−d} · [ Σ_k w_k s_k^n / n! ] · u⁽ⁿ⁾ + …

So n points give order p = n − d in general. There is one bonus: for an **even** derivative
(d = 2) on a **symmetric** stencil, the next moment is odd and cancels by symmetry, so you gain one
order. The 5-point centred u″ is order 4, not 3. A one-sided stencil has no symmetry, so its
second derivative needs p + 2 points for order p.

### 1.2 The centred family, orders 2 to 8

First derivative (multiply the sum by 1/h):

| order | weights at offsets −p/2 … p/2 | leading error |
|---|---|---|
| 2 | −1/2, 0, 1/2 | +h²/6 · u‴ |
| 4 | 1/12, −2/3, 0, 2/3, −1/12 | −h⁴/30 · u⁽⁵⁾ |
| 6 | −1/60, 3/20, −3/4, 0, 3/4, −3/20, 1/60 | +h⁶/140 · u⁽⁷⁾ |
| 8 | 1/280, −4/105, 1/5, −4/5, 0, 4/5, −1/5, 4/105, −1/280 | −h⁸/630 · u⁽⁹⁾ |

Second derivative (multiply the sum by 1/h²):

| order | weights at offsets −p/2 … p/2 | leading error |
|---|---|---|
| 2 | 1, −2, 1 | +h²/12 · u⁽⁴⁾ |
| 4 | −1/12, 4/3, −5/2, 4/3, −1/12 | −h⁴/90 · u⁽⁶⁾ |
| 6 | 1/90, −3/20, 3/2, −49/18, 3/2, −3/20, 1/90 | +h⁶/560 · u⁽⁸⁾ |
| 8 | −1/560, 8/315, −1/5, 8/5, −205/72, 8/5, −1/5, 8/315, −1/560 | −h⁸/3150 · u⁽¹⁰⁾ |

Three things to notice:

- **The half-width is p/2 for both derivatives.** So order p needs p/2 ghost layers, and the
  first-derivative and second-derivative stencils share their points. In 2D with no mixed derivative, the stencil is a "cross" of 2p + 1 points: 9 at order 4, 13 at order 6, 17 at
  order 8. That is also the number of nonzeros per field block in a Jacobian row.

  *Aside: mixed derivatives.* ∂²u/∂x∂y needs off-axis points, so the cross is not enough. On a
  tensor grid, the 2D Taylor system for ∂x∂y on the (p+1)×(p+1) box has exactly the outer product
  w_x ⊗ w_y as its solution. So "apply d/dx to the d/dy stencil" is not a shortcut: it *is* the
  multivariate answer, and it is order p. The same holds at boundaries (closure ⊗ closure). On
  scattered points the problem does not factor, and multivariate interpolation can be singular.
  That is the world of RBF-FD and least squares, which we don't need. Our (ρ, z) system has no
  mixed term, and separable maps add none, so the C's `diff2rz` only fed interpolation.
- **The error constants shrink quickly** (1/12 → 1/90 → 1/560 → 1/3150), but they multiply higher
  derivatives. Higher order wins only where the solution is smooth on the scale of h, which means
  roughly where h · |u⁽ᵖ⁺¹⁾/u⁽ᵖ⁾| < 1. Boson star fields are smooth (analytic away from the
  boundaries), so this works for them.
- **Σ|w| grows slowly** (second derivative: 4.0, 5.3, 6.0, 6.5). This is the factor by which the
  stencil amplifies rounding errors. In the interior, higher order costs almost nothing in roundoff.

### 1.3 What higher order costs

| | order 4 | order 6 | order 8 |
|---|---|---|---|
| ghost layers | 2 | 3 | 4 |
| cross-stencil points (2D) | 9 | 13 | 17 |
| Jacobian nonzeros per row, per field coupling | 9 | 13 | 17 |
| bandwidth of a field block (in z-rows) | ±2 | ±3 | ±4 |

**The real cost is in the linear solver, not the derivatives.** Fill-in in the per-block LU (module 5) grows with the bandwidth.

**The payoff is the error at fixed N.** The A4 fold points need a Richardson study (module 7). If order 6 or 8 reaches the same error at half the N, the number of unknowns drops by 4×. The LU does *not* win by the same factor at once, though. Nested-dissection LU in 2D costs roughly (separator size)³ ∝ (w·N)³, where w is the stencil half-width, so order 8 (w = 4) at N/2 costs about the same as order 4 (w = 2) at N. The win comes from how fast the needed N shrinks as the target error drops. Take a model profile e^{−r/1.3}, the ψ tail near the fold, and the centred u″ constants above. Reaching an error of 1e-8 needs h ≈ 0.04 at order 4 and h ≈ 0.36 at order 8, which is 400 vs 45 points across r ≤ 16. That is ~80× fewer unknowns and, after the w³ penalty, roughly 90× less LU work. At 1e-6 the gap is 126 vs 25 points. The tighter the Richardson target, the bigger the case for v1.1, but only if nothing else (the outer boundary) dominates the error first.

---

## Part 2. Boundaries

The domain has three kinds of edge, and each needs a different treatment.

### 2.1 Symmetry edges: the axis ρ = 0 and the equator z = 0

**The grid.** It is cell-centred: the first interior point is at ρ = h/2, not ρ = 0. So the mirror
image of interior point g + k is ghost point g − 1 − k, and every mirror image falls exactly on a grid point.

**The fields have a parity.** Each field is even or odd under ρ → −ρ (and z → −z). In production, every field is even (`assembly.rs:9–11`). The φ = ρ^l ψ factorization is what makes ψ even.

So there is no boundary *condition* to approximate here. The ghost values are known exactly:

    u[g − 1 − k] = ±u[g + k],     k = 0 … p/2 − 1.

Fill them, and the ordinary centred stencil works right up to the axis. Accuracy is the full order p, with no special rows.

**What the C does instead** is fold the reflection into the weights. Look at the order-4 axis
row in `rbs-core/src/diff.rs:79`:

    out[g] = (−v[g+2] + (8 + s)·v[g+1] − 8s·v[g]) / 12h

This is the centred stencil 1/12·(v[g−2] − 8v[g−1] + 8v[g+1] − v[g+2]), with v[g−1] = s·v[g] and
v[g−2] = s·v[g+1] substituted in. It is the same linear combination with the arithmetic in a different order. The parity
gates are 1e-10 relative, so the two forms agree comfortably.

Folding costs one hand-written row per order × derivative × parity × axis. That is why `diff.rs`
is 1100 lines and stops at order 6. Ghost filling costs one loop, for every order.

### 2.2 The outer edge: closures

Past the outer edge nothing is known, so the last p/2 rows need stencils that lean inward:
semi-one-sided, then fully one-sided. The C's order-4 choice for the first derivative
(`diff.rs:93`) is:

- row nr−2: offsets +1, 0, −1, −2, −3 → (3, 10, −18, 6, −1)/12h
- row nr−1: offsets 0, −1, −2, −3, −4 → (25, −48, 36, −16, 3)/12h

Both come straight out of the system in 1.1. Closures get expensive at high order:

| fully one-sided, order p | first derivative: max\|w\| / Σ\|w\| / error constant | second derivative: max\|w\| / Σ\|w\| / error constant |
|---|---|---|
| 2 | 2.0 / 4.0 / 1/3 | 5.0 / 12 / 11/12 |
| 4 | 4.0 / 10.7 / 1/5 | 17.8 / 53 / 137/180 |
| 6 | 7.5 / 27.7 / 1/7 | 52.7 / 192 / 363/560 |
| 8 | 18.7 / 78 / 1/9 | 162.5 / 667 / 7129/12600 |

Compare the order-8 second derivative: Σ|w| is 667 one-sided against 6.5 centred, and the error constant is
0.57 against 1/3150. Each one-sided row is about 100× noisier and about 1800× less accurate than an
interior row at the same h.

The standard remedies:

- **Lower order at the edge.** A closure one or two orders below p usually keeps the global order
  for second-order elliptic problems (Gustafsson's theory). We will measure this with convergence tests
  rather than assume it.
- **Put the edge where the solution is trivial.** If the fields are nearly constant there,
  large weights multiply small differences. That is one argument for compactification (Part 3).

### 2.3 The outer boundary *condition*

The closure is how you approximate derivatives at the edge. The boundary condition is what equation
those rows enforce. Today the outer rows are Robin conditions (u ~ c/r for the metric) and
exponential decay (for ψ), imposed at r ≈ 16 (`assembly.rs:338`, `csr_robin.c`, `csr_exp_decay.c`).

They are exact only at r = ∞. At r = 16 they carry a **domain-truncation error** that does not shrink
as h → 0. That is why A4 needs a separate domain-size study. Compactification removes this error by moving the
boundary to infinity, where the asymptotic values are exact.

---

## Part 3. Mapped grids

### 3.1 The idea

Keep a **uniform computational coordinate** x with step h, and let the physical coordinate be a
smooth, monotonic function of it: r = R(x). All stencils act on the uniform x grid, where the weights in Part 1
are exact. The chain rule turns x-derivatives into r-derivatives:

    u_r  = u_x / R′
    u_rr = u_xx / R′² − (R″ / R′³) · u_x

The local physical spacing is Δr ≈ R′(x)·h. A map moves resolution to where you want it.

**Order is preserved** when R is smooth. The stencil error is O(hᵖ) times x-derivatives of
u(R(x)), so what matters is how smooth u is *as a function of x*. Two cases matter here:

- **Power-law fall-off** (metric fields ~ 1/r): with the compactified map below,
  1/r = (1 − x²)/(Lx). Near infinity this is a smooth function with a simple zero at x = 1. It is
  a low-degree rational function, which the stencils differentiate to high accuracy. Infinity is
  one of the easiest places on the grid.
- **Exponential decay** (ψ ~ e^{−kr}, k = √(m² − ω²)): this is smooth in x as well, and every
  x-derivative goes to 0 at x = 1. But cells grow like (1 − x)⁻², so at large r one cell spans many
  e-folds, and ψ is not resolved there. That does no harm, because ψ is ~0 there anyway. What matters is the resolution where
  ψ is not small. Near the fold, k ≈ 0.76, so the e-fold length is about 1.3. The cells there must stay well below that.

### 3.2 Three maps

| map | R(x) | R′(x) | what it is for |
|---|---|---|---|
| uniform | h_phys · x | h_phys | C parity, today's runs |
| compactified | L x / (1 − x²), x ∈ [0, 1) | L (1 + x²) / (1 − x²)² | infinity at x = 1; exact asymptotic boundary condition |
| sinh-stretched | A sinh(x / σ) | (A/σ) cosh(x / σ) | fine near the star, geometric growth outside, finite domain |

On the cell-centred x grid with N cells, the compactified map's last interior point is at x = 1 − h/2,
which is r = L·2N(2N − 1)/(4N − 1) ≈ LN. The point x = 1 itself is never a cell centre, so no equation is evaluated at
r = ∞. The asymptotic values enter through the outer boundary rows.

**A map must be odd *and smooth* across a symmetry edge.** The first version of this lesson used
R = Lx/(1 − x). NR-20 PR 3 (#48) measured why that is wrong. At the axis the ghosts are filled by
parity, so the stencils see u(R(x)) continued to x < 0 as an even function. That continuation is
smooth only if R itself continues to a smooth *odd* function of x. Mirrored by |x|, Lx/(1 − x)
becomes R = L(x + x|x| + …). It is odd, but R″ jumps from −2L to +2L at x = 0. An even field
u = u₀ + ½u₂ρ² + … then becomes

    u(R(x)) = u₀ + ½u₂L²(x² + 2|x|³ + …),

and |x|³ has a jump in its third derivative. Every stencil, at every order, then gives only O(h²)
for u_ρ and O(h) for u_ρρ near the axis. That is exactly the cap PR 3 measured. The order-8 grid
was second order. The fix is R = Lx/(1 − x²): its Taylor series has only odd powers
(Lx + Lx³ + …), so u(R(x)) is analytic in x, and every compactified case converges at full order.
The general rule: **at a symmetry edge, the map's expansion may contain only odd powers.** Uniform
and A sinh(x/σ) pass. The same rule holds for Z(y) at the equator.

### 3.3 Two dimensions: one map per axis

The grid stays **logically rectangular**: a product of two 1D axes, ρ = R(x) and z = Z(y), each with its own map. The cross stencil acts along one axis at a time. So every 2D derivative is a 1D operation on rows or columns, followed by that axis's 1D chain rule. Nothing two-dimensional is needed in the core.

**Compactifying both axes** maps the quarter plane onto the unit square [0, 1)², and infinity becomes the two edges x = 1 and y = 1: the "square at infinity". The catch is angular resolution. A circle of large radius meets the square along the two edges, and the grid points along the diagonal and along the axes are spread unevenly. The alternative is polar (r, θ) with only r compactified. Then infinity is a single edge, but the equations change and the origin becomes a coordinate point of a different kind. That choice is the A5 "ρz vs rθ" spike.

**The core design does not pick a side.** A logically rectangular grid with per-axis maps covers both. Only the PDE kernel knows which coordinates it is written in.

---

## Part 4. One architecture for F and J

### 4.1 The three ingredients

Every derivative in the solver is built from three separate things:

1. **Stencils on the uniform computational grid:** pure numbers, from 1.1. They depend only
   on the order and the closure offsets, never on h or the map.
2. **The map's metric factors at each point:** 1/R′, R″/R′³, 1/R′², and the coordinate r itself.
3. **The pointwise PDE kernel:** the residual at one point as a function of the **physical
   jet** (u, u_ρ, u_z, u_ρρ, u_zz) of the six fields, plus the coordinates.

**Residual.** Stencils give the computational jet (u, u_x, u_y, u_xx, u_yy). The metric factors turn it into the physical jet. The kernel turns that into F.

**Jacobian.** Same chain, read backwards by the chain rule. The kernel gives ∂F/∂(physical jet), the generated `jacobian_subtypes` that exist today. The transpose of the metric transform gives ∂F/∂(computational jet). Each jet component's stencil weights scatter that into the columns:

    ∂F_row/∂u_col = Σ_subtypes  ∂F/∂(phys subtype) · T(phys ← comp subtype) · w_comp(col offset)

The same stencil table and the same metric factors appear in both F and J, so they cannot drift
apart. That is the "single stencil source" item from your module 1 critique, and it is what makes order and map pure configuration.

### 4.2 How far today's code is from this

| piece | today | what it blocks |
|---|---|---|
| residual derivatives | hand-written weights in `diff.rs:52–390`, `match order { 2, 4, 6 }`, parity folded into each axis row | order 8; any new closure; mapped grids |
| Jacobian stencils | separate tables in `stencils.rs` (order 4 only: `cc`, `cs`, `sc`, `ss`) | any order but 4; drift against the residual. `assembly.rs:1383` and nearby measure an O(h⁴) gap caused by the order + 2 regularization terms |
| the jet | **step-scaled**: dRu = dr·∂_r u (`tools/sympy_system.py:54`), with dr, dz, dzodr baked into the generated kernels | mapped grids, where there is no single dr. The kernels must take physical derivatives |
| geometry | `Grid2d` knows only a uniform dr, dz; r(i) = dr·(i + ½ − g) | any map |
| order | `u32` passed down; `assemble_residual` hard-codes 4 | configuration |
| regularization terms | auxiliaries u6, u7 differentiated at order + 2 (`assembly.rs:182`) | order 8 would need order-10 stencils. Free with Fornberg, but a decision |

**The step-scaled jet is the deepest C habit here.** It made the generated code fast on a uniform grid: the kernel sees only numbers of order one. But it puts the grid spacing inside the physics. Moving the kernels to physical jets means regenerating them from `tools/sympy_system.py`. That is a change to the generator, not a hand edit of `generated/`, and it is the one step in the redesign that touches the physics code. The C parity tests are the check that it is right.

### 4.3 What the Rust looks like

The design doc has the decisions. The shape is:

```rust
let grid = Grid2d::new(
    Axis::new(64, Map::Uniform { step: 0.25 }, Edge::Symmetry, Edge::Outer)?,
    Axis::new(64, Map::Uniform { step: 0.25 }, Edge::Symmetry, Edge::Outer)?,
    Order::Four,
)?;
let deriv = Derivatives::new(&grid);           // Fornberg tables + metric factors, built once
deriv.jets_into(&fields, &parities, &mut jets); // computational stencils -> physical jets
```

Switching to order 8 with a compactified ρ is a change to the arguments, not to the code.

---

## Check questions (short)

1. Why is the 5-point centred second derivative order 4, while a 5-point one-sided second
   derivative is only order 3? What does that mean for the closure rows at order 8?
2. At order 8, roughly how many times larger is the roundoff floor of a fully one-sided second
   derivative than that of the centred one at the same h (use Σ|w|)? What does that suggest
   for where the outer boundary should be?
3. With r = Lx/(1 − x²), write u_r and u_rr in terms of u_x and u_xx. What happens to the
   coefficients as x → 1, and why is that good for 1/r fall-off?
4. The C folds parity into the axis weights; core v2 fills ghosts. Name one thing each approach
   makes easier.
