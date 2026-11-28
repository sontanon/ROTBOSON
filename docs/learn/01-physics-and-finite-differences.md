# Module 1: the physics, finite differences, and order of accuracy

This module goes quickly. Part 1 recalls what we are solving. Part 2 is the
discretization: how a derivative becomes a weighted sum of grid values, and
how to measure how good that sum is. Part 3 tours `ng/rbs-core`.

---

## Part 1. What a rotating boson star is, as the solver sees it

### 1.1 The field and the ansatz

A boson star is a self-gravitating lump of a **complex** scalar field Φ with
mass m, coupled to general relativity (the Einstein–Klein–Gordon system). We
work in units where m = 1 (the configs set it so), so frequencies are measured
in units of the field mass.

The trick that makes a *stationary* star possible is the ansatz

    Φ(t, ρ, z, ϕ) = φ(ρ, z) · e^{i(lϕ − ωt)}        (sign conventions vary)

Φ itself oscillates in time and winds around the axis, but the
stress–energy tensor depends only on |Φ|² and on products like Φ*∂Φ, in which
the phase cancels. So the spacetime it sources is **stationary and
axisymmetric**, even though the field is not. A real scalar field cannot do
this: there is no phase to cancel.

- l is an integer (Φ must be single-valued around the axis). l = 0 is a
  static, spherical star. l ≥ 1 rotates; its angular momentum is J = l·N,
  where N is the conserved particle number.
- ω is the oscillation frequency. It is **not** an input you are free to
  choose. That is the point of 1.2.

### 1.2 Why ω is an eigenvalue

Forget gravity for a moment. In flat space, the Klein–Gordon equation
□Φ = m²Φ with the ansatz above becomes, for the amplitude φ,

    ∇²φ − (l²/ρ²) φ = (m² − ω²) φ.

Far from the star the right-hand side wins, and φ ~ e^{−√(m² − ω²) r} / r.
So a localized solution needs **ω < m**. With ω < m everywhere and no gravity,
there is no localized solution at all: the field just decays from wherever it
started, and nothing holds it together.

Gravity provides the potential well. Look at the ψ equation, `R4` in
`tools/sympy_system.py:181`. Its mass term is

    a² (ω_eff² / α² − m²) ψ,     ω_eff = ω + l·β        (sympy_system.py:188)

The lapse α is below 1 inside the star (clocks run slow there), so the
*local* frequency ω/α can exceed m. Inside the star the field oscillates in
space; outside, where α → 1 and ω < m, it decays. This is a bound state in a
well that the field digs for itself.

Now the key observation: **every term in `R4` is proportional to ψ or to a
derivative of ψ.** For a fixed metric, the ψ equation is linear and
homogeneous. That makes it exactly like the time-independent Schrödinger
equation H ψ = E ψ:

1. Only special values of ω (eigenvalues) give a solution that decays at
   infinity. A generic ω gives a solution that blows up.
2. If ψ solves it, so does 2ψ. The amplitude is undetermined.

So the solver cannot be told "ω = 0.8, find ψ" for the scalar equation alone.
It needs a normalization. We **pin ψ at one grid node** (`fixed_phi =
Some((i, j))`, the "fixed-φ" mode) and let ω be an unknown. One extra unknown
(ω), one extra equation (the pin). That is the 7th "slot" of the unknown
vector described in `ng/docs/architecture.md`, section 1.

Gravity makes the full system nonlinear: the metric depends on φ², so a bigger
amplitude digs a deeper well, which changes the eigenvalue. Result: a
**one-parameter family** of stars, labeled by the central amplitude ψ₀, each
with its own ω(ψ₀).

(Detail: the code stores ξ, not ω, with ω = ½m(1 + tanh ξ). Any real ξ maps
into (0, m), so Newton can never step ω out of the physical range.)

### 1.3 The fold

![The l=1 branch](../results/figures/a05_l1_fold_curve.png)

Left panel: along the l = 1 branch, ω starts just below m = 1 at tiny ψ₀ (a
weak, spread-out, almost Newtonian star) and falls as ψ₀ grows, to a minimum
ω_min ≈ 0.64553 at ψ₀ ≈ 0.376. After that the curve turns back up. That turning
point is the **fold**.

Why it matters to the solver:

- Near the fold, two different stars have almost the same ω. At the fold they
  merge. If you fix ω and solve for the fields ("fixed-ω"), Newton's Jacobian
  becomes singular there, and just below ω_min there is no solution at all.
- If you fix ψ₀ instead, nothing special happens at the fold: ψ₀ keeps growing
  smoothly along the branch, and ω just comes out of the solve.

This is why the production solves use fixed-φ, and why module 4 is about
continuation. The A0.5 spike was about the *linear* solver near the fold; its
finding (module 6) is that the ψ block of the Jacobian is singular at every
converged state, because of the linearity in 1.2.

Right panel: the mass M(ω). Its maximum (M ≈ 1.31 near ω ≈ 0.77) is a
**different** special point from the ω fold. Keep the two apart: the mass
maximum is about stability; the ω fold is about which parameter can label the
branch.

### 1.4 The six fields

From `ng/docs/architecture.md`:

| k | field | meaning |
|---|---|---|
| 0 | `log_alpha` | log of the lapse α |
| 1 | `beta` | the shift (frame dragging) |
| 2 | `log_h` | log of the metric function h |
| 3 | `log_a` | log of the metric function a |
| 4 | `psi` | regularized scalar field, φ = ρ^l ψ |
| 5 | `lambda` | regularization field |

Two points that come back in Part 3:

- **φ = ρ^l ψ.** A smooth field carrying e^{ilϕ} must vanish like ρ^l on the
  axis. Solving for φ directly would make the solver fight that behaviour.
  Factoring it out leaves ψ smooth and *even* in ρ.
- **Parity.** Each field is either even or odd under ρ → −ρ (reflection
  through the axis) and under z → −z (the equatorial plane). We solve only on
  ρ > 0, z > 0 and get the rest by symmetry.

---

## Part 2. Finite differences and order of accuracy

### 2.1 A derivative as a weighted sum

On a uniform grid x_i = x_0 + i·h, write f_i = f(x_i). Taylor-expand around
x_i:

    f_{i±1} = f ± h f′ + (h²/2) f″ ± (h³/6) f‴ + (h⁴/24) f⁗ ± …

Subtract the two and divide by 2h:

    (f_{i+1} − f_{i−1}) / (2h) = f′ + (h²/6) f‴ + O(h⁴).

That is the **second-order central difference**. The leftover term, (h²/6) f‴,
is the **truncation error**. It scales like h², so the method has **order 2**:
halve h and the error drops by 2² = 4.

Add the two expansions instead:

    (f_{i+1} − 2f_i + f_{i−1}) / h² = f″ + (h²/12) f⁗ + O(h⁴).

Also order 2. These are the weights you see in the code: `[-1/2, 0, +1/2]` for
the first derivative and `[1, −2, 1]` for the second, before dividing by h and
h².

### 2.2 Higher order: use more points

With five points you can cancel the h² term too:

    f′ ≈ (f_{i−2} − 8 f_{i−1} + 8 f_{i+1} − f_{i+2}) / (12h),   error ∝ h⁴ f⁽⁵⁾ / 30.

Order 4: halve h and the error drops by 16. The weights
`[1/12, −2/3, 0, 2/3, −1/12]` are in `ng/rbs-core/src/stencils.rs`, in the
comment above `STENCIL_4TH_CC` (line 107). In general, for any set of offsets you
can solve a small linear system so that the weighted sum matches as many
Taylor terms as possible. Fornberg's algorithm does this, and that is how the
tables were generated (`tools/generate_kernels.py`).

Near a boundary you cannot centre the stencil, so you use **one-sided** or
"semi-one-sided" stencils with the same order but larger error constants. For
example, the outer-boundary rules in `ng/rbs-core/src/diff.rs` around line 72
use (3, −4, 1)/(2h).

### 2.3 Measuring the order

If the error behaves like e(h) ≈ C·h^p, then

    p ≈ log₂( e(h) / e(h/2) ).

On a log–log plot of error against h, the data form a straight line of slope
p. This is the **convergence test**, and it is the main way to tell whether a
discretization is correct. A wrong weight almost never shows up as a crash; it
shows up as the wrong slope.

The repo does exactly this in `diff.rs:792`
(`second_order_convergence_is_second_order`): measure the error at h = 0.1 and
0.05, take `log2` of the ratio, and require it to be within 0.35 of 2.

### 2.4 Roundoff: why the error eventually goes back up

The computer stores f_i with relative error about ε ≈ 2.2·10⁻¹⁶. The
difference f_{i+1} − f_{i−1} cancels most of the digits, and then you divide
by h. So roundoff contributes an error of roughly ε/h, which **grows** as h
shrinks. The total error is about

    C h^p + ε / h,

which is smallest near h ~ ε^{1/(p+1)}: about 10⁻⁵ for order 2, about 10⁻³ for
order 4. Below that, refining the grid makes things worse. Your toy will show
this.

---

## Part 3. Code tour: `ng/rbs-core`

The crate has four modules (`ng/rbs-core/src/lib.rs`): `grid`, `fields`,
`stencils`, `diff`. All of them copy the C code's conventions exactly, because
the C solver is the oracle we compare against.

### 3.1 `Grid2d` (`grid.rs`)

- `grid.rs:19`: a plain `Copy` struct of five numbers. Small value types like
  this should be `Copy`: passing them around is free and there is no ownership
  to think about.
- `grid.rs:91`, `idx(i, j) = i * nz_total + j`: the 2D grid is stored as one
  flat array, row-major in (ρ, z). This mirrors the C macro `IDX`.
- `grid.rs:99`, `r(i) = dr * (i + 0.5 − ghost)`: the grid is **cell-centred**.
  The first interior point sits at ρ = dr/2, not on the axis. So the first
  ghost point sits at ρ = −dr/2, the mirror image of the first interior point.
  Its value is just ±(the interior value), by parity. That is what makes the
  axis easy, and you will see it used in 3.4.

What I would change: `Grid2d::new` (`grid.rs:36`) panics on bad input.
`AGENTS.md` says library code should return `Result` for anything that can
fail. A `GridError` and `fn new(...) -> Result<Self, GridError>` would be the
idiomatic version. Also, the private `uf` helper (`grid.rs:7`) exists only to
silence a clippy cast lint that `ng/Cargo.toml` already allows workspace-wide.

### 3.2 `FieldSet` (`fields.rs`): owning vs borrowing

- `fields.rs:13–15`: `FieldSet` **owns** a `Vec<f64>` holding all six fields
  back to back ("field-major"): field k is the slice `[k·dim, (k+1)·dim)`.
- `fields.rs:63`, `field(&self, k) -> &[f64]`: lends out a read-only view of
  one field. A slice `&[f64]` is a pointer plus a length. It does not own the
  data and cannot outlive the `FieldSet`.
- `fields.rs:73`, `field_mut(&mut self, k) -> &mut [f64]`: lends out a
  mutable view.

The rule to learn here: a function that only reads numbers should take
`&[f64]`, not `&Vec<f64>`. A function that writes into a caller's buffer takes
`&mut [f64]`. A function that creates new data returns a `Vec<f64>`. Look at
`diff1r(grid, out: &mut [f64], v: &[f64], ...)` (`diff.rs:52`): it reads `v`,
writes `out`, and allocates nothing. That matters inside a Newton loop that
calls it thousands of times.

**The borrow checker.** This does not compile:

```rust
let psi = fields.field(4);          // shared borrow of `fields`
let alpha = fields.field_mut(0);    // mutable borrow of `fields`: error
alpha[0] = psi[0];
```

The fields are disjoint in memory, but the compiler sees only that both calls
borrow the whole `fields`. Check question 4 asks how to fix it.

What I would change: the field index is a bare `usize`, so `field(7)` compiles
and panics at run time. An `enum Field { LogAlpha, Beta, LogH, LogA, Psi,
Lambda }` would make an out-of-range field impossible to write. And
`is_empty` (`fields.rs:42`) always returns `false`. It exists only because
clippy asks for `is_empty` next to any public `len`.

### 3.3 Stencils as data (`stencils.rs`)

`STENCIL_2ND_CC` (`stencils.rs:85`) is a table, not code. Each `StencilPoint` is
an offset `(dr_off, dz_off)` plus five weights, one for each "subtype":
`[u, dRu, dZu, dRRu, dZZu]`. The weights are **step-scaled**: `dRu` means
`dr · ∂u/∂ρ`, so the numbers are pure (−1/2, 1, −2, …) and do not depend on
dr. You divide by dr or dr² afterwards.

`apply_subtype` (`stencils.rs:63`) is the whole "engine":

```rust
self.points.iter().zip(samples).map(|(p, &u)| p.weight(s) * u).sum()
```

Iterator chains like this compile to the same machine code as a hand-written
loop. Keeping stencils as data means one assembly routine serves every order.
To add a new stencil you add a table and change no code.

### 3.4 `Parity` and the hand-written derivatives (`diff.rs`)

- `diff.rs:27`: `enum Parity { Even, Odd }`, with `sign()` giving ±1.0. An enum
  with two variants is better than a `bool` or a raw `±1.0` argument: the
  call site reads `Parity::Odd`, not `-1.0`.
- `diff.rs:61`: the order-2 axis rule. The centred formula needs the ghost
  value `v[g−1]`. By 3.1 that value is `s · v[g]` (s = ±1 from the parity), so
  the code folds it in: `(v[g+1] − s·v[g]) / (2h)`. The ghost cell is never
  read.
- `diff.rs:152`: `other => unimplemented!(...)` for an unsupported order.

What I would change: `diff.rs` writes its weights out by hand, line by line,
mirroring `src/derivatives.c`. The same weights also exist as data in
`stencils.rs`. That is two copies of one fact. It was a deliberate choice for
the port: line-by-line comparison with the C was how correctness was checked.
For new code, an `enum Order { Two, Four, Six }` instead of `order: u32` would
turn "unsupported order" from a run-time panic into a compile error.

### 3.5 Generated code, checked in

The six residuals and their Jacobian are derived symbolically in
`tools/sympy_system.py`. `tools/generate_rust_kernels.py` turns them into Rust:
`ng/rbs-elliptic/src/generated/kernels.rs`. The generated file is **committed**,
and CI regenerates it and fails if it differs (`.github/workflows/rust.yml:81`,
`generate_rust_kernels.py --check`). Benefits: building the Rust code needs no
Python, and every change to the equations shows up as a readable diff in a
pull request. That is why `AGENTS.md` forbids editing that folder by hand.

---

## Your toy (in `ng/learn/`)

1. Set up the crate (`ng/learn/Cargo.toml` and `src/lib.rs` exist with
   nothing in them yet; see `docs/learn/README.md` for the layout).
2. In `src/fd.rs`, write two functions that differentiate **periodic** samples
   (so you need no boundary stencils: index `i − 1` wraps around to `n − 1`):
   - order 2: `(f[i+1] − f[i−1]) / (2h)`
   - order 4: the five-point rule from 2.2.

   Choose the signatures yourself, using the owning/borrowing rule from 3.2.
3. Sample f(x) = sin(x) on [0, 2π) with n = 8, 16, 32, …, up to about 10⁶
   points. For each n and each order, record the maximum error against cos(x).
4. In `examples/m01_sin.rs`, print a table: n, h, error, and the observed order
   log₂(e(2h)/e(h)).
5. Add a unit test that asserts the observed order is close to 2 (and to 4)
   on a pair of moderate grids, like `diff.rs:792` does.
6. Look at the largest n. Does the error keep falling? Compare with 2.4.

Stretch goals: take the stencil weights as data (`&[(i32, f64)]`) so one
function handles both orders. Or do the second derivative too.

Hints on request. Then send me the code (or just say it's ready) for review.

---

## Check questions

1. **Eigenvalue.** In your own words: why can't we choose both ω and the
   amplitude ψ₀ of a star? What does the pin row do, and what extra unknown
   does it pair with?
2. **The fold.** Using the left panel of the fold figure: about how many
   l = 1 stars (on the part of the branch shown) have ω = 0.70? How many have
   ω = 0.60? Why would a fixed-ω Newton solve struggle at ω = 0.6456?
3. **Order.** Your order-4 rule has error 10⁻⁸ at h = 0.01. Roughly what
   error do you expect at h = 0.005? Why does `diff.rs:792` accept a measured
   order anywhere between 1.65 and 2.35 instead of requiring exactly 2?
4. **Rust.** The snippet in 3.2 fails to compile. Give one way to get a
   shared view of field 4 and a mutable view of field 0 at the same time,
   using only methods on slices or `Vec` from the standard library.
