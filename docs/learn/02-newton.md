# Module 2: Newton's method for systems

Every solve in this project is Newton's method: the A0 star took 11 Newton
iterations, and each one was a large sparse linear solve. This module builds
Newton from scratch (Part 1), applies it to a real PDE, the Bratu problem
(Part 2), explains why and how the production code damps it (Part 3), and tours
`ng/rbs-elliptic/src/newton.rs` (Part 4). Check questions come next, and then
the coding exercise.

---

## Part 1. Newton from first principles

### 1.1 One equation

To solve F(u) = 0 from a guess u_k, replace F by its tangent line and solve
that instead:

    F(u_k + δ) ≈ F(u_k) + F′(u_k) δ = 0   ⇒   δ = −F(u_k) / F′(u_k),
    u_{k+1} = u_k + δ.

### 1.2 Why it converges quadratically

Let u* be the root and e_k = u_k − u* the error. Expand around u_k up to second
order, and evaluate at u*:

    0 = F(u*) = F(u_k) − F′(u_k) e_k + ½ F″(ξ) e_k².

Divide by F′(u_k) and use the Newton update:

    e_{k+1} = e_k − F(u_k)/F′(u_k) = [F″(ξ) / (2 F′(u_k))] · e_k².

So **e_{k+1} ≈ C·e_k²** with C = |F″ / (2F′)|. The number of correct digits
roughly *doubles* every step: 10⁻² → 10⁻⁴ → 10⁻⁸ → 10⁻¹⁶. That is quadratic
convergence. Three things in the formula matter later:

- It needs F′ ≠ 0 at the root. **At a fold F′ → 0**, so C blows up and the
  quadratic regime shrinks to nothing. This is the scalar model x² = ω − ω_min
  from module 1.
- It only holds once e_k is small enough that C·e_k < 1. Far from the root
  Newton can overshoot, oscillate, or diverge. That is why we need damping
  (Part 3).
- It needs the **exact** derivative. With an approximate F′ you get
  e_{k+1} ≈ c·e_k (linear convergence) with c set by how wrong F′ is.

### 1.3 Systems

For N unknowns u ∈ ℝᴺ and N equations F(u) = 0, the derivative is the
**Jacobian matrix** J_ij = ∂F_i/∂u_j, and the tangent model is a linear system:

    J(u_k) δ_k = −F(u_k),     u_{k+1} = u_k + δ_k.

The same proof goes through with norms: ‖e_{k+1}‖ ≤ C‖e_k‖², with C built from
‖J⁻¹‖ and the second derivatives. ‖J⁻¹‖ is large when J is nearly singular,
which is the systems version of "F′ → 0".

**The cost is the linear solve.** Evaluating F is cheap. Solving with J is
expensive: in A0 at N = 64 there are about 28 000 unknowns (6 fields × 68² points), and at N = 400
about a million. That is why modules 5 and 6 are about linear solvers, and why
the production code works hard to **reuse a factorization** of J across
several steps. More on that in 3.3.

### 1.4 A discretized PDE gives a sparse Jacobian

When F comes from finite differences, F_i depends only on the unknowns inside
the stencil around point i. So row i of J has nonzeros only in the stencil
columns: a 3-point stencil in 1D gives a **tridiagonal** J, and the 2D star
gives a banded, block-structured sparse J (one block per field pair). The
module 1 stencil weights reappear in J: that is what
`assembly.rs:529` scatters.

---

## Part 2. The Bratu problem

    −u″(x) = λ eᵘ,   0 < x < 1,   u(0) = u(1) = 0.

This is the standard toy for this project, because it has the same structure as
the star:

- **It is nonlinear** (eᵘ), so you need Newton.
- **It has a fold.** For 0 < λ < λ_c ≈ 3.51383 there are two solutions, a
  "lower" one (small u) and an "upper" one (large u). At λ_c they merge, and
  above λ_c there is none. λ plays the role of ω, and max u plays the role of
  ψ₀. Module 4 walks through this fold.
- **It has an exact solution** to check against:

      u(x) = −2 ln[ cosh((x − ½) θ/2) / cosh(θ/4) ],   where θ solves θ = √(2λ) cosh(θ/4).

  The equation for θ has two roots for λ < λ_c: one for each branch.

**Discretization.** Use the grid x_i = i·h, h = 1/n, with unknowns u_1 … u_{n−1}
and the boundary values u_0 = u_n = 0. With the order-2 second derivative from
module 1:

    F_i(u) = (−u_{i−1} + 2u_i − u_{i+1}) / h² − λ e^{u_i},   i = 1 … n−1.

**Jacobian.** ∂F_i/∂u_{i±1} = −1/h² and ∂F_i/∂u_i = 2/h² − λe^{u_i}. So J is
tridiagonal:

    J = (1/h²) · tridiag(−1, 2, −1) − λ · diag(e^{u_i}).

**Solving a tridiagonal system** takes O(n) operations with the Thomas
algorithm, which is Gaussian elimination that knows only three diagonals are
nonzero: one forward sweep to eliminate the sub-diagonal, then back
substitution. It does not pivot. On the lower branch J is symmetric positive
definite, and then no pivoting is needed. Near the fold the smallest eigenvalue
of J goes to zero, so Thomas starts dividing by near-zero numbers. You will see
this.

---

## Part 3. Damping, and what production Newton does

### 3.1 Why damp

Far from the root, the full step δ can be far too long: the tangent model is
only good near u_k. A **damped** step uses

    u_{k+1} = u_k + t·δ_k,   0 < t ≤ 1,

choosing t small far away, and t = 1 near the root (so that the quadratic
convergence comes back). The question is how to choose t.

### 3.2 Two ways to test a trial step

**Residual test (simplest).** Accept t if ‖F(u_k + tδ)‖ < (1 − t/4)·‖F(u_k)‖,
otherwise halve t and try again (backtracking). This is what `NewtonKind::Residual`
(NLEQ-RES) does, with a smarter way of choosing the next t.

The weakness: the residual norm depends on how you **scale** the equations.
Multiply the ψ equation by 10⁶ and its residual dominates ‖F‖, even though the
Newton step δ = −J⁻¹F is exactly the same (the scale cancels in J⁻¹F). So a
residual test can accept or reject the same step depending on an arbitrary
choice of units. With six fields of very different sizes (look at the
`max|field|` column in `docs/results/A0-demo.md`: from 2·10⁻¹ down to 3·10⁻⁴), this is a
real problem.

**Error test (Deuflhard's NLEQ-ERR, the production default).** After the trial
point, take one *simplified* Newton step, reusing the old factorization of
J(u_k):

    J(u_k) δ̄ = −F(u_k + tδ),     Θ = ‖δ̄‖ / ‖δ‖.

δ̄ estimates how far the trial point still is from the root, measured *in
unknown space*, so equation scaling cancels. That property is called **affine
invariance**. Accept if Θ < 1 − t/4 (the iteration is contracting). Since the
factorization is reused, this second solve is cheap. NLEQ-ERR also *predicts*
the next t from these monitors, instead of always starting from 1 and halving.

### 3.3 The quasi-Newton tail (QNERR)

Once Newton is in the local region (t = 1, Θ < ½), production switches to
**QNERR**. It keeps the Jacobian factorization from one point and *stops
refactoring*. Each step costs only a solve with the old factors, corrected by
projections onto the previous steps (a "secant" update). It no longer
converges quadratically, but each step is much cheaper than a refactorization.
On big grids factoring dominates the cost, so this is a good trade. Check
question 2 asks you to see this in the A0 log.

### 3.4 Reading the A0 log

From `docs/results/A0-demo.md`:

    iter  0: |du| 6.418e1  RejectB        initial t (lambda0 = 1e-3) predicted far too small: grow it, retry
    iter  0: |du| 4.155e-1  EnterQnerr    already in the local region
    iter  1: |du| 0.000e0  ExitQnerr      tail's contraction test failed: back to NLEQ-ERR
    iter  2: |du| 3.114e-2  RejectA       Θ too big: shrink t
    iter  2: |du| 3.104e-2  Accept
    iter  3: |du| 3.954e-2  Accept
    iter  4: |du| 9.719e-3  EnterQnerr
    iter  5 … 9                QnerrAccept
    iter 10: |du| 4.024e-13 ConvergedC

---

## Part 4. Tour: `ng/rbs-elliptic/src/newton.rs`

The module is a port of the C files `nleq_err.c`, `qnerr.c`, `nleq_res.c`,
`qnres.c` and `newton.c`. The table at the top of the file
(`newton.rs:4–14`) maps each C file to its Rust item.

### 4.1 The trait: `NewtonSystem` (`newton.rs:128`)

In C, the solver received a context struct plus a bundle of function pointers
(`RHS_CALC`, `JACOBIAN_CALC`, `LINEAR_SOLVE_1`, …). In Rust that bundle is a
**trait**:

```rust
pub trait NewtonSystem {
    fn dim(&self) -> usize;
    fn rhs_into(&mut self, u: &[f64], f: &mut [f64]);
    fn factor_jacobian(&mut self, u: &[f64]) -> Result<(), SolveError>;
    fn solve_into(&mut self, b: &[f64], x: &mut [f64]) -> Result<(), SolveError>;
    fn norm(&self, x: &[f64]) -> f64;
    fn dot(&self, x: &[f64], y: &[f64]) -> f64;
}
```

Things to notice:

- **The factor/solve split is the point of the design.** `factor_jacobian`
  builds and factors J once; `solve_into` can then be called many times
  against those factors. That is exactly what the Θ monitor (3.2) and QNERR
  (3.3) need.
- `rhs_into` takes `&mut self` although evaluating F is logically read-only.
  The reason is that the implementation writes into its own scratch buffers
  (the `Workspace` from module 1). This is a common Rust trade-off. The
  alternative is interior mutability (`RefCell`), which hides the mutation from
  the signature.
- The same `_into` convention as your `diff_into`: the caller owns the
  buffers.
- **A trait makes the algorithm testable without the PDE.** The tests define
  a tiny `DenseSystem` with hand-written F and J (`newton.rs:1632`) and drive
  the real NLEQ-ERR code with it.

### 4.2 The drivers are generic functions (`newton.rs:600`)

```rust
pub fn nleq_err<S: NewtonSystem>(sys: &mut S, u: &mut [f64], config: &NewtonConfig)
    -> Result<(NewtonStatus, Vec<NewtonLog>), SolveError>
```

`<S: NewtonSystem>` means: "for any type S that implements the trait". The
compiler generates a separate copy of `nleq_err` for each S it is used with
(this is called **monomorphization**), so the calls to `sys.rhs_into` are
direct calls that can be inlined. There is no lookup through a function
pointer, which is what C did.

Look at the return type. There are **two failure channels**:

- `Err(SolveError)`: the linear algebra broke (singular matrix, failed
  factorization). Something is wrong with the problem or the backend.
- `Ok((NewtonStatus::Diverged, log))`, or `MaxIterations`, and so on: the
  algorithm ran correctly but did not converge. That is an *outcome*, which
  the continuation driver in module 4 handles (shrink the step and retry).

This separation (errors are broken things, statuses are results) is a design
decision you will make again for A1.

### 4.3 Enums for statuses and events (`newton.rs:280`, `:330`, `:413`)

- `NewtonStatus::Converged { iterations, residual_norm }` is an enum variant
  that **carries data**. The other variants carry none. `#[non_exhaustive]`
  means code outside the crate must have a `_ =>` arm when matching it, so
  adding a variant later does not break callers.
- `error_code()` maps each variant to the C's integer error code. The enum is
  the real type, and the integer only exists for output compatibility.
- `NewtonKind { Error, Residual, Classic }` replaces the C's `solverType = 1/2/3`.
  `solve` (`newton.rs:1599`) matches on it to pick the driver.

### 4.4 Configuration with `Default` (`newton.rs:429`, `:449`)

`NewtonConfig` is a plain struct of public fields, and `impl Default` gives
the values from the C smoke config. The idiom for "defaults except one" is
struct update syntax:

```rust
let config = NewtonConfig { epsilon: 1e-12, ..Default::default() };
```

### 4.5 Lifetimes: `EllipticSystem<'a, S: LinearSolver>` (`newton.rs:1487`)

```rust
struct EllipticSystem<'a, S: LinearSolver> {
    grid: &'a Grid2d,
    solver: &'a mut S,
    /* owned: params, pattern, csr, fields, ws */
}
```

This is the adapter that turns the PDE into a `NewtonSystem`. It **borrows** the
grid and the solver for the lifetime `'a`, and owns everything else. `'a` says:
"an EllipticSystem cannot outlive the grid and solver it borrows". Borrowing
the solver instead of owning it means the caller keeps the solver, and its
factorization, after the Newton solve returns. That is what continuation
needs to reuse factors between neighbouring stars.

### 4.6 What I would change

1. **A hidden sign.** `rhs_into` returns **−F**, not F (the C's `rescale = −1`;
   see the comment at `newton.rs:1482`). The convention makes `solve_into(f)`
   produce δ directly, but every new reader stumbles on it. I would return F
   and negate where the step is formed.
2. **History memory.** `History` (`newton.rs:508`) keeps 4·(max_iterations + 1)
   full vectors (u, f, δ, δ̄ for every iteration), as the C arrays did. At
   N = 400 one vector is 6·404² ≈ 10⁶ numbers ≈ 7.8 MB, so with the default 20
   iterations that is ≈ 650 MB. QNERR needs the past δ's, but not every
   past u and f.
3. **An allocation per residual.** `rhs_into` (`newton.rs:1536`) calls
   `assemble_residual`, which **returns a new `Vec`** (`assembly.rs:260`), and
   then copies it into `f`. Module 1 says this costs little time, but it is
   inconsistent with the `_into` design everywhere else.
4. **A hard-coded order.** `assemble_residual` calls `ws.recompute(grid,
   fields, 4)`: the stencil order is fixed at 4 inside the assembly. The A1
   "stencil-order parameter" has to reach this line.

---

## Check questions

1. **Quadratic convergence.** A Newton iteration has error 10⁻³ at step k and
   C ≈ 1. Roughly what is the error two steps later? Using
   C = |F″/(2F′)|, explain why Newton slows down near a fold.
2. **The A0 log.** In the QNERR tail of the A0 log (iterations 4–10),
   |du| goes 9.7·10⁻³ → 9.5·10⁻⁵ → 1.0·10⁻⁵ → 1.1·10⁻⁷ → 6.7·10⁻⁹ →
   2.1·10⁻¹⁰ → 4.0·10⁻¹³. Is that quadratic? (Hint: compare e_{k+1} with
   e_k².) What explains it, and why is it still a good deal?
3. **Affine invariance.** Suppose you multiply the ψ equation (only that row
   of F) by 10⁶. Which of these change: (a) the Newton step δ, (b) ‖F‖,
   (c) whether a residual test accepts a given trial step, (d) Θ = ‖δ̄‖/‖δ‖?
4. **Rust.** `EllipticSystem` borrows `solver: &'a mut S` with
   `S: LinearSolver`. Why borrow instead of owning it? What would change if the
   field were `&'a mut dyn LinearSolver` instead of a generic `S`?

---

## Your toy (in `ng/learn/src/bratu.rs`)

The aim is to *see* quadratic convergence, its loss, and the limits of damping.
Keep the plumbing minimal. The Rust design question is the trait.

1. **A trait for nonlinear systems**, your own version of `NewtonSystem`. You
   choose how much of the production split (factor once, solve many) you need
   for the experiments below. Experiment (b) is the hint.
2. **Bratu** as a type implementing it: the residual F above, and the
   tridiagonal Jacobian with a Thomas solve. Decide how the Dirichlet boundary
   enters. One option is your module 1 ghost idea: the ghost value is the
   boundary value, and then `[1, −2, 1]` weights over `windows(3)`.
3. **A Newton driver** generic over your trait, with a config struct
   implementing `Default` and a status enum. For each step print k, ‖F‖, ‖δ‖ and
   ‖δ_{k}‖/‖δ_{k−1}‖².
4. **Experiments** (n = 100 is enough):
   - (a) λ = 1 from u = 0: count the iterations, and check that the last column
     settles to a constant (quadratic convergence). Compare max u with the exact
     lower-branch solution.
   - (b) Freeze the Jacobian: factor it once at u = 0 and reuse it every step.
     What convergence do you get?
   - (c) λ = 3.5, close to λ_c: what happens to the iteration count and to the
     constant in the last column?
   - (d) λ = 3.6, beyond λ_c: plain Newton, then with simple backtracking
     damping (halve t until ‖F(u + tδ)‖ < (1 − t/4)‖F(u)‖). Can damping find a
     solution here?
   - Optional (e): start from u = 8·sin(πx) at λ = 1. Which solution do you get?

Hints on request. As agreed, the code matters more than the polish: skip doc
comments and tests unless you want them. Bring the numbers and your design
choices to the review.
