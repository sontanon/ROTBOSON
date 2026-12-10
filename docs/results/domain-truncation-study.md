# Domain truncation against resolution: one l=1 star

Date: 2026-12-10
Commit: 8ca60a3

The C solver solves one l=1 boson star on several grids, with the coordinate frequency
held fixed at omega = 0.7069.
Up to boundary effects this is the same physical star on every grid.
The Robin outer conditions leave the asymptotic lapse and shift slightly off their flat
values (by about L^-3 and L^-4), so the physical frequency differs between grids by a
tiny amount. That is the main mechanism of the domain error below.
The star is step 120 of the l=1 runbook campaign (`out/campaigns/runbook-l1`), used as
the initial guess. The observables are the Komar mass M and angular momentum J.

- **L** is the solver's outer radius `rr_inf` = h (N + 2). The boundary conditions are
  imposed at the last grid node, at h (N + 1.5) (column "boundary node").
- **abs(M - M_ref)** is the raw difference from the sweep's reference case (its last converged row).
  No Richardson extrapolation.
- **omega-equivalent** (M only) is abs(M - M_ref) / (dM/domega), with dM/domega = 1.405 on the
  branch at this omega: the frequency shift that changes M by the same amount. For J use
  dJ/domega = 1.991 (campaign steps omega = 0.704681 and 0.709176; dM/dJ = 0.7055 ≈ omega, as
  the first law requires).
- **order p** (M only) = log2 of the ratio of two consecutive differences (three levels, h halving).
  For J: 3.90 and 3.96.

## Reproduce

    source /opt/intel/oneapi/setvars.sh && uv run tools/domain_study.py run --star w0.7069
    uv run tools/domain_study.py report --star w0.7069 --doc docs/results/domain-truncation-study.md \
        --figure docs/results/figures/domain-truncation.png

Run outputs: `out/studies/domain-truncation/` (not in git).

## Figure

![abs(Delta M) against L, abs(Delta M) against h, and abs(J - J_inf) against L](figures/domain-truncation.png)

## Tables

### domain_h0.125 (reference: h0.125_N254, L = 32, h = 0.125)

| L | boundary node | h | N | Newton iters | M | J | abs(M - M_ref) | abs(J - J_ref) | omega-equivalent (M) | order p (M) | order p (J) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 8 | 7.9375 | 0.125 | 62 | 3 | 1.2710591446 | 1.3222944643 | 3.307e-04 | 1.323e-03 | 2.353e-04 |  |  |
| 12 | 11.9375 | 0.125 | 94 | 3 | 1.2713783482 | 1.3213729744 | 1.146e-05 | 4.016e-04 | 8.153e-06 |  |  |
| 16 | 15.9375 | 0.125 | 126 | 3 | 1.2714068210 | 1.3211311014 | 1.702e-05 | 1.598e-04 | 1.211e-05 |  |  |
| 20 | 19.9375 | 0.125 | 158 | 3 | 1.2714048861 | 1.3210441820 | 1.508e-05 | 7.285e-05 | 1.073e-05 |  |  |
| 24 | 23.9375 | 0.125 | 190 | 3 | 1.2713991385 | 1.3210045181 | 9.335e-06 | 3.319e-05 | 6.644e-06 |  |  |
| 28 | 27.9375 | 0.125 | 222 | 3 | 1.2713939242 | 1.3209835612 | 4.120e-06 | 1.223e-05 | 2.933e-06 |  |  |
| 32 | 31.9375 | 0.125 | 254 | 3 | 1.2713898038 | 1.3209713331 | ref | ref | ref |  |  |

### domain_h0.25 (reference: h0.25_N254, L = 64, h = 0.25)

| L | boundary node | h | N | Newton iters | M | J | abs(M - M_ref) | abs(J - J_ref) | omega-equivalent (M) | order p (M) | order p (J) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 16 | 15.875 | 0.25 | 62 | 4 | 1.2708038766 | 1.3199532677 | 4.155e-06 | 1.735e-04 | 2.957e-06 |  |  |
| 24 | 23.875 | 0.25 | 94 | 3 | 1.2708036340 | 1.3198296366 | 3.912e-06 | 4.987e-05 | 2.785e-06 |  |  |
| 32 | 31.875 | 0.25 | 126 | 3 | 1.2707996076 | 1.3197984410 | 1.139e-07 | 1.868e-05 | 8.106e-08 |  |  |
| 40 | 39.875 | 0.25 | 158 | 3 | 1.2707981325 | 1.3197873417 | 1.589e-06 | 7.578e-06 | 1.131e-06 |  |  |
| 48 | 47.875 | 0.25 | 190 | 3 | 1.2707980976 | 1.3197827053 | 1.624e-06 | 2.942e-06 | 1.156e-06 |  |  |
| 56 | 55.875 | 0.25 | 222 | 3 | 1.2707987491 | 1.3197806447 | 9.724e-07 | 8.809e-07 | 6.921e-07 |  |  |
| 64 | 63.875 | 0.25 | 254 | 3 | 1.2707997215 | 1.3197797638 | ref | ref | ref |  |  |

### domain_h0.5 (reference: h0.5_N254, L = 128, h = 0.5)

| L | boundary node | h | N | Newton iters | M | J | abs(M - M_ref) | abs(J - J_ref) | omega-equivalent (M) | order p (M) | order p (J) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 16 | 15.75 | 0.5 | 30 | 6 | 1.2625202507 | 1.3023434321 | 4.676e-04 | 3.450e-05 | 3.328e-04 |  |  |
| 24 | 23.75 | 0.5 | 46 | 6 | 1.2626033199 | 1.3023009778 | 3.845e-04 | 7.696e-05 | 2.737e-04 |  |  |
| 32 | 31.75 | 0.5 | 62 | 6 | 1.2626631580 | 1.3022916824 | 3.247e-04 | 8.625e-05 | 2.311e-04 |  |  |
| 48 | 47.75 | 0.5 | 94 | 5 | 1.2627570129 | 1.3023053917 | 2.309e-04 | 7.254e-05 | 1.643e-04 |  |  |
| 64 | 63.75 | 0.5 | 126 | 5 | 1.2628257441 | 1.3023240953 | 1.621e-04 | 5.384e-05 | 1.154e-04 |  |  |
| 96 | 95.75 | 0.5 | 190 | 6 | 1.2629217649 | 1.3023551177 | 6.610e-05 | 2.282e-05 | 4.705e-05 |  |  |
| 128 | 127.75 | 0.5 | 254 | 5 | 1.2629878648 | 1.3023779356 | ref | ref | ref |  |  |

### resolution_L16 (reference: h0.0625_N254, L = 16, h = 0.0625)

| L | boundary node | h | N | Newton iters | M | J | abs(M - M_ref) | abs(J - J_ref) | omega-equivalent (M) | order p (M) | order p (J) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 16 | 15.75 | 0.5 | 30 | 6 | 1.2625202507 | 1.3023434321 | 8.926e-03 | 1.886e-02 | 6.353e-03 | 3.78 | 3.90 |
| 16 | 15.875 | 0.25 | 62 | 4 | 1.2708038766 | 1.3199532677 | 6.424e-04 | 1.254e-03 | 4.572e-04 | 3.93 | 3.96 |
| 16 | 15.9375 | 0.125 | 126 | 3 | 1.2714068210 | 1.3211311014 | 3.944e-05 | 7.567e-05 | 2.807e-05 |  |  |
| 16 | 15.9688 | 0.0625 | 254 | 3 | 1.2714462623 | 1.3212067716 | ref | ref | ref |  |  |

### resolution_L32 (reference: h0.125_N254, L = 32, h = 0.125)

| L | boundary node | h | N | Newton iters | M | J | abs(M - M_ref) | abs(J - J_ref) | omega-equivalent (M) | order p (M) | order p (J) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 32 | 31.75 | 0.5 | 62 | 6 | 1.2626631580 | 1.3022916824 | 8.727e-03 | 1.868e-02 | 6.211e-03 | 3.79 | 3.90 |
| 32 | 31.875 | 0.25 | 126 | 3 | 1.2707996076 | 1.3197984410 | 5.902e-04 | 1.173e-03 | 4.201e-04 |  |  |
| 32 | 31.9375 | 0.125 | 254 | 3 | 1.2713898038 | 1.3209713331 | ref | ref | ref |  |  |

## Numbers side by side

- **J (clean observable).** The domain error falls off as L^-3: a fit J_inf + A L^-3 gives A = 0.72 (h = 0.25, L = 16–64) and free-exponent fits from triples give p = 2.73–3.00 for J in the h = 0.125 and h = 0.25 sweeps. At the production grid (L = 16, h = 0.125) the domain error is 1.7e-4 (omega-equivalent 8.7e-5). The raw L = 16 vs L = 32 difference is 1.6e-4, because the L = 32 reference still carries about 2.2e-5.
- **J resolution error** at h = 0.125: 8.4e-5 (Richardson at L = 32, order p = 3.90, from the h = 0.25 to 0.125 change at L = 32). **J domain / resolution ≈ 2.1e0.** The domain error equals the resolution error at L ≈ 20 (h = 0.125) and L ≈ 8 (h = 0.25); L = 24 gives 5.2e-5. At L = 16 the h-dependence (7.6e-5, orders 3.90 and 3.96) is consistent with the interior error at L = 32, 8.4e-5 (order 3.90).
- **M.** The L = 16 vs L = 32 difference is 1.7e-5 at h = 0.125 but 4.3e-6 at h = 0.25 (discrepancy 1.3e-5). **Bound: |M domain error| ≲ 1.7e-5 at L = 16** (the larger of the two differences), against an M interior error of 4.6e-5 at h = 0.125, L = 32 (order 3.79). So M domain / resolution ≲ 3.7e-1. The cross-term test below separates the h-dependent part of the L = 16 vs 32 difference from its h = 0 value.
- **Tail at L = 32.** J: about 2.2e-5. M: spread 1.6e-6 over L = 32–64 at h = 0.25.
- **Boundary-node shift** in the resolution sweep (h·(N + 1.5) moves by h/2 per level): at most 1.4% of the J differences and at most 0.14% of the M differences (worst-case slopes near L = 16). It changes the observed order by ≤ 0.02.

## Cross-term test

Delta_L(h) = M(16) - M(32) (signed), and the same definition for J:

- h = 0.5: ΔM = -1.429e-04, ΔJ = 5.175e-05.
- h = 0.25: ΔM = 4.269e-06, ΔJ = 1.548e-04.
- h = 0.125: ΔM = 1.702e-05, ΔJ = 1.598e-04.
- M: h^4 model fails (observed order q = 3.53); bracket Δ_L(0) ∈ [1.030e-05, 4.974e-05] (from X(16, 0.0625) − X32_inf, X32_inf being X(32, 0.125) plus its L = 32 Richardson correction).
- J: h^4 model fails (observed order q = 4.38); bracket Δ_L(0) ∈ [1.512e-04, 2.269e-04] (from X(16, 0.0625) − X32_inf, X32_inf being X(32, 0.125) plus its L = 32 Richardson correction).

## J power law on each domain sweep

Free fit J = J_inf + A L^-p (profile least squares over p) and fixed fit J_inf + A L^-3, per domain sweep:

| sweep | L range | points | free J_inf | free A | free p | L^-3 fit A |
|---|---|---|---|---|---|---|
| domain_h0.125 | 8–32 | 7 | 1.3209447227 | 0.4969 | 2.84 | 0.6869 |
| domain_h0.25 | 16–64 | 7 | 1.3197763014 | 0.6853 | 2.98 | 0.7246 |
| domain_h0.5 | 16–128 | 7 | 1.3025661261 | -0.0003476 | 0.10 | 0.008553 |
- In domain_h0.5 the J values are non-monotone in L (range 8.625e-05), so the free fit there is degenerate.

## Diagnostics

M_Komar1 (surface) and M_Komar2 (volume) are reported separately; their split is a free quadrature-error estimate. The far-field offsets are monopole fits over L/2 < r < 0.95 L of `sph_log_alpha_f` (C0 + A/r + D/r^3 + E/r^4, with alpha_inf - 1 = expm1(C0)) and `sph_beta_f` (C0 + A/r^3 + B/r^4 + C/r^5). psi_edge/psi_max is max|sph_psi_f| at the last radius over its global maximum (rows above 1e-5 still have matter at the boundary, so no window there is vacuum); GRV2 is the HDF5 virial-identity residual attribute, a free boundary diagnostic:

| case | L | h | M_Komar1 - M_Komar2 | J_Komar1 - J_Komar2 | alpha_inf - 1 | beta_inf | psi_edge/psi_max | GRV2 |
|---|---|---|---|---|---|---|---|---|
| h0.5_N30 | 16 | 0.5 | -4.130e-03 | -7.138e-03 | -4.281e-05 | 2.914e-05 | 1.109e-06 | -6.338e-03 |
| h0.5_N46 | 24 | 0.5 | -4.030e-03 | -6.865e-03 | -1.829e-05 | 6.214e-06 | 1.695e-09 | -5.724e-03 |
| h0.5_N62 | 32 | 0.5 | -4.001e-03 | -6.814e-03 | -9.029e-06 | 2.040e-06 | 3.322e-12 | -5.655e-03 |
| h0.25_N62 | 16 | 0.25 | -6.315e-05 | -2.643e-04 | -4.268e-05 | 2.874e-05 | 7.727e-07 | -2.055e-03 |
| h0.125_N62 | 8 | 0.125 | -5.567e-06 | -2.397e-05 | -5.821e-04 (matter at boundary) | 3.206e-04 (matter at boundary) | 7.103e-04 | -1.972e-02 |
| h0.5_N94 | 48 | 0.5 | -3.982e-03 | -6.791e-03 | -3.079e-06 | 4.177e-07 | 1.815e-17 | -5.705e-03 |
| h0.25_N94 | 24 | 0.25 | -6.139e-05 | -2.546e-04 | -1.846e-05 | 6.222e-06 | 1.195e-09 | -7.045e-04 |
| h0.125_N94 | 12 | 0.125 | -3.714e-06 | -1.764e-05 | -8.004e-05 (matter at boundary) | 8.040e-05 (matter at boundary) | 1.883e-05 | -5.471e-03 |
| h0.5_N126 | 64 | 0.5 | -3.974e-03 | -6.784e-03 | -1.384e-06 | 1.344e-07 | 2.076e-22 | -5.775e-03 |
| h0.25_N126 | 32 | 0.25 | -6.113e-05 | -2.531e-04 | -9.152e-06 | 2.055e-06 | 2.342e-12 | -3.929e-04 |
| h0.125_N126 | 16 | 0.125 | -3.436e-06 | -1.636e-05 | -4.214e-05 | 2.831e-05 | 6.297e-07 | -2.238e-03 |
| h0.25_N158 | 40 | 0.25 | -6.109e-05 | -2.527e-04 | -5.118e-06 | 8.629e-07 | 5.228e-15 | -2.860e-04 |
| h0.125_N158 | 20 | 0.125 | -3.368e-06 | -1.600e-05 | -2.728e-05 | 1.230e-05 | 2.391e-08 | -1.131e-03 |
| h0.5_N190 | 96 | 0.5 | -3.966e-03 | -6.778e-03 | -4.355e-07 | 2.701e-08 | 1.544e-23 | -5.884e-03 |
| h0.25_N190 | 48 | 0.25 | -6.108e-05 | -2.526e-04 | -3.132e-06 | 4.230e-07 | 1.266e-17 | -2.404e-04 |
| h0.125_N190 | 24 | 0.125 | -3.344e-06 | -1.587e-05 | -1.831e-05 | 6.164e-06 | 9.834e-10 | -6.535e-04 |
| h0.25_N222 | 56 | 0.25 | -6.107e-05 | -2.525e-04 | -2.049e-06 | 2.310e-07 | 3.270e-20 | -2.183e-04 |
| h0.125_N222 | 28 | 0.125 | -3.334e-06 | -1.581e-05 | -1.270e-05 | 3.416e-06 | 4.276e-11 | -4.142e-04 |
| h0.5_N254 | 128 | 0.5 | -3.962e-03 | -6.775e-03 | -1.890e-07 | 8.617e-09 | 5.403e-22 | -5.962e-03 |
| h0.25_N254 | 64 | 0.25 | -6.107e-05 | -2.525e-04 | -1.411e-06 | 1.365e-07 | 3.851e-22 | -2.067e-04 |
| h0.125_N254 | 32 | 0.125 | -3.331e-06 | -1.578e-05 | -9.111e-06 | 2.042e-06 | 1.937e-12 | -2.811e-04 |
| h0.0625_N254 | 16 | 0.0625 | -2.123e-07 | -1.025e-06 | -4.185e-05 | 2.809e-05 | 5.676e-07 | -2.381e-03 |

No M estimator here is fundamentally less boundary-sensitive, because the surface and volume Komar integrals move together with L, so the improvement lever is the boundary condition itself (the next asymptotic order for ln alpha and ln a/ln h), not the choice of estimator.

First-law residuals ΔM - omega ΔJ for consecutive domain differences (a pure frequency shift along the branch gives 0):

| sweep | L1 -> L2 | ΔM | ΔJ | ΔM - omega ΔJ |
|---|---|---|---|---|
| domain_h0.125 | 8 -> 12 | -3.192e-04 | 9.215e-04 | -9.706e-04 |
| domain_h0.125 | 12 -> 16 | -2.847e-05 | 2.419e-04 | -1.995e-04 |
| domain_h0.125 | 16 -> 20 | 1.935e-06 | 8.692e-05 | -5.951e-05 |
| domain_h0.125 | 20 -> 24 | 5.748e-06 | 3.966e-05 | -2.229e-05 |
| domain_h0.125 | 24 -> 28 | 5.214e-06 | 2.096e-05 | -9.600e-06 |
| domain_h0.125 | 28 -> 32 | 4.120e-06 | 1.223e-05 | -4.524e-06 |
| domain_h0.25 | 16 -> 24 | 2.426e-07 | 1.236e-04 | -8.715e-05 |
| domain_h0.25 | 24 -> 32 | 4.026e-06 | 3.120e-05 | -1.803e-05 |
| domain_h0.25 | 32 -> 40 | 1.475e-06 | 1.110e-05 | -6.371e-06 |
| domain_h0.25 | 40 -> 48 | 3.485e-08 | 4.636e-06 | -3.243e-06 |
| domain_h0.25 | 48 -> 56 | -6.515e-07 | 2.061e-06 | -2.108e-06 |
| domain_h0.25 | 56 -> 64 | -9.724e-07 | 8.809e-07 | -1.595e-06 |
| domain_h0.5 | 16 -> 24 | -8.307e-05 | 4.245e-05 | -1.131e-04 |
| domain_h0.5 | 24 -> 32 | -5.984e-05 | 9.295e-06 | -6.641e-05 |
| domain_h0.5 | 32 -> 48 | -9.385e-05 | -1.371e-05 | -8.416e-05 |
| domain_h0.5 | 48 -> 64 | -6.873e-05 | -1.870e-05 | -5.551e-05 |
| domain_h0.5 | 64 -> 96 | -9.602e-05 | -3.102e-05 | -7.409e-05 |
| domain_h0.5 | 96 -> 128 | -6.610e-05 | -2.282e-05 | -4.997e-05 |

Mechanism check at h = 0.25 for consecutive pairs with both L ≥ 32: the observed ΔJ against −Δα·ω·dJ/dω, and the observed ΔM − ωΔJ against M·Δα, with Δα the difference of the far-field lapse offsets above (r > L/2 fits) and M the pair mean:

| L1 -> L2 | ΔJ observed | ΔJ predicted | ΔM - omega ΔJ observed | ΔM - omega ΔJ predicted |
|---|---|---|---|---|
| 32 -> 40 | 1.110e-05 | 5.677e-06 | -6.371e-06 | -5.126e-06 |
| 40 -> 48 | 4.636e-06 | 2.795e-06 | -3.243e-06 | -2.524e-06 |
| 48 -> 56 | 2.061e-06 | 1.525e-06 | -2.108e-06 | -1.377e-06 |
| 56 -> 64 | 8.809e-07 | 8.973e-07 | -1.595e-06 | -8.102e-07 |
