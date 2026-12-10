# Domain truncation against resolution: one l=1 star

Date: 2026-12-10
Commit: 9032cc8

The C solver solves one l=1 boson star on several grids, with the coordinate frequency
held fixed at omega = 0.8495.
Up to boundary effects this is the same physical star on every grid.
The Robin outer conditions leave the asymptotic lapse and shift slightly off their flat
values (by about L^-3 and L^-4), so the physical frequency differs between grids by a
tiny amount. That is the main mechanism of the domain error below.
The star is the l=1 runbook campaign solution at omega = 0.849517 (`out/campaigns/runbook-l1/l=1,w=8.49517E-01,dr=1.25000E-01,N=0128`), used as
the initial guess. The observables are the Komar mass M and angular momentum J.

- **L** is the solver's outer radius `rr_inf` = h (N + 2). The boundary conditions are
  imposed at the last grid node, at h (N + 1.5) (column "boundary node").
- **abs(M - M_ref)** is the raw difference from the sweep's reference case (its last converged row).
  No Richardson extrapolation.
- **omega-equivalent** (M only) is abs(M - M_ref) / (dM/domega), with dM/domega = -1.807 on the
  branch at this omega: the frequency shift that changes M by the same amount. For J use
  dJ/domega = -2.122 (campaign steps omega = 0.847409 and 0.851607; dM/dJ = 0.851 ≈ omega, as
  the first law requires).
- **order p** (M only) = log2 of the ratio of two consecutive differences (three levels, h halving).
  For J: 2.86 and 1.62.

## Reproduce

    source /opt/intel/oneapi/setvars.sh && uv run tools/domain_study.py run --star w0.8495
    uv run tools/domain_study.py report --star w0.8495 --doc docs/results/domain-truncation-study-w085.md \
        --figure docs/results/figures/domain-truncation-w085.png

Run outputs: `out/studies/domain-truncation-w085/` (not in git).

## Figure

![abs(Delta M) against L, abs(Delta M) against h, and abs(J - J_inf) against L](figures/domain-truncation-w085.png)

## Tables

### domain_h0.125 (reference: h0.125_N254, L = 32, h = 0.125)

| L | boundary node | h | N | Newton iters | M | J | abs(M - M_ref) | abs(J - J_ref) | omega-equivalent (M) | order p (M) | order p (J) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 12 | 11.9375 | 0.125 | 94 | 3 | 1.2443377014 | 1.2959100101 | 6.571e-03 | 7.356e-03 | 3.636e-03 |  |  |
| 16 | 15.9375 | 0.125 | 126 | 4 | 1.2499252339 | 1.3027043849 | 9.835e-04 | 5.620e-04 | 5.442e-04 |  |  |
| 24 | 23.9375 | 0.125 | 190 | 3 | 1.2507382399 | 1.3031735700 | 1.704e-04 | 9.286e-05 | 9.433e-05 |  |  |
| 32 | 31.9375 | 0.125 | 254 | 4 | 1.2509086883 | 1.3032664273 | ref | ref | ref |  |  |

### domain_h0.25 (reference: h0.25_N254, L = 64, h = 0.25)

| L | boundary node | h | N | Newton iters | M | J | abs(M - M_ref) | abs(J - J_ref) | omega-equivalent (M) | order p (M) | order p (J) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 16 | 15.875 | 0.25 | 62 | 4 | 1.2498857356 | 1.3026543731 | 1.125e-03 | 6.688e-04 | 6.227e-04 |  |  |
| 24 | 23.875 | 0.25 | 94 | 3 | 1.2507304561 | 1.3031627207 | 2.804e-04 | 1.605e-04 | 1.552e-04 |  |  |
| 32 | 31.875 | 0.25 | 126 | 4 | 1.2509027264 | 1.3032572946 | 1.082e-04 | 6.589e-05 | 5.986e-05 |  |  |
| 48 | 47.875 | 0.25 | 190 | 7 | 1.2509900875 | 1.3033100437 | 2.080e-05 | 1.314e-05 | 1.151e-05 |  |  |
| 64 | 63.875 | 0.25 | 254 | 6 | 1.2510108916 | 1.3033231881 | ref | ref | ref |  |  |

### domain_h0.5 (reference: h0.5_N126, L = 64, h = 0.5)

| L | boundary node | h | N | Newton iters | M | J | abs(M - M_ref) | abs(J - J_ref) | omega-equivalent (M) | order p (M) | order p (J) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 16 | 15.75 | 0.5 | 30 | 4 | 1.2496968004 | 1.3022915506 | 1.237e-03 | 9.044e-04 | 6.844e-04 |  |  |
| 32 | 31.75 | 0.5 | 62 | 6 | 1.2508190187 | 1.3031182569 | 1.145e-04 | 7.765e-05 | 6.334e-05 |  |  |
| 64 | 63.75 | 0.5 | 126 | 7 | 1.2509334771 | 1.3031959057 | ref | ref | ref |  |  |
| 128 | 127.75 | 0.5 | 254 | did not converge | | | | | | | |

### resolution_L16 (reference: h0.0625_N254, L = 16, h = 0.0625)

| L | boundary node | h | N | Newton iters | M | J | abs(M - M_ref) | abs(J - J_ref) | omega-equivalent (M) | order p (M) | order p (J) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 16 | 15.75 | 0.5 | 30 | 4 | 1.2496968004 | 1.3022915506 | 2.437e-04 | 4.291e-04 | 1.349e-04 | 2.26 | 2.86 |
| 16 | 15.875 | 0.25 | 62 | 4 | 1.2498857356 | 1.3026543731 | 5.479e-05 | 6.631e-05 | 3.032e-05 | 1.37 | 1.62 |
| 16 | 15.9375 | 0.125 | 126 | 4 | 1.2499252339 | 1.3027043849 | 1.530e-05 | 1.630e-05 | 8.465e-06 |  |  |
| 16 | 15.9688 | 0.0625 | 254 | 4 | 1.2499405294 | 1.3027206871 | ref | ref | ref |  |  |

### resolution_L32 (reference: h0.125_N254, L = 32, h = 0.125)

| L | boundary node | h | N | Newton iters | M | J | abs(M - M_ref) | abs(J - J_ref) | omega-equivalent (M) | order p (M) | order p (J) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 32 | 31.75 | 0.5 | 62 | 6 | 1.2508190187 | 1.3031182569 | 8.967e-05 | 1.482e-04 | 4.962e-05 | 3.81 | 3.93 |
| 32 | 31.875 | 0.25 | 126 | 4 | 1.2509027264 | 1.3032572946 | 5.962e-06 | 9.133e-06 | 3.299e-06 |  |  |
| 32 | 31.9375 | 0.125 | 254 | 4 | 1.2509086883 | 1.3032664273 | ref | ref | ref |  |  |

## Numbers side by side

- **J (clean observable).** The domain error falls off as L^-3: a fit J_inf + A L^-3 gives A = -2.79 (h = 0.25, L = 16–64) and free-exponent fits from triples give p = 2.7–3.7 in the h = 0.125 and h = 0.25 sweeps. At the production grid (L = 16, h = 0.125) the domain error is 6.5e-4 (omega-equivalent 3.1e-4). The raw L = 16 vs L = 32 difference is 5.6e-4, because the L = 32 reference still carries about 8.5e-5.
- **J resolution error** at h = 0.125, L = 16: 1.6e-5 raw, 2.4e-5 Richardson (p = 1.62). **J domain / resolution ≈ 26.9.** The domain error equals the resolution error at L ≈ 49; L = 24 gives 2.0e-4.
- **M.** The L = 16 vs L = 32 difference is 9.8e-4 at h = 0.125 but 1.0e-3 at h = 0.25 (discrepancy 3.4e-5). **Bound: |M domain error| ≲ 1.0e-3 at L = 16** (the larger of the two differences), against an M resolution error of 1.5e-5 raw (2.5e-5 Richardson). So M domain / resolution ≲ 66.49. The cross-term test below separates the h-dependent part of the L = 16 vs 32 difference from its h = 0 value.
- **Tail at L = 32.** J: about 8.5e-5. M: spread 1.1e-4 over L = 32–64 at h = 0.25.
- **Boundary-node shift** in the resolution sweep (h·(N + 1.5) moves by h/2 per level): at most 24.5% of the J differences and at most 20.76% of the M differences (worst-case slopes near L = 16). It changes the observed order by ≤ 0.35.
- **Dilute vs compact (J at L = 16).** The J domain error at L = 16, by the same h = 0.125 L^-3-fit definition as the first bullet, is 6.5e-4 for omega = 0.8495 and 1.7e-4 for omega = 0.7069, a ratio of 3.8x, against about 15x predicted from (star size / L)^3 scaling in the follow-up spec.
- Did not converge: h0.5_N254.

## Cross-term test

Delta_L(h) = M(16) - M(32) (signed), and the same definition for J:

- h = 0.5: ΔM = -1.122e-03, ΔJ = -8.267e-04.
- h = 0.25: ΔM = -1.017e-03, ΔJ = -6.029e-04.
- h = 0.125: ΔM = -9.835e-04, ΔJ = -5.620e-04.
- Fit Δ_L(h) = Δ_L(0) + c h^4 (least squares over the available h): M: Δ_L(0) = -9.956e-04, c = -2.039e-03 (max residual 1.343e-05); J: Δ_L(0) = -5.737e-04, c = -4.061e-03 (max residual 1.340e-05).

## J power law on each domain sweep

Free fit J = J_inf + A L^-p (profile least squares over p) and fixed fit J_inf + A L^-3, per domain sweep:

| sweep | L range | points | free J_inf | free A | free p | L^-3 fit A |
|---|---|---|---|---|---|---|
| domain_h0.125 | 16–32 | 3 | 1.3033182727 | -12.04 | 3.56 | -2.66 |
| domain_h0.25 | 16–64 | 5 | 1.3033256490 | -9.206 | 3.44 | -2.794 |
| domain_h0.5 | 16–64 | 3 | 1.3032038664 | -11.8 | 3.41 | -3.804 |
- Excluded from these fits: h0.125_N94 (the row expected to be poor, where the matter tail still reaches the boundary).

## Diagnostics

M_Komar1 (surface) and M_Komar2 (volume) are reported separately; their split is a free quadrature-error estimate. The far-field offsets are monopole fits over 6 < r < 0.95 L of `sph_log_alpha_f` (C0 + A/r + D/r^3 + E/r^4, with alpha_inf - 1 = expm1(C0)) and `sph_beta_f` (C0 + A/r^3 + B/r^4 + C/r^5):

| case | L | h | M_Komar1 - M_Komar2 | J_Komar1 - J_Komar2 | alpha_inf - 1 | beta_inf |
|---|---|---|---|---|---|---|
| h0.5_N30 | 16 | 0.5 | -8.427e-05 | -3.425e-04 | -2.096e-03 | 2.133e-05 |
| h0.5_N62 | 32 | 0.5 | -3.933e-05 | -7.534e-05 | -5.788e-04 | -1.075e-06 |
| h0.25_N62 | 16 | 0.25 | -4.553e-06 | -1.654e-05 | -2.044e-03 | 2.180e-05 |
| h0.25_N94 | 24 | 0.25 | -2.736e-06 | -6.362e-06 | -1.024e-03 | 1.205e-06 |
| h0.125_N94 | 12 | 0.125 | -3.574e-07 | -1.844e-06 | -2.112e-03 | 8.887e-05 |
| h0.5_N126 | 64 | 0.5 | -3.714e-05 | -6.046e-05 | -1.702e-04 | -8.761e-07 |
| h0.25_N126 | 32 | 0.25 | -2.444e-06 | -4.561e-06 | -6.010e-04 | -1.105e-06 |
| h0.125_N126 | 16 | 0.125 | -2.667e-07 | -9.183e-07 | -1.997e-03 | 2.208e-05 |
| h0.25_N190 | 48 | 0.25 | -2.343e-06 | -3.894e-06 | -2.917e-04 | -1.207e-06 |
| h0.125_N190 | 24 | 0.125 | -1.678e-07 | -3.797e-07 | -1.035e-03 | 1.228e-06 |
| h0.25_N254 | 64 | 0.25 | -2.327e-06 | -3.782e-06 | -1.825e-04 | -9.167e-07 |
| h0.125_N254 | 32 | 0.125 | -1.518e-07 | -2.804e-07 | -6.089e-04 | -1.094e-06 |
| h0.0625_N254 | 16 | 0.0625 | -1.614e-08 | -5.411e-08 | -1.974e-03 | 2.220e-05 |

No M estimator here is fundamentally less boundary-sensitive, because the surface and volume Komar integrals move together with L, so the improvement lever is the boundary condition itself (the next asymptotic order for ln alpha and ln a/ln h), not the choice of estimator.

First-law residuals ΔM - omega ΔJ for consecutive domain differences (a pure frequency shift along the branch gives 0):

| sweep | L1 -> L2 | ΔM | ΔJ | ΔM - omega ΔJ |
|---|---|---|---|---|
| domain_h0.125 | 12 -> 16 | -5.588e-03 | -6.794e-03 | 1.843e-04 |
| domain_h0.125 | 16 -> 24 | -8.130e-04 | -4.692e-04 | -4.144e-04 |
| domain_h0.125 | 24 -> 32 | -1.704e-04 | -9.286e-05 | -9.157e-05 |
| domain_h0.25 | 16 -> 24 | -8.447e-04 | -5.083e-04 | -4.129e-04 |
| domain_h0.25 | 24 -> 32 | -1.723e-04 | -9.457e-05 | -9.193e-05 |
| domain_h0.25 | 32 -> 48 | -8.736e-05 | -5.275e-05 | -4.255e-05 |
| domain_h0.25 | 48 -> 64 | -2.080e-05 | -1.314e-05 | -9.638e-06 |
| domain_h0.5 | 16 -> 32 | -1.122e-03 | -8.267e-04 | -4.199e-04 |
| domain_h0.5 | 32 -> 64 | -1.145e-04 | -7.765e-05 | -4.850e-05 |
