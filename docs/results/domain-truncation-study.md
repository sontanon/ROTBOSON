# Domain truncation against resolution: one l=1 star

Date: 2026-12-10
Commit: bebad26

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
- **abs(M - M_ref)** is the raw difference from the sweep's reference case (its last row).
  No Richardson extrapolation.
- **omega-equivalent** (M only) is abs(M - M_ref) / (dM/domega), with dM/domega = 1.405 on the
  branch at this omega: the frequency shift that changes M by the same amount. For J use
  dJ/domega = 1.991 (campaign steps omega = 0.704681 and 0.709176; dM/dJ = 0.7055 ≈ omega, as
  the first law requires).
- **order p** (M only) = log2 of the ratio of two consecutive differences (three levels, h halving).
  For J: 3.90 and 3.96.

## Reproduce

    source /opt/intel/oneapi/setvars.sh && uv run tools/domain_study.py run
    uv run tools/domain_study.py report --doc docs/results/domain-truncation-study.md \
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
| 24 | 23.9375 | 0.125 | 190 | 3 | 1.2713991385 | 1.3210045181 | 9.335e-06 | 3.319e-05 | 6.644e-06 |  |  |
| 32 | 31.9375 | 0.125 | 254 | 3 | 1.2713898038 | 1.3209713331 | ref | ref | ref |  |  |

### domain_h0.25 (reference: h0.25_N254, L = 64, h = 0.25)

| L | boundary node | h | N | Newton iters | M | J | abs(M - M_ref) | abs(J - J_ref) | omega-equivalent (M) | order p (M) | order p (J) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 16 | 15.875 | 0.25 | 62 | 4 | 1.2708038766 | 1.3199532677 | 4.155e-06 | 1.735e-04 | 2.957e-06 |  |  |
| 32 | 31.875 | 0.25 | 126 | 3 | 1.2707996076 | 1.3197984410 | 1.139e-07 | 1.868e-05 | 8.106e-08 |  |  |
| 48 | 47.875 | 0.25 | 190 | 3 | 1.2707980976 | 1.3197827053 | 1.624e-06 | 2.942e-06 | 1.156e-06 |  |  |
| 64 | 63.875 | 0.25 | 254 | 3 | 1.2707997215 | 1.3197797638 | ref | ref | ref |  |  |

### resolution_L16 (reference: h0.0625_N254, L = 16, h = 0.0625)

| L | boundary node | h | N | Newton iters | M | J | abs(M - M_ref) | abs(J - J_ref) | omega-equivalent (M) | order p (M) | order p (J) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 16 | 15.75 | 0.5 | 30 | 6 | 1.2625202507 | 1.3023434321 | 8.926e-03 | 1.886e-02 | 6.353e-03 | 3.78 | 3.90 |
| 16 | 15.875 | 0.25 | 62 | 4 | 1.2708038766 | 1.3199532677 | 6.424e-04 | 1.254e-03 | 4.572e-04 | 3.93 | 3.96 |
| 16 | 15.9375 | 0.125 | 126 | 3 | 1.2714068210 | 1.3211311014 | 3.944e-05 | 7.567e-05 | 2.807e-05 |  |  |
| 16 | 15.9688 | 0.0625 | 254 | 3 | 1.2714462623 | 1.3212067716 | ref | ref | ref |  |  |

## Numbers side by side

- **J (clean observable).** The domain error falls off as L^-3: a fit J_inf + A L^-3 gives A = 0.72 (h = 0.25, L = 16–64) and free-exponent fits give p = 2.8–3.0 in both sweeps. At the production grid (L = 16, h = 0.125) the domain error is 1.7e-4 (omega-equivalent 8.6e-5). The raw L = 16 vs L = 32 difference is 1.6e-4, because the L = 32 reference still carries about 2.2e-5.
- **J resolution error** at h = 0.125, L = 16: 7.6e-5 raw, 8.1e-5 Richardson (p = 3.96). **J domain / resolution ≈ 2.1.** The domain error equals the resolution error at L ≈ 21; L = 24 gives 5.2e-5.
- **M.** The domain error is not resolved by these runs. M(L) is non-monotone in both sweeps, and the L = 16 vs L = 32 difference is 1.7e-5 at h = 0.125 but 4.3e-6 at h = 0.25. That 1.3e-5 discrepancy is an L-dependent resolution error as large as the effect itself. **Bound: |M domain error| ≲ 1.7e-5 at L = 16**, against an M resolution error of 3.9e-5 raw (4.2e-5 Richardson). So M domain / resolution ≲ 0.43. In M the clock-normalisation and frequency-shift effects of the boundary nearly cancel (first law), which is why M is so insensitive.
- **Tail at L = 32.** J: about 2.2e-5. M: below the ±2e-6 floor seen between L = 32 and L = 64 at h = 0.25.
- **Boundary-node shift** in the resolution sweep (h·(N + 1.5) moves by h/2 per level): at most 1.4% of the J differences and below 1% of the M differences (computed maximum 0.14%). It changes the observed order by ≤ 0.02.
