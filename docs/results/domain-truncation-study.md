# Domain truncation against resolution: one l=1 star

Date: 2026-12-09
Commit: dae765b

The C solver solves one l=1 boson star on several grids. The frequency is held fixed at
omega = 0.7069, so every grid solves for the same physical star. The star is step 120 of
the l=1 runbook campaign (`out/campaigns/runbook-l1`), used as the initial guess.
The observables are the Komar mass M and angular momentum J.

- **L** is the solver's outer radius `rr_inf` = h (N + 2). The boundary conditions are
  imposed at the last grid node, at h (N + 1.5) (column "boundary node").
- **abs(M - M_ref)** is the raw difference from the sweep's reference case (its last row).
  No Richardson extrapolation.
- **omega-equivalent** is abs(M - M_ref) / (dM/domega), with dM/domega = 1.405 on the
  branch at this omega: the frequency shift that changes M by the same amount.
- **order p** = log2 of the ratio of two consecutive differences (three levels, h halving).

## Reproduce

    source /opt/intel/oneapi/setvars.sh && uv run tools/domain_study.py run
    uv run tools/domain_study.py report --doc docs/results/domain-truncation-study.md \
        --figure docs/results/figures/domain-truncation.png

Run outputs: `out/studies/domain-truncation/` (not in git).

## Figure

![abs(Delta M) against L and against h](figures/domain-truncation.png)

## Tables

### domain_h0.125 (reference: h0.125_N254, L = 32, h = 0.125)

| L | boundary node | h | N | Newton iters | M | J | abs(M - M_ref) | abs(J - J_ref) | omega-equivalent | order p |
|---|---|---|---|---|---|---|---|---|---|---|
| 8 | 7.9375 | 0.125 | 62 | 3 | 1.2710591446 | 1.3222944643 | 3.307e-04 | 1.323e-03 | 2.353e-04 |  |
| 12 | 11.9375 | 0.125 | 94 | 3 | 1.2713783482 | 1.3213729744 | 1.146e-05 | 4.016e-04 | 8.153e-06 |  |
| 16 | 15.9375 | 0.125 | 126 | 3 | 1.2714068210 | 1.3211311014 | 1.702e-05 | 1.598e-04 | 1.211e-05 |  |
| 24 | 23.9375 | 0.125 | 190 | 3 | 1.2713991385 | 1.3210045181 | 9.335e-06 | 3.319e-05 | 6.644e-06 |  |
| 32 | 31.9375 | 0.125 | 254 | 3 | 1.2713898038 | 1.3209713331 | ref | ref | ref |  |

### domain_h0.25 (reference: h0.25_N254, L = 64, h = 0.25)

| L | boundary node | h | N | Newton iters | M | J | abs(M - M_ref) | abs(J - J_ref) | omega-equivalent | order p |
|---|---|---|---|---|---|---|---|---|---|---|
| 16 | 15.875 | 0.25 | 62 | 4 | 1.2708038766 | 1.3199532677 | 4.155e-06 | 1.735e-04 | 2.957e-06 |  |
| 32 | 31.875 | 0.25 | 126 | 3 | 1.2707996076 | 1.3197984410 | 1.139e-07 | 1.868e-05 | 8.106e-08 |  |
| 48 | 47.875 | 0.25 | 190 | 3 | 1.2707980976 | 1.3197827053 | 1.624e-06 | 2.942e-06 | 1.156e-06 |  |
| 64 | 63.875 | 0.25 | 254 | 3 | 1.2707997215 | 1.3197797638 | ref | ref | ref |  |

### resolution_L16 (reference: h0.0625_N254, L = 16, h = 0.0625)

| L | boundary node | h | N | Newton iters | M | J | abs(M - M_ref) | abs(J - J_ref) | omega-equivalent | order p |
|---|---|---|---|---|---|---|---|---|---|---|
| 16 | 15.75 | 0.5 | 30 | 6 | 1.2625202507 | 1.3023434321 | 8.926e-03 | 1.886e-02 | 6.353e-03 | 3.78 |
| 16 | 15.875 | 0.25 | 62 | 4 | 1.2708038766 | 1.3199532677 | 6.424e-04 | 1.254e-03 | 4.572e-04 | 3.93 |
| 16 | 15.9375 | 0.125 | 126 | 3 | 1.2714068210 | 1.3211311014 | 3.944e-05 | 7.567e-05 | 2.807e-05 |  |
| 16 | 15.9688 | 0.0625 | 254 | 3 | 1.2714462623 | 1.3212067716 | ref | ref | ref |  |

## Numbers side by side

- Domain error at the production grid (L = 16 against L = 32, h = 0.125): abs(Delta M) = 1.702e-05 (omega-equivalent 1.211e-05).
- Resolution error at the production grid (h = 0.125 against h = 0.0625, L = 16): abs(Delta M) = 3.944e-05 (omega-equivalent 2.807e-05).
- Ratio domain / resolution at the production grid: 0.431.
- Domain error left in an L = 32 reference (L = 32 against L = 64, h = 0.25): abs(Delta M) = 1.139e-07.
- Slope abs(dM/dL) near L = 16 (L = 12 and L = 24 runs, h = 0.125): 1.733e-06. The boundary node of the h = 0.125 and h = 0.0625 runs differs by 0.03125; slope times shift = 5.414e-08.
