# Spread check on the frozen allocation cohorts

Script: `living_network/fah_spread_check.py`.
Outputs: `/Users/lemonsk/Downloads/fah_spread_check_v1/` (`request.json`
with script and input hashes, `results.json`). Read-only analysis of frozen
policy inputs; no labels, predictions, or frozen artifacts were changed.

The reference spread `s` is the generation-1 phase proxy
(`stderr * sqrt(retained work pairs)`), the same quantity the allocation
study used under `variance = s^2 / n`. It is an observed uncertainty at
realized effort, not an intrinsic difficulty.

## Primary cohort (strict campaign test)

| Phase | N | SD(ln s) | CV(s) | (mean s)^2 / mean(s^2) |
|---|---:|---:|---:|---:|
| Complex | 4,684 | 0.309 | 0.310 | 0.9125 |
| Solvent | 4,659 | 0.421 | 0.438 | 0.8389 |

The ratios reproduce the frozen oracle bounds 0.9125 and 0.8389 exactly.
**SD(ln s) is 0.31 for complex and 0.42 for solvent** — near 0.30 and 0.42
as expected.

Quantiles of s (native source units):

| Phase | 0% | 1% | 5% | 25% | 50% | 75% | 95% | 99% | 100% |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Complex | 1.26 | 1.95 | 2.46 | 3.24 | 3.96 | 5.00 | 6.76 | 7.41 | 7.62 |
| Solvent | 0.46 | 0.76 | 1.06 | 1.73 | 2.21 | 2.86 | 4.69 | 5.94 | 7.50 |

### Sensitivity of the oracle ratio

| Variant | Complex | Solvent |
|---|---:|---:|
| Primary | 0.9125 | 0.8389 |
| Without the ten anomalous complex audit cases | 0.9126 | 0.8392 |
| Winsorized at 1%/99% | 0.9133 | 0.8427 |
| Known-reference test cohort, same proxy | 0.8639 | 0.8504 |

The solvent exclusion applies the same ten edge IDs; those edges exist in
both phase cohorts. The oracle bound is insensitive to the anomalies and to
1/99% tail clipping. On the known-reference test cohort (4,267/4,275 test
edges), the complex ratio is lower (more potential allocation benefit),
while the solvent ratio is slightly higher. These cohorts have different
and wider work-count distributions.

## Work-pair counts and estimation noise

Retained work-pair counts for the strict target (generation 1) are nearly
constant: 28–30 in complex (median 30) and 12–30 in solvent (median 30).
The spread shows no relationship to the count on the strict cohort
(Spearman 0.01 complex, −0.04 solvent).

For a sample standard deviation from independent normal observations, the
approximate SD of its log is `1/sqrt(2(n-1)) ≈ 0.13` (n ≈ 30).
Observed values are 0.31 (complex) and 0.42 (solvent): **2.3× and 3.2×
the root-mean-square noise estimate** under that model. Subtracting mean
modeled noise variance from observed log variance gives exploratory
residual SDs of about 0.28 and 0.40.

Thus independent normal-scale noise alone would not explain the observed
dispersion. The BAR-derived proxy is not a sample standard deviation,
however, and retained work pairs need not be independent. This calculation
does not separate true heterogeneity from actual BAR estimation noise
without validating those assumptions.

On the known-reference cohort, counts vary more (30–100 complex, 20–80
solvent) and s correlates positively with the count (Spearman 0.24
complex, 0.32 solvent): edges with more retained work pairs tend to have
larger s. This association does not establish an adaptive sampling policy:
source/protocol differences and the count's explicit role in
`s = stderr * sqrt(n)` can also contribute.

## Generation-0 (early) proxy

The early proxy used as pilot input is much more dispersed in complex:
SD(ln s) = 0.82 versus 0.31 for the generation-1 target. Excluding the ten
anomalous cases drops it to 0.30 — the anomalous near-zero pilot estimates
account for nearly all of the excess. In solvent the early proxy has
SD(ln s) = 0.50 with or without the ten shared edge IDs.

## What this shows

- The oracle bound is stable to removing the ten anomaly-linked records
  or winsorizing the tails. Observed SD(ln s) ≈ 0.31/0.42 exceeds the
  independent-normal approximation of ≈ 0.13.
- Treating these proxies as true spreads under the inverse-effort model,
  the no-pilot, no-floor oracle reduces mean variance by about 9%
  (complex) and 16% (solvent) at equal production effort.

## What it does not show

- That s is an intrinsic edge property. It is estimated at realized effort
  and shares clone histories; the generation-1 proxy inherits those
  dependencies.
- That the `1/sqrt(2(n-1))` normal-scale noise model is the right error
  model for the original BAR work estimates. It is an illustrative
  approximation, not an established lower bound on their noise.
- That similar dispersion holds in other campaigns or protocols; the
  numbers describe these two test cohorts only.
- The early-proxy excess in complex is driven by a small set of anomalous
  pilots, not evidence that generation-0 uncertainty is generally larger.
