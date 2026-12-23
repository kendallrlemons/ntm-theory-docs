# Uniform random selection as a Route 1 control

Script: `living_network/evaluate_fah_random_selection.py`.
Outputs: `/Users/lemonsk/Downloads/fah_random_selection_v1/`.
Protocol and script/input hashes were written to `request.json` before
evaluation. This analysis uses frozen predictions and labels; no model was
trained, mapping recomputed, or simulation launched.

All four available scoring policies select lower-uncertainty historical
edges than uniform random selection. The three learned policies have
similar selected-set means. The hypersphere GNN's stronger overall
prediction metrics do not establish an advantage over descriptor trees
or the hybrid GNN for this particular selection decision.

## Cohort and fixed decision rule

The cohort is the original Route 1 known-reference test set: 7,895 records,
23 source analyses, and 1,215 variable chemistry groups. Four records
with unavailable LOMAP scores are excluded exactly as in the headline
comparison. All evaluated policies use the same records.

Within each source, select `ceil(N_source / 4)` records. This selects
1,980 records overall. The scoring policies choose the lowest values of
their frozen predictions; LOMAP uses difficulty `1 − similarity`.
Ties use ascending SHA-256 of `edge_id`, independent of outcomes.
Uniform random selection samples without replacement within each source,
using exactly the same quota.

The outcome is the pooled mean of selected records' **reported historical
edge standard errors**, in native source units. Sources contribute in
proportion to their selected record counts. This preserves the same source
composition across policies. Records can represent repeated chemistry
under different analyses; they are not necessarily distinct ligands.

The 25% fraction, source stratification, and outcome were retained from
the prior Route 1 analysis rather than selected using these results.

**Missing comparison:** LOMAP-component trees are not included in this run.
Their previously downloaded cluster directory,
`fah_lomap_components_cluster_15594440`, was unavailable locally and the
cluster hostname could not be resolved. The other frozen predictions
remain available. The script accepts the missing
`known_reference_common_predictions.csv` through
`--components_predictions` and requires its cohort to match exactly.
An additional run must use a fresh output directory.

## Random-policy expectation and two sources of variability

Let source j have N_j records, quota k_j, and mean observed uncertainty
mu_j. The expected pooled outcome under random selection is exactly:

```text
E[random selected mean] = sum_j(k_j * mu_j) / sum_j(k_j)
```

This is not necessarily the unweighted average of source means or the
full-cohort mean, because quotas are rounded up within each source.

Two different distributions are reported:

1. **Selection variability on the fixed cohort:** 10,000 random selections,
   seed 1729. Their central 95% range describes how different random draws
   perform on these same records. It is not a confidence interval.
2. **Chemistry-group bootstrap intervals:** 1,000 paired draws, seed 42,
   using the existing variable-group resampling with established
   references fixed. Each draw repeats ranked selection and recomputes
   the random policy's analytic expectation. This isolates group-resampling
   uncertainty without adding random-policy Monte Carlo noise.

Random-policy results on the fixed cohort:

| Quantity | Value |
|---|---:|
| Exact expected selected mean | 0.492873 |
| Monte Carlo mean | 0.492880 |
| Exact SD across random selections | 0.003543 |
| Monte Carlo SD | 0.003500 |
| Monte Carlo standard error of the mean | 0.0000354 |
| Central 95% of random selections | [0.486147, 0.499767] |
| 95% chemistry-group interval for the expected mean | [0.458605, 0.532678] |

The exact selection variance uses the finite-population correction within
each source. The narrow random-draw range and wider chemistry-group
interval describe different uncertainties and should not be interchanged.

## Results

Square brackets below are 95% chemistry-group percentile bootstrap
intervals. A negative paired difference favors the scoring policy over
random selection in expectation.

| Policy | Mean selected uncertainty | Difference from random expectation | Percent lower than random expectation |
|---|---:|---:|---:|
| Uniform random, expectation | 0.4929 [0.4586, 0.5327] | reference | reference |
| LOMAP | 0.4182 [0.3817, 0.4618] | −0.0747 [−0.1046, −0.0425] | 15.2% [8.7%, 21.1%] |
| Descriptor trees | 0.3694 [0.3486, 0.4113] | −0.1235 [−0.1449, −0.0900] | 25.0% [18.9%, 28.5%] |
| Hybrid GNN | 0.3677 [0.3478, 0.4090] | −0.1251 [−0.1497, −0.0907] | 25.4% [19.0%, 29.2%] |
| Hypersphere GNN | 0.3686 [0.3485, 0.3999] | −0.1242 [−0.1515, −0.0898] | 25.2% [19.1%, 29.4%] |

The percentage is a reduction in **mean selected reported standard
error**, not variance or computation time.

Secondary paired comparisons:

| Difference | Selected-mean difference [95% interval] |
|---|---:|
| Hypersphere minus LOMAP | −0.04955 [−0.07753, −0.02323] |
| Hypersphere minus descriptor trees | −0.00078 [−0.01532, 0.00668] |
| Hypersphere minus hybrid GNN | 0.00090 [−0.01229, 0.00777] |

Thus LOMAP beats random selection despite its weak pooled Spearman
correlation in the original prediction table. Global prediction ranking
and selecting the easiest quarter within each source are different
evaluation questions.

The hypersphere advantage over LOMAP reproduces the original Route 1
result. Its differences from descriptor trees and the hybrid GNN include
zero. This does not establish equivalence, but it does not demonstrate
additional selection benefit from hypersphere over those methods either.

![Random selection comparison](fah_random_selection.svg)

[PNG version for slides](fah_random_selection.png). Black/blue bars show
chemistry-group intervals; the orange segment shows the random policy's
central 95% selection range on the fixed cohort.

## Verification and reproducibility

The script checks identity, target, and group alignment between frozen GNN
files, reproduces both original Route 1 selected means and their bootstrap
intervals, and checks that input hashes remain unchanged. All 1,000
bootstrap draws are valid. Synthetic tests cover exact random moments
against exhaustive subset enumeration, multiplicities and omitted sources,
ranked selection against expanded records, outcome-independent ties, and
paired identical policies.

The output directory contains:

- `request.json` and `results.json`;
- `selected_records.csv` with each policy's membership;
- `per_source.csv` with candidate counts, quotas, and selected means;
- `bootstrap_replicates.csv` and `random_draws.csv`;
- `random_selection.png` and `random_selection.svg`.

Reproduce with a fresh directory:

```bash
python living_network/evaluate_fah_random_selection.py \
  --artifact_root /Users/lemonsk/Downloads \
  --output_dir /Users/lemonsk/Downloads/fah_random_selection_NEW
```

When the component predictions are restored, add:

```text
--components_predictions /path/to/known_reference_common_predictions.csv
```

## What this shows

On these familiar reference networks, using LOMAP or the available learned
models improves historical edge prioritization over blind selection.
The learned policies select records with about 25% lower mean reported
uncertainty than random selection, compared with about 15% for LOMAP.
There is no demonstrated hypersphere advantage over the other two evaluated
learned policies for the fixed quarter-selection decision.

## What it does not show

This is equal-count selection, not equal simulation effort or compute cost.
It does not establish compute savings, identify a better anchor for the
same ligand, or measure prospective network-level uncertainty reduction.
The target reflects historical realized effort and estimator limitations.
Bootstrap intervals condition on the fixed models and established source
networks; they do not include training-seed or unseen-campaign variability.
Intervals are unadjusted across comparisons. The missing LOMAP-component
baseline prevents a conclusion about incremental decision value relative
to that stronger baseline.
