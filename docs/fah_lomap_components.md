# LOMAP-components baseline on the frozen edge benchmark

Script: `living_network/fah_lomap_components.py`.
Cluster outputs: `/Users/lemonsk/Downloads/fah_lomap_components_cluster_15594440/`.
Review script: `living_network/review_fah_lomap_components.py`.
Review outputs: `/Users/lemonsk/Downloads/fah_lomap_components_review_15594440_v2/`.

Learning from LOMAP's separate components substantially improves prediction
on known references. It approaches the hybrid GNN and leaves a smaller,
positive hypersphere advantage. It does not resolve the strict-network
transfer failure.

## Inputs, fitting, and evaluation

The target is the frozen pooled edge standard error at realized sampling
effort, in source units. The component model fits its natural logarithm and
exponentiates predictions for evaluation. This is the structure-only edge
task, not the generation-level pilot proxy.

The regenerated schema-2 tables use the existing deterministic split
procedure. Input-table and frozen-prediction hashes match the cluster
request; returned test identities, targets, chemistry groups, and baseline
predictions were verified against those inputs. Nothing in the frozen
labels or original result directories was changed.

| Setting | Training records | Validation records | Test records | Common evaluated test records |
|---|---:|---:|---:|---:|
| Known reference | 22,686 | 7,544 | 7,899 | 7,895 |
| Strict network | 37,043 | 2,163 | 4,684 | 4,653 |

The mapping uses the existing topological LOMAP recipe:
`LomapAtomMapper(time=5, threed=False, max3d=0.0, shift=False)`, first
suggested mapping, with deterministic embedding and MMFF preparation.
All 29,570 unique pairs were mapped in the cluster run; 94 had no usable
component record. The logs contain nine MCS timeout warnings. The scorer
catches preparation/mapping/scoring failures together, so the 94 failures
cannot all be attributed to timeouts.

The actual tree input has **15 features**:

- Mapped atom count, `2 * mapped_atoms / (atoms_a + atoms_b)`, endpoint
  atom counts including hydrogens, and endpoint heavy-atom counts.
- LOMAP's nine rule values: electrostatic, minimum common atom count,
  MCS, atomic number, hybridization, sulfonamides, heterocycles,
  methyl-to-ring, and ring-size changes.

These are extracted from the mapping and
`lomap.gufe_bindings.scorers`, not the descriptor-tree feature set.
Mapped counts and the mapping ratio include hydrogens. The product of
the rule scores is also saved and used for isotonic calibration; despite
its inclusion in the request's feature inventory, it is **not** passed
as a sixteenth tree feature.

Model selection follows the existing benchmark's validation-Spearman
rule and fixed grid: histogram gradient boosting with 15 or 31 leaves
(100 iterations, no early stopping), and a 300-tree random forest
(minimum leaf size 5). Seed is 42. Both settings select the 15-leaf
gradient-boosted model:

| Setting | HGB15 validation Spearman | HGB31 | Random forest |
|---|---:|---:|---:|
| Known reference | 0.6390 | 0.6377 | 0.6193 |
| Strict network | 0.4783 | 0.3870 | 0.2930 |

The isotonic control is fitted on training data only, monotonically
increasing in `1 − LOMAP similarity`, with out-of-range predictions
clipped to the fitted range. It fits the **raw target**, whereas the
component trees fit the log target. It is therefore a calibration control,
not an identical-loss ablation.

Missing mappings remain missing for isotonic prediction. There are
70/31 missing training/validation records in the known-reference setting
and 74/0 in the strict setting. The tree grid receives missing component
values; isotonic training uses only finite scores. Test comparisons use
the same finite intersection for every method. The 4 known-reference and
31 strict exclusions are precisely the existing LOMAP exclusions, so the
cohorts match the headline comparison tables.

## Known-reference results

Estimates with 95% percentile bootstrap intervals:

| Method | Pearson | Spearman | MSE |
|---|---:|---:|---:|
| Frozen LOMAP difficulty | 0.186 [0.051, 0.300] | 0.063 [−0.040, 0.168] | not calibrated |
| Training-only isotonic LOMAP | 0.262 [0.162, 0.359] | 0.132 [0.038, 0.218] | 0.03917 [0.02707, 0.05387] |
| LOMAP-component trees | 0.683 [0.594, 0.733] | 0.691 [0.625, 0.743] | 0.02229 [0.01759, 0.02681] |
| Descriptor trees | 0.665 [0.576, 0.712] | 0.677 [0.616, 0.724] | 0.02376 [0.01725, 0.03037] |
| Hybrid GNN | 0.689 [0.600, 0.735] | 0.690 [0.620, 0.744] | 0.02227 [0.01752, 0.02672] |
| Hypersphere GNN | 0.710 [0.637, 0.747] | 0.716 [0.657, 0.764] | 0.02056 [0.01577, 0.02529] |

The paired comparisons below subtract the LOMAP-component model from
each comparator. Positive correlation differences favor the comparator;
negative MSE differences favor the comparator.

| Comparator minus components | Pearson difference [95% interval] | Spearman difference [95% interval] | MSE difference [95% interval] |
|---|---:|---:|---:|
| Descriptor trees | −0.0181 [−0.0415, 0.0166] | −0.0141 [−0.0341, 0.0101] | 0.00147 [−0.00071, 0.00400] |
| Hybrid GNN | 0.0062 [−0.0152, 0.0299] | −0.0015 [−0.0234, 0.0186] | −0.00001 [−0.00134, 0.00111] |
| Hypersphere GNN | 0.0271 [0.0059, 0.0629] | 0.0250 [0.0038, 0.0465] | −0.00172 [−0.00318, −0.00039] |

The hypersphere advantage remains positive for both correlations and
negative for MSE under paired resampling, but is much smaller than its
advantage over the fixed LOMAP score. The component model and hybrid GNN
have nearly identical point performance; intervals crossing zero do not
establish equivalence. The descriptor comparison also does not establish
a difference.

Calibration of the scalar score alone does not achieve the performance
of the component model. Isotonic regression introduces ties, so its
Spearman correlation can differ from that of the original scalar score
without reversing its ordering.

## Strict held-out network results

| Method | Pearson | Spearman | MSE |
|---|---:|---:|---:|
| Frozen LOMAP difficulty | 0.271 [0.244, 0.303] | 0.327 [0.250, 0.418] | not calibrated |
| Training-only isotonic LOMAP | 0.228 [0.163, 0.310] | 0.278 [0.205, 0.365] | 0.05691 [0.05352, 0.06110] |
| LOMAP-component trees | −0.085 [−0.139, −0.015] | −0.122 [−0.170, −0.062] | 0.03386 [0.03055, 0.03768] |
| Descriptor trees | −0.002 [−0.066, 0.055] | −0.049 [−0.113, 0.017] | 0.02909 [0.02526, 0.03320] |
| Hybrid GNN | 0.008 [−0.045, 0.059] | −0.047 [−0.102, 0.009] | 0.04920 [0.04587, 0.05324] |
| Hypersphere GNN | −0.007 [−0.102, 0.113] | −0.079 [−0.168, 0.038] | 0.03033 [0.02355, 0.03678] |

| Comparator minus components | Pearson difference [95% interval] | Spearman difference [95% interval] | MSE difference [95% interval] |
|---|---:|---:|---:|
| Descriptor trees | 0.0832 [0.0239, 0.1365] | 0.0721 [0.0114, 0.1283] | −0.00477 [−0.00640, −0.00343] |
| Hybrid GNN | 0.0933 [0.0068, 0.1627] | 0.0742 [−0.0058, 0.1421] | 0.01534 [0.01282, 0.01799] |
| Hypersphere GNN | 0.0779 [−0.0317, 0.2152] | 0.0426 [−0.0500, 0.1644] | −0.00352 [−0.00907, 0.00190] |

The component model has negative rank association in this campaign.
Frozen LOMAP exceeds it by 0.4488 Spearman [0.3662, 0.5433].
The isotonic control retains positive association but has higher MSE
than the component model: difference 0.02305 [0.01922, 0.02711].
Ranking and calibration are distinct; neither training-derived model
establishes reliable uncertainty prediction in a new campaign.

## Verification and inference limits

The read-only review verified the run's script hash and all six input
hashes, complete unique-pair cache coverage, products of the nine rules,
returned test identities and frozen baselines. Independent SciPy point
metrics agree, and every saved absolute and paired interval was
reproduced from the returned predictions. Round-trip CSV parsing preserves
ties in the isotonic predictions. Paired MSE intervals, absent from the
cluster JSON, were computed in the separate review directory from the same
fixed predictions and resampling scheme.

There are 1,000 seed-42 bootstrap draws. Known-reference resampling
uses 1,215 variable chemistry groups with established references fixed;
all 1,000 draws are valid. Strict-network dyadic resampling uses 819
endpoint groups; 623 draws are valid because the sole reference can be
omitted. These intervals do not estimate generalization across reference
families, training-seed variability, or model-selection uncertainty.
Comparisons are unadjusted for multiplicity.

Recomputed LOMAP difficulty differs by more than 1e-9 on 65 of 7,895
known-reference rows (maximum absolute difference 0.00907). Its Pearson
and Spearman are 0.18639 and 0.06285, close to the frozen baseline's
0.18623 and 0.06259. Strict scores agree within 1.2e-16, although tiny
floating-point differences affect exact rank ties. Frozen scores were
retained for all baseline comparisons.

The cluster reports LOMAP 3.3.0, gufe 1.13.1, RDKit 2025.9.6,
NumPy 1.26.4, pandas 2.3.3, SciPy 1.17.1, and scikit-learn 1.9.1.
The earlier GNN request records RDKit 2025.9.2 and scikit-learn 1.7.2.
Mapping timeouts and software differences are potential sources of the
score discrepancies; their cause was not isolated. The regenerated tables
were read as fixed inputs, not repartitioned on the cluster.

The cluster JSON also contains MSE values for the uncalibrated LOMAP
score. Those numerical distances compare quantities on different scales
and are intentionally not interpreted as predictive MSE here.

## What this shows

LOMAP's component values and atom-count information contain useful
predictive signal that its fixed combined score does not expose on the
known-reference task. A supervised CPU baseline using those inputs reaches
Spearman 0.691, while the hypersphere GNN reaches 0.716 with a smaller
paired advantage. This strengthens the comparison baseline and narrows the
claim about the GNN's incremental value. Learning from these components
does not repair transfer to the one strict held-out campaign.

## What it does not show

This does not establish that the GNN learns information unavailable to
LOMAP components, that all component features contribute, or that the
hybrid and component models are equivalent. No feature ablation was run.
It does not demonstrate optimal anchor choice, compute savings, or
generalization across independent new campaigns. It evaluates historical
edge uncertainty at realized effort, not an intrinsic spread at fixed
simulation cost.
