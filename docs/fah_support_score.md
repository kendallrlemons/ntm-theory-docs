# Support score: do frozen embeddings flag unreliable predictions?

Script: `living_network/fah_support_score.py`.
Original scores: `/Users/lemonsk/Downloads/fah_support_score_v1/`
(`request.json` with script and input hashes declared before running,
per-edge `*_scored.csv`).
Corrected statistics: `/Users/lemonsk/Downloads/fah_support_score_auroc_review_v2/`
(`request.json`, `results.json`). Inference used frozen best-epoch checkpoints;
the corrected evaluation reused saved scores, with no embedding or model
refitting and no label changes.

The original AUROC calculation incorrectly subtracted within-record
positive mass rather than all positive-positive comparison mass. Those
original AUROCs are superseded. The corrected weighted-midrank formula
subtracts `W_positive^2 / 2` before dividing by
`W_positive * W_negative`. It was checked against scikit-learn with ties,
unequal weights, zero-weight records, and perfect and reversed rankings.
Residual-Spearman and selective-prediction point estimates are unchanged.

## Protocol

For each edge-task checkpoint (`known_reference`, `strict_network`):

- Embed every ligand with the frozen hypersphere encoder (L2-normalized,
  128-d). Training ligands are the unique endpoints of the frozen train
  split (12,006 / 17,319 ligands).
- **Support (learned):** per ligand, `1 - max cosine` to any training
  embedding; pair score = max over the two ligands.
- **Support (Morgan control):** `1 - max Tanimoto` (radius 2, 2048 bits)
  to the training ligands; pair score = max.
- Residual = `|ln(target) - ln(frozen prediction)|`, the model's native
  log-target scale (the stored `gnn` column is on the raw target scale).
- Intervals: the same paired dyadic scaffold-group bootstrap as the
  headline analysis (seed 42, 1,000 draws). Strict-network draws that omit
  the held-out reference yield fewer valid replicates (621/1,000).
- The top-quartile error cutoff is computed once on each full test
  cohort and held fixed during resampling. This is a retrospective error
  diagnostic, not a validation-selected deployment threshold. Support
  scores do not use test labels.

## Results

### Association with absolute residual

| Cohort | Score | Spearman vs \|resid\| | AUROC (top-quartile \|resid\|) |
|---|---|---:|---:|
| Known reference (7,899) | Learned embedding | 0.212 [0.155, 0.260] | 0.630 [0.590, 0.661] |
| Known reference | Morgan control | 0.236 [0.188, 0.279] | 0.642 [0.610, 0.674] |
| Strict network (4,684) | Learned embedding | 0.105 [0.044, 0.164] | 0.574 [0.535, 0.611] |
| Strict network | Morgan control | −0.093 [−0.160, −0.010] | 0.437 [0.394, 0.488] |

### Selective prediction (retain lowest-score fraction)

| Cohort | Score | 1.00 | 0.75 | 0.50 | 0.25 |
|---|---|---:|---:|---:|---:|
| Known ref — Pearson | Learned | 0.710 | 0.734 | 0.697 | 0.702 |
| Known ref — MSE | Learned | 0.0206 | 0.0162 | 0.0133 | 0.0138 |
| Known ref — Pearson | Morgan | 0.710 | 0.721 | 0.667 | 0.675 |
| Known ref — MSE | Morgan | 0.0206 | 0.0175 | 0.0140 | 0.0130 |
| Strict — Pearson | Learned | −0.011 | −0.027 | −0.050 | −0.097 |
| Strict — MSE | Learned | 0.0302 | 0.0256 | 0.0260 | 0.0191 |
| Strict — Pearson | Morgan | −0.011 | 0.026 | 0.112 | 0.177 |
| Strict — MSE | Morgan | 0.0302 | 0.0287 | 0.0299 | 0.0277 |

Point estimates; per-fraction bootstrap intervals are in
`results.json` and include zero for the strict-campaign Pearson entries.

## Interpretation

- On known references, both support scores have modest error-flagging
  association (AUROC 0.63–0.64). The Morgan control has slightly higher
  point performance. This does not establish a difference or prove that
  the learned score adds no complementary information.
- Dropping the least-supported quarter by the learned score raises
  Pearson by about 0.02 and cuts MSE by about 21%. Further filtering does
  not improve Pearson monotonically.
- On the strict campaign the learned score's AUROC is only 0.574 and its
  residual rank correlation is weak (0.105). The Morgan control has
  negative association with error and AUROC below 0.5 for the prespecified
  higher-score-means-higher-error direction. Its direction was not reversed
  after inspecting test outcomes.
- Selective prediction does not rescue the strict-network failure:
  keeping the best-supported edges does not turn the correlation
  positive for the learned score.

## What this shows

- Frozen embedding distance has modest association with error magnitude
  on familiar reference chemistry, without additional fitting.
- The non-learned Morgan control performs similarly on known references.
  Learned support retains a weak positive association on the strict
  campaign, where the Morgan direction fails.

## What it does not show

- That either score is a reliable deployment gate or rescues the
  structure predictor in a new campaign. These retrospective associations
  do not validate a decision threshold.
- Any causal read on selective-prediction gains: retained cohorts differ
  in chemistry and source mix, not just in score.
- Training-seed or between-campaign variability; intervals condition on
  the fixed checkpoints and the available chemistry groups.
- Whether a different support notion (density, k-NN distance, ensemble
  disagreement) would do better; only the two frozen, prespecified scores
  were evaluated.

To reproduce the corrected statistics without model inference:

```bash
python living_network/fah_support_score.py \
  --results_root /Users/lemonsk/Downloads \
  --benchmark_dir /Users/lemonsk/Downloads/fah_benchmark_regen_v1 \
  --scored_dir /Users/lemonsk/Downloads/fah_support_score_v1 \
  --output_dir /Users/lemonsk/Downloads/fah_support_score_review_NEW
```

Use a fresh output directory. The previous results are preserved for
provenance; use the corrected directory for AUROC interpretation.
