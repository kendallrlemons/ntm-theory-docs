"""Support-score analysis: do frozen hypersphere embeddings flag hard edges?

Inference only; no fitting. For each frozen edge-task checkpoint, every
ligand is embedded once. Per ligand, support = 1 - max cosine similarity to
any training-ligand embedding; a non-learned control uses 1 - max Morgan
(radius 2, 2048 bits) Tanimoto. Pair score = max over the two ligands.
Scores are compared to |log-target residual| of the frozen structure-only
prediction on the test cohort, with the same dyadic group bootstrap as the
headline intervals. Writes a fresh output directory.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from rdkit import Chem, DataStructs
from rdkit.Chem import AllChem

from fah_gnn_models import FahGNN, collate_graphs
from hypersphere_rbfe import smiles_to_graph, batch_graphs
from rbfe_artifacts import file_hash

SEED = 42
FRACTIONS = [1.0, 0.9, 0.75, 0.5, 0.25]


def weighted_rank(x, w):
    _, inverse = np.unique(x, return_inverse=True)
    mass = np.bincount(inverse, weights=w)
    return (np.cumsum(mass) - mass / 2)[inverse]


def weighted_corr(x, y, w):
    x, y = x - np.average(x, weights=w), y - np.average(y, weights=w)
    den = np.sqrt(w @ (x * x) * (w @ (y * y)))
    return (w @ (x * y)) / den if den else np.nan


def weighted_spearman(x, y, w):
    return weighted_corr(weighted_rank(x, w), weighted_rank(y, w), w)


def weighted_auroc(score, ybin, w):
    order = np.argsort(score, kind="stable")
    s, yb, wt = score[order], ybin[order], w[order]
    r = weighted_rank(s, wt)
    wp = wt[yb == 1].sum()
    wn = wt[yb == 0].sum()
    if wp == 0 or wn == 0:
        return np.nan
    # These are weighted midranks (half the tied mass, not 1-based ranks).
    # Remove all positive-positive comparisons, whose total mass is wp²/2.
    return float((wt[yb == 1] @ r[yb == 1] - wp ** 2 / 2) / (wp * wn))


def embed_ligands(smiles, model, batch_size=512):
    graphs = {}
    for smi in smiles:
        g = smiles_to_graph(smi)
        if g is None:
            raise ValueError(f"Ungraphable ligand: {smi}")
        graphs[smi] = g
    keys = sorted(graphs)
    out = {}
    with torch.no_grad():
        for start in range(0, len(keys), batch_size):
            part = keys[start:start + batch_size]
            batch = batch_graphs([graphs[k] for k in part])
            h = model.encoder(batch)
            for k, v in zip(part, h.cpu().double().numpy()):
                out[k] = v
    return out


def morgan_scores(smiles, train_fps):
    fps = {}
    for smi in smiles:
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            raise ValueError(f"Unparseable SMILES: {smi}")
        fps[smi] = AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=2048)
    scores = {}
    for smi, fp in fps.items():
        scores[smi] = 1.0 - max(DataStructs.BulkTanimotoSimilarity(fp, train_fps))
    return scores


def evaluate(pred, score_cols, repetitions=1000):
    y = pred.target.to_numpy(dtype=float)
    g = pred.gnn.to_numpy(dtype=float)
    resid = np.abs(np.log(y) - np.log(g))
    cutoff = np.quantile(resid, 0.75)
    topq = (resid >= cutoff).astype(int)
    groups = sorted(set(pred.resample_group_a) | set(pred.resample_group_b))
    mapping = {g_: i for i, g_ in enumerate(groups)}
    a = pred.resample_group_a.map(mapping).values
    b = pred.resample_group_b.map(mapping).values
    rng = np.random.default_rng(SEED)
    rows = []
    for rep in range(repetitions + 1):
        counts = (np.ones(len(groups), dtype=int) if rep == 0 else
                  rng.multinomial(len(groups), np.full(len(groups), 1 / len(groups))))
        w = counts[a] * np.where(a == b, 1, counts[b])
        if np.count_nonzero(w) < 3 or w.sum() == 0:
            continue
        row = {}
        for c in score_cols:
            s = pred[c].to_numpy(dtype=float)
            row[f"{c}.spearman_resid"] = weighted_spearman(s, resid, w)
            row[f"{c}.auroc_topq"] = weighted_auroc(s, topq, w)
            order = np.lexsort((np.arange(len(s)), s))
            so, yo, go, wo = s[order], y[order], g[order], w[order]
            cw = np.cumsum(wo)
            for f in FRACTIONS:
                keep = cw - wo < f * cw[-1]
                if keep.sum() < 3:
                    row[f"{c}.pearson_retained_{f}"] = np.nan
                    row[f"{c}.mse_retained_{f}"] = np.nan
                    continue
                row[f"{c}.pearson_retained_{f}"] = weighted_corr(yo[keep], go[keep], wo[keep])
                row[f"{c}.mse_retained_{f}"] = np.average((yo[keep] - go[keep]) ** 2,
                                                        weights=wo[keep])
        rows.append(row)
    df = pd.DataFrame(rows)
    out = {}
    for key in df.columns:
        vals = df[key].iloc[1:].dropna()
        out[key] = {"point": float(df[key].iloc[0]),
                    "ci95": np.quantile(vals, [.025, .975]).tolist() if len(vals) >= 200 else None,
                    "valid_replicates": int(len(vals))}
    return out, {"chemistry_groups": len(groups), "residual_top_quartile_cutoff": float(cutoff)}


def run_setting(results_root, benchmark_dir, setting):
    run_dir = results_root / "fah_gnn_results_v1" / setting / "hypersphere" / "edge" / "structure"
    frame = pd.read_csv(benchmark_dir / setting / "edge.csv", keep_default_na=False, low_memory=False)
    train = frame[frame.split.eq("train")]
    train_smiles = sorted(set(train.smi_a) | set(train.smi_b))
    pred = pd.read_csv(run_dir / "predictions.csv", low_memory=False)
    if not pred.split.eq("test").all():
        raise ValueError("Non-test rows in predictions")
    state = torch.load(run_dir / "checkpoint.pt", map_location="cpu", weights_only=False)
    if not state["finished"] or state["best_model"] is None:
        raise ValueError("Unfinished or missing best checkpoint")
    model = FahGNN("hypersphere", pilot=False, **{k: state["config"][k]
                   for k in ("hidden_dim", "embed_dim", "num_layers", "dropout")})
    model.load_state_dict(state["best_model"])
    model.eval()
    test_smiles = sorted(set(pred.smi_a) | set(pred.smi_b))
    emb = embed_ligands(sorted(set(train_smiles) | set(test_smiles)), model)
    train_emb = np.stack([emb[s] for s in train_smiles])
    train_emb /= np.linalg.norm(train_emb, axis=1, keepdims=True)
    train_fps = [AllChem.GetMorganFingerprintAsBitVect(Chem.MolFromSmiles(s), 2, nBits=2048)
                 for s in train_smiles]
    morgan = morgan_scores(test_smiles, train_fps)
    supp, mor = {}, {}
    for smi in test_smiles:
        e = emb[smi] / np.linalg.norm(emb[smi])
        supp[smi] = 1.0 - float((train_emb @ e).max())
        mor[smi] = morgan[smi]
    pred["support_embed"] = [max(supp[a], supp[b]) for a, b in zip(pred.smi_a, pred.smi_b)]
    pred["support_morgan"] = [max(mor[a], mor[b]) for a, b in zip(pred.smi_a, pred.smi_b)]
    ok = np.isfinite(pred.gnn) & np.isfinite(pred.target)
    metrics, meta = evaluate(pred[ok].reset_index(drop=True),
                             ["support_embed", "support_morgan"])
    meta.update({
        "test_rows": len(pred), "evaluated_rows": int(ok.sum()),
        "train_ligands": len(train_smiles), "test_ligands": len(test_smiles),
        "checkpoint_best_epoch": int(state["best_epoch"]) + 1,
        "checkpoint_best_val_spearman": float(state["best_spearman"]),
        "support_distribution": {
            c: {q: float(np.percentile(pred.loc[ok, c], q)) for q in (0, 50, 100)}
            for c in ("support_embed", "support_morgan")}})
    return metrics, meta, pred.loc[ok]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results_root", type=Path, required=True)
    p.add_argument("--benchmark_dir", type=Path, required=True,
                   help="Regenerated v2 benchmark tables (train/test splits)")
    p.add_argument("--output_dir", type=Path, required=True)
    p.add_argument("--scored_dir", type=Path,
                   help="Reevaluate saved scores without embedding or training; write a fresh directory")
    args = p.parse_args()
    if args.output_dir.exists():
        raise FileExistsError("Use a fresh output directory")
    inputs = {}
    for setting in ("known_reference", "strict_network"):
        d = args.results_root / "fah_gnn_results_v1" / setting / "hypersphere" / "edge" / "structure"
        inputs[f"{setting}_predictions"] = d / "predictions.csv"
        inputs[f"{setting}_checkpoint"] = d / "checkpoint.pt"
        inputs[f"{setting}_table"] = args.benchmark_dir / setting / "edge.csv"
        if args.scored_dir:
            inputs[f"{setting}_scores"] = args.scored_dir / f"{setting}_scored.csv"
    if args.scored_dir:
        inputs["previous_request"] = args.scored_dir / "request.json"
        inputs["previous_results"] = args.scored_dir / "results.json"
    request = {
        "version": 2,
        "script_sha256": file_hash(Path(__file__)),
        "inputs": {k: {"path": str(v), "sha256": file_hash(v)} for k, v in inputs.items()},
        "protocol": {
            "embedding": "frozen best-checkpoint hypersphere encoder (L2-normalized); inference only",
            "support_score": "per ligand: 1 - max cosine to training-ligand embeddings; pair: max",
            "control": "per ligand: 1 - max Morgan r2/2048 Tanimoto to training ligands; pair: max",
            "residual": "|ln(target) - ln(frozen gnn prediction)| (model's native log space)",
            "selective": "retain lowest-score fraction; weighted Pearson and MSE in frozen convention",
            "bootstrap": "paired dyadic scaffold-group resampling, seed 42, 1000 replicates",
            "auroc": "weighted midrank positive mass minus total positive mass squared / 2",
            "saved_score_evaluation": bool(args.scored_dir),
        },
    }
    args.output_dir.mkdir(parents=True)
    temp = args.output_dir / "request.partial"
    temp.write_text(json.dumps(request, indent=2) + "\n")
    temp.replace(args.output_dir / "request.json")
    results = {}
    for setting in ("known_reference", "strict_network"):
        if args.scored_dir:
            previous_request = json.loads(inputs["previous_request"].read_text())
            for name in (f"{setting}_predictions", f"{setting}_checkpoint", f"{setting}_table"):
                if previous_request["inputs"][name]["sha256"] != request["inputs"][name]["sha256"]:
                    raise ValueError(f"Saved-score input hash differs: {name}")
            scored = pd.read_csv(inputs[f"{setting}_scores"], float_precision="round_trip")
            pred = pd.read_csv(inputs[f"{setting}_predictions"], float_precision="round_trip")
            if not scored.edge_id.is_unique or not pred.edge_id.is_unique or set(scored.edge_id) != set(pred.edge_id):
                raise ValueError("Saved score identities differ from frozen predictions")
            pred = pred.set_index("edge_id").loc[scored.edge_id]
            for c in ("target", "gnn"):
                np.testing.assert_allclose(scored[c], pred[c], rtol=1e-12, atol=1e-12)
            for c in ("resample_group_a", "resample_group_b"):
                scored[c] = pred[c].to_numpy()
            metrics, scope = evaluate(scored, ["support_embed", "support_morgan"])
            meta = json.loads(inputs["previous_results"].read_text())[setting]["cohort"]
            meta.update(scope)
        else:
            metrics, meta, scored = run_setting(args.results_root, args.benchmark_dir, setting)
        results[setting] = {"cohort": meta, "metrics": metrics}
        scored[["edge_id", "target", "gnn", "support_embed", "support_morgan"]].to_csv(
            args.output_dir / f"{setting}_scored.csv", index=False)
    temp = args.output_dir / "results.partial"
    temp.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
    temp.replace(args.output_dir / "results.json")
    print(f"Completed {args.output_dir / 'results.json'}")


if __name__ == "__main__":
    main()
