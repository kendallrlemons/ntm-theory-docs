"""Verify returned LOMAP-component artifacts without mapping or training."""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

from fah_lomap_components import FEATURES, RULES, grouped_bootstrap
from rbfe_artifacts import file_hash

METHODS = ["lomap", "tree_structure", "hybrid", "hypersphere",
           "lomap_components", "lomap_isotonic"]


def read(path, round_trip=False):
    return pd.read_csv(path, keep_default_na=False, low_memory=False,
                       float_precision="round_trip" if round_trip else None).set_index("edge_id")


def review(run, root):
    request = json.loads((run / "request.json").read_text())
    saved = json.loads((run / "results.json").read_text())
    assert file_hash(Path(__file__).with_name("fah_lomap_components.py")) == request["script_sha256"]
    for entry in request["inputs"].values():
        local = root / Path(entry["path"]).relative_to("/data1/choderaj/lemonsk/FEC_Sandbox")
        assert file_hash(local) == entry["sha256"], local
    components = {}
    for line in (run / "components.jsonl").read_text().splitlines():
        entry = json.loads(line)
        key = tuple(json.loads(entry["pair_key"]))
        assert key not in components
        values = entry["components"]
        if values is not None:
            assert all(np.isfinite(values[k]) for k in FEATURES + ["score"])
            np.testing.assert_allclose(values["score"], math.prod(values[k] for k in RULES),
                                       rtol=1e-12, atol=1e-12)
        components[key] = values
    assert len(components) == saved["unique_pairs"]
    assert sum(v is None for v in components.values()) == saved["unmapped_pairs"]
    summaries, all_pairs = {}, set()
    for setting, result in saved["settings"].items():
        frame = read(root / "fah_benchmark_regen_v1" / setting / "edge.csv")
        pairs = [tuple(sorted(p)) for p in zip(frame.smi_a, frame.smi_b)]
        all_pairs.update(pairs)
        missing = np.array([components[p] is None for p in pairs])
        pred = read(run / f"{setting}_common_predictions.csv", round_trip=True)
        frozen_dir = root / "fah_gnn_results_v1" / setting
        sphere = read(frozen_dir / "hypersphere/edge/structure/predictions.csv")
        hybrid = read(frozen_dir / "hybrid/edge/structure/predictions.csv")
        assert frame.index.is_unique and pred.index.is_unique and sphere.index.is_unique and hybrid.index.is_unique
        assert set(frame.index[frame.split.eq("test")]) == set(sphere.index) == set(hybrid.index)
        expected = sphere.index[pd.to_numeric(sphere.lomap, errors="coerce").notna()]
        assert set(pred.index) == set(expected)
        original = frame.loc[pred.index]
        for column in ("smi_a", "smi_b", "source_sha256", "split",
                       "resample_group_a", "resample_group_b"):
            assert np.array_equal(original[column], pred[column]), column
            assert np.array_equal(sphere.loc[pred.index, column], pred[column]), column
        np.testing.assert_allclose(original.target, pred.target, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(sphere.loc[pred.index, "target"], pred.target, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(hybrid.loc[pred.index, "target"], pred.target, rtol=1e-12, atol=1e-12)
        for c, f, source in (("hypersphere", sphere, "gnn"), ("hybrid", hybrid, "gnn"),
                             ("tree_structure", sphere, "tree_structure"), ("lomap", sphere, "lomap")):
            np.testing.assert_allclose(pred[c], f.loc[pred.index, source].astype(float), rtol=1e-12, atol=1e-12)
        recomputed = np.array([1 - components[tuple(sorted(p))]["score"]
                               for p in zip(pred.smi_a, pred.smi_b)])
        delta = recomputed - pred.lomap.to_numpy()
        assert len(pred) == result["common_rows"]
        assert len(sphere) - len(pred) == result["excluded_test_rows"]
        for c in METHODS:
            point = {"pearson": pearsonr(pred.target, pred[c]).statistic,
                     "spearman": spearmanr(pred.target, pred[c]).statistic,
                     "mse": np.mean((pred.target - pred[c]) ** 2)}
            for m, value in point.items():
                np.testing.assert_allclose(value, result["metrics"]["statistics"][f"{c}.{m}"]["point"],
                                           rtol=1e-10, atol=1e-12)
        reproduced = grouped_bootstrap(pred, METHODS)
        for key, value in reproduced["statistics"].items():
            original_stat = result["metrics"]["statistics"][key]
            assert value["valid_replicates"] == original_stat["valid_replicates"]
            np.testing.assert_allclose(value["ci95"], original_stat["ci95"], rtol=1e-10, atol=1e-12)

        # Supplemental paired MSE differences; the cluster runner saved only
        # paired correlation differences. Use identical group draws here.
        groups = sorted(set(pred.resample_group_a) | set(pred.resample_group_b))
        mapping = {g: i for i, g in enumerate(groups)}
        a, b = (pred[c].map(mapping).to_numpy() for c in ("resample_group_a", "resample_group_b"))
        comparators = ["tree_structure", "hybrid", "hypersphere", "lomap_isotonic"]
        errors = (pred[comparators].to_numpy() - pred.target.to_numpy()[:, None]) ** 2
        errors -= ((pred.lomap_components - pred.target) ** 2).to_numpy()[:, None]
        rng = np.random.default_rng(42)
        draws = []
        for _ in range(1000):
            counts = rng.multinomial(len(groups), np.full(len(groups), 1 / len(groups)))
            w = counts[a] * np.where(a == b, 1, counts[b])
            if np.count_nonzero(w) >= 3:
                draws.append(np.average(errors, weights=w, axis=0))
        mse = {c + "_minus_components": {
            "point": float(errors[:, i].mean()),
            "ci95": np.quantile(np.asarray(draws)[:, i], [.025, .975]).tolist(),
            "valid_replicates": len(draws)} for i, c in enumerate(comparators)}
        summaries[setting] = {
            "common_rows": len(pred),
            "split_counts": frame.split.value_counts().to_dict(),
            "unmapped_by_split": frame.loc[missing, "split"].value_counts().to_dict(),
            "lomap_difference": {
                "rows_exceeding_atol_1e-9": int((np.abs(delta) > 1e-9).sum()),
                "rows_outside_original_np_isclose": int((~np.isclose(recomputed, pred.lomap, atol=1e-9)).sum()),
                "max_abs_diff": float(np.abs(delta).max())},
            "recomputed_lomap": {"pearson": float(pearsonr(pred.target, recomputed).statistic),
                                 "spearman": float(spearmanr(pred.target, recomputed).statistic)},
            "paired_mse_differences": mse,
            "point_estimates_and_saved_intervals_verified": True,
        }
    assert all_pairs == set(components)
    return summaries


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run_dir", type=Path, required=True)
    p.add_argument("--artifact_root", type=Path, required=True)
    p.add_argument("--output_dir", type=Path, required=True)
    args = p.parse_args()
    args.output_dir.mkdir()  # Always fresh; original run is read-only.
    inputs = list(args.run_dir.glob("*.json")) + list(args.run_dir.glob("*common_predictions.csv"))
    inputs += [args.run_dir / "components.jsonl"]
    request = {"script_sha256": file_hash(Path(__file__)),
               "inputs": {str(p): file_hash(p) for p in inputs},
               "supplement": "paired MSE differences; 1000 dyadic draws, seed 42; no fitting"}
    (args.output_dir / "request.json").write_text(json.dumps(request, indent=2) + "\n")
    result = review(args.run_dir, args.artifact_root)
    (args.output_dir / "review.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps(result, indent=2))
