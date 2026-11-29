"""LOMAP-components baseline: decompose the frozen LOMAP score into its rules.

Maps each unique structure pair with the same LomapAtomMapper settings as
the frozen benchmark (time=5, threed=False, max3d=0.0, shift=False), records
the mapping size, atom counts, and every default_lomap_score rule term.
Fits the same validation-selected gradient-boosted model grid on the frozen
edge-task splits plus a monotone isotonic control on the LOMAP score itself.
Evaluated with the paired dyadic scaffold-group bootstrap. Writes a fresh
output directory.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import math
from pathlib import Path
import shutil

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.isotonic import IsotonicRegression
from scipy.stats import spearmanr

from rbfe_artifacts import file_hash

SEED = 42
RULES = ["ecr", "mncar", "mcsr", "atomic_number", "hybridization", "sulfonamides",
         "heterocycles", "transmuting_methyl_into_ring", "transmuting_ring_sizes"]
FEATURES = (["n_mapped_atoms", "mcs_ratio", "n_atoms_a", "n_atoms_b",
             "n_heavy_a", "n_heavy_b"] + RULES)


def predict_finite(model, scores):
    """Preserve unavailable mappings as NaN; never impute an isotonic score."""
    scores = np.asarray(scores, dtype=float)
    prediction = np.full(scores.shape, np.nan)
    finite = np.isfinite(scores)
    if finite.any():
        prediction[finite] = model.predict(scores[finite])
    return prediction


def validate_cache(path, request, all_pairs):
    """Accept only a complete cache with matching input identities and recipe."""
    original = json.loads(path.with_name("request.json").read_text())
    for key in ("mapper", "features"):
        if original[key] != request[key]:
            raise ValueError(f"Cache {key} differs")
    for key, value in request["inputs"].items():
        if original["inputs"][key]["sha256"] != value["sha256"]:
            raise ValueError(f"Cache input differs: {key}")
    seen = set()
    with path.open() as stream:
        for line in stream:
            record = json.loads(line)
            pair = tuple(json.loads(record["pair_key"]))
            if pair in seen:
                raise ValueError(f"Duplicate cached pair: {pair}")
            seen.add(pair)
            values = record["components"]
            if values is not None and not all(
                    np.isfinite(values[key]) for key in FEATURES + ["score"]):
                raise ValueError(f"Invalid cached components: {pair}")
    if seen != set(all_pairs):
        raise ValueError("Cache must contain exactly all requested pairs; partial caches are not supported")


def components_worker(task):
    """Return LOMAP rule components for one pair; None if unmapped."""
    a, b, timeout = task
    try:
        import gufe
        import lomap
        from lomap.gufe_bindings import scorers
        from rdkit import Chem
        from rdkit.Chem import AllChem
    except ImportError as e:
        raise ImportError("requires lomap2 + gufe (conda-forge)") from e

    def _prep(smi):
        m = Chem.MolFromSmiles(smi)
        if m is None:
            return None
        m = Chem.AddHs(m)
        try:
            if AllChem.EmbedMolecule(m, randomSeed=0xC0FFEE) != 0:
                return None
            AllChem.MMFFOptimizeMolecule(m, maxIters=200)
        except Exception:
            return None
        return m

    ma, mb = _prep(a), _prep(b)
    if ma is None or mb is None:
        return (a, b), None
    try:
        mapper = lomap.LomapAtomMapper(time=timeout, threed=False, max3d=0.0, shift=False)
        mapping = next(iter(mapper.suggest_mappings(
            gufe.SmallMoleculeComponent(rdkit=ma),
            gufe.SmallMoleculeComponent(rdkit=mb))), None)
        if mapping is None:
            return (a, b), None
        n_a, n_b = ma.GetNumAtoms(), mb.GetNumAtoms()
        n_mapped = len(mapping.componentA_to_componentB)
        vals = {
            "n_mapped_atoms": n_mapped,
            "mcs_ratio": 2 * n_mapped / (n_a + n_b),
            "n_atoms_a": n_a, "n_atoms_b": n_b,
            "n_heavy_a": ma.GetNumHeavyAtoms(),
            "n_heavy_b": mb.GetNumHeavyAtoms(),
            "ecr": scorers.ecr_score(mapping, 0.1),
            "mncar": scorers.mncar_score(mapping),
            "mcsr": scorers.mcsr_score(mapping),
            "atomic_number": scorers.atomic_number_score(mapping),
            "hybridization": scorers.hybridization_score(mapping),
            "sulfonamides": scorers.sulfonamides_score(mapping),
            "heterocycles": scorers.heterocycles_score(mapping),
            "transmuting_methyl_into_ring": scorers.transmuting_methyl_into_ring_score(mapping),
            "transmuting_ring_sizes": scorers.transmuting_ring_sizes_score(mapping),
        }
        vals["score"] = math.prod(vals[r] for r in RULES)
    except Exception:
        return (a, b), None
    return (a, b), vals


def weighted_rank(x, w):
    _, inverse = np.unique(x, return_inverse=True)
    mass = np.bincount(inverse, weights=w)
    return (np.cumsum(mass) - mass / 2)[inverse]


def weighted_corr(x, y, w):
    x, y = x - np.average(x, weights=w), y - np.average(y, weights=w)
    den = np.sqrt(w @ (x * x) * (w @ (y * y)))
    return (w @ (x * y)) / den if den else np.nan


def wmetrics(y, p, w):
    mask = np.isfinite(y) & np.isfinite(p) & (w > 0)
    y, p, w = y[mask], p[mask], w[mask]
    if len(y) < 3 or w.sum() == 0:
        return {"pearson": np.nan, "spearman": np.nan, "mse": np.nan}
    return {"pearson": weighted_corr(y, p, w),
            "spearman": weighted_corr(weighted_rank(y, w), weighted_rank(p, w), w),
            "mse": float(np.average((y - p) ** 2, weights=w))}


def grouped_bootstrap(frame, columns, repetitions=1000):
    """Absolute metric + paired-difference intervals for every column."""
    groups = sorted(set(frame.resample_group_a) | set(frame.resample_group_b))
    mapping = {g: i for i, g in enumerate(groups)}
    a = frame.resample_group_a.map(mapping).values
    b = frame.resample_group_b.map(mapping).values
    y = frame.target.to_numpy(dtype=float)
    rng = np.random.default_rng(SEED)
    rows = []
    for rep in range(repetitions + 1):
        counts = (np.ones(len(groups), dtype=int) if rep == 0 else
                  rng.multinomial(len(groups), np.full(len(groups), 1 / len(groups))))
        w = counts[a] * np.where(a == b, 1, counts[b])
        if w.sum() == 0:
            continue
        row = {}
        for c in columns:
            m = wmetrics(y, frame[c].to_numpy(dtype=float), w)
            for k, v in m.items():
                row[f"{c}.{k}"] = v
        for c in columns:
            if c == "lomap_components":
                continue
            base = wmetrics(y, frame["lomap_components"].to_numpy(dtype=float), w)
            other = wmetrics(y, frame[c].to_numpy(dtype=float), w)
            for k in ("pearson", "spearman"):
                row[f"diff_{c}_minus_lomap_components.{k}"] = other[k] - base[k]
        rows.append(row)
    df = pd.DataFrame(rows)
    out = {}
    for key in df.columns:
        vals = df[key].iloc[1:].dropna()
        out[key] = {"point": float(df[key].iloc[0]),
                    "ci95": np.quantile(vals, [.025, .975]).tolist() if len(vals) >= 200 else None,
                    "valid_replicates": int(len(vals))}
    return {"chemistry_groups": len(groups), "replicates": repetitions, "statistics": out}


def choose_model(x, frame):
    train, val = frame.split.eq("train").values, frame.split.eq("val").values
    grid = [
        ("hgb15", HistGradientBoostingRegressor(max_leaf_nodes=15, max_iter=100,
                                               early_stopping=False, random_state=SEED)),
        ("hgb31", HistGradientBoostingRegressor(max_leaf_nodes=31, max_iter=100,
                                               early_stopping=False, random_state=SEED)),
        ("rf", RandomForestRegressor(n_estimators=300, min_samples_leaf=5,
                                     max_features=1.0, n_jobs=1, random_state=SEED)),
    ]
    selected, best, search = None, -np.inf, []
    for name, model in grid:
        model.fit(x[train], np.log(frame.loc[train, "target"]))
        prediction = np.exp(model.predict(x[val]))
        rho = spearmanr(frame.loc[val, "target"], prediction).statistic
        search.append({"model": name, "validation_spearman": float(rho) if np.isfinite(rho) else None})
        if np.isfinite(rho) and rho > best:
            best, selected = rho, (name, model)
    if selected is None:
        raise ValueError("No model has a defined validation correlation")
    return selected, search


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--benchmark_dir", type=Path, required=True)
    p.add_argument("--results_root", type=Path, required=True)
    p.add_argument("--output_dir", type=Path, required=True)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--components_cache", type=Path,
                   help="Complete components.jsonl from a prior run; read-only reuse in a fresh output directory")
    args = p.parse_args()
    if args.output_dir.exists():
        raise FileExistsError("Use a fresh output directory")
    inputs = {
        f"{s}_edge_table": args.benchmark_dir / s / "edge.csv"
        for s in ("known_reference", "strict_network")}
    for s in ("known_reference", "strict_network"):
        d = args.results_root / "fah_gnn_results_v1" / s
        inputs[f"{s}_hypersphere_predictions"] = d / "hypersphere" / "edge" / "structure" / "predictions.csv"
        inputs[f"{s}_hybrid_predictions"] = d / "hybrid" / "edge" / "structure" / "predictions.csv"
    request = {
        "version": 1,
        "script_sha256": file_hash(Path(__file__)),
        "inputs": {k: {"path": str(v), "sha256": file_hash(v)} for k, v in inputs.items()},
        "mapper": "LomapAtomMapper(time=5, threed=False, max3d=0.0, shift=False); first suggested mapping",
        "features": FEATURES + ["score(product of rules)"],
        "models": "same validation-selected grid as run_fah_benchmark; isotonic control on train only",
        "bootstrap": "paired dyadic scaffold-group resampling, seed 42, 1000 replicates",
    }
    frames = {s: pd.read_csv(inputs[f"{s}_edge_table"], keep_default_na=False, low_memory=False)
              for s in ("known_reference", "strict_network")}
    all_pairs = sorted({tuple(sorted((r.smi_a, r.smi_b)))
                        for f in frames.values() for r in f.itertuples()})
    if args.components_cache:
        validate_cache(args.components_cache, request, all_pairs)
        request["components_cache"] = {
            "path": str(args.components_cache.resolve()),
            "sha256": file_hash(args.components_cache),
            "request_sha256": file_hash(args.components_cache.with_name("request.json")),
        }
    args.output_dir.mkdir(parents=True)
    temp = args.output_dir / "request.partial"
    temp.write_text(json.dumps(request, indent=2) + "\n")
    temp.replace(args.output_dir / "request.json")

    print(f"{len(all_pairs)} unique pairs to map", flush=True)
    comp_path = args.output_dir / "components.jsonl"
    if args.components_cache:
        shutil.copyfile(args.components_cache, comp_path)
        if file_hash(comp_path) != request["components_cache"]["sha256"]:
            raise ValueError("Cache changed while being copied")
    done = set()
    if comp_path.exists():
        for line in comp_path.open():
            done.add(json.loads(line)["pair_key"])
    pending = [pair for pair in all_pairs if json.dumps(pair) not in done]
    print(f"Reusing {len(done)} cached pairs; {len(pending)} pairs need mapping", flush=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool, comp_path.open("a") as out:
        for i, result in enumerate(pool.map(
                components_worker, [(a, b, 5) for a, b in pending], chunksize=16)):
            pair, vals = result
            out.write(json.dumps({"pair_key": json.dumps(pair), "components": vals}) + "\n")
            if (i + 1) % 200 == 0:
                out.flush()
                print(f"mapped {i + 1}/{len(pending)}", flush=True)
    components = {}
    n_unmapped = 0
    for line in comp_path.open():
        rec = json.loads(line)
        if rec["components"] is None:
            n_unmapped += 1
        components[tuple(json.loads(rec["pair_key"]))] = rec["components"]

    results = {"unique_pairs": len(all_pairs), "unmapped_pairs": n_unmapped, "settings": {}}
    for setting, frame in frames.items():
        hdir = args.results_root / "fah_gnn_results_v1" / setting / "hypersphere" / "edge" / "structure"
        ref = pd.read_csv(hdir / "predictions.csv", low_memory=False)
        hyb = pd.read_csv(inputs[f"{setting}_hybrid_predictions"], low_memory=False)
        hyb = hyb.set_index("edge_id").loc[ref.edge_id]
        def pair_of(r):
            return tuple(sorted((r.smi_a, r.smi_b)))
        x = np.array([[components.get(pair_of(r), {}).get(f, np.nan) if components.get(pair_of(r)) else np.nan
                       for f in FEATURES] for r in frame.itertuples()], dtype=float)
        score = np.array([components[pair_of(r)]["score"] if components.get(pair_of(r)) else np.nan
                          for r in frame.itertuples()])
        difficulty = 1.0 - score
        # Verify recomputed difficulty against the frozen test LOMAP column.
        test_mask = frame.split.eq("test").to_numpy()
        frozen = pd.to_numeric(
            ref.set_index("edge_id").loc[frame.edge_id[test_mask], "lomap"], errors="coerce").to_numpy()
        recomputed = difficulty[test_mask]
        both = np.isfinite(frozen) & np.isfinite(recomputed)
        agreement = {
            "rows": int(both.sum()),
            "exact": float(np.mean(np.isclose(frozen[both], recomputed[both], atol=1e-9))),
            "max_abs_diff": float(np.abs(frozen[both] - recomputed[both]).max()),
            "unmapped_test_rows": int((~np.isfinite(recomputed)).sum())}
        with threadpool_limits(limits=4):
            (chosen, model), search = choose_model(x, frame)
            train_ok = np.isfinite(difficulty[frame.split.eq("train").to_numpy()])
            train_idx = np.where(frame.split.eq("train").to_numpy())[0][train_ok]
            iso = IsotonicRegression(increasing=True, out_of_bounds="clip")
            iso.fit(difficulty[train_idx], frame.target.iloc[train_idx].astype(float))
            frame = frame.copy()
            frame.loc[test_mask, "lomap_components"] = np.exp(model.predict(x[test_mask]))
            frame.loc[test_mask, "lomap_isotonic"] = predict_finite(iso, difficulty[test_mask])
            joblib.dump(model, args.output_dir / f"{setting}_components_model.joblib")
            joblib.dump(iso, args.output_dir / f"{setting}_isotonic.joblib")
        common = frame[frame.split.eq("test")].set_index("edge_id").loc[ref.edge_id].copy()
        common["lomap"] = ref.lomap.values
        common["tree_structure"] = ref.tree_structure.values
        common["hypersphere"] = ref.gnn.values
        common["hybrid"] = hyb.gnn.values
        frozen_common_rows = int(np.isfinite(common.lomap).sum())
        cols = ["lomap", "tree_structure", "hybrid", "hypersphere",
                "lomap_components", "lomap_isotonic"]
        valid = np.isfinite(common[cols]).all(axis=1)
        excluded = common.loc[~valid, cols].isna()
        common = common.loc[valid]
        if len(common) < 3:
            raise ValueError("Too few commonly evaluable test rows")
        common.to_csv(args.output_dir / f"{setting}_common_predictions.csv")
        results["settings"][setting] = {
            "lomap_recompute_agreement": agreement,
            "selection": {"selected": chosen, "candidates": search},
            "common_rows": len(common),
            "frozen_lomap_common_rows": frozen_common_rows,
            "excluded_test_rows": int((~valid).sum()),
            "excluded_missing_by_method": {c: int(excluded[c].sum()) for c in cols},
            "metrics": grouped_bootstrap(common, cols),
        }
    temp = args.output_dir / "results.partial"
    temp.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
    temp.replace(args.output_dir / "results.json")
    print(f"Completed {args.output_dir / 'results.json'}")


if __name__ == "__main__":
    main()
