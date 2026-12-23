"""Route 1: frozen within-source quarter selection versus uniform random choice.

No fitting. Random-selection expectation is analytic within each paired
chemistry-group bootstrap draw. Separate Monte Carlo draws describe the
random policy's variability on the fixed cohort, not confidence intervals.
"""
import argparse
import hashlib
from importlib.metadata import version
import json
from pathlib import Path

import numpy as np
import pandas as pd

from fah_headline_intervals import selection
from rbfe_artifacts import file_hash

BOOTSTRAPS = 1000
BOOTSTRAP_SEED = 42
RANDOM_DRAWS = 10000
RANDOM_SEED = 1729
LABELS = {
    "random_expected": "Uniform random (expectation)",
    "lomap": "LOMAP",
    "lomap_components": "LOMAP-component trees",
    "tree_structure": "Descriptor trees",
    "hybrid": "Hybrid GNN",
    "hypersphere": "Hypersphere GNN",
}


def random_moments(y, w, sources):
    """Exact pooled mean and variance for source-stratified sampling.

    Integer weights represent repeated records in a bootstrap population.
    Each source contributes ceil(population_size / 4) selections without
    replacement. Selections are independent between sources.
    """
    total = variance = 0.
    selected = 0
    for idx in sources:
        weights = w[idx]
        n = int(weights.sum())
        if not n:
            continue
        k = (n + 3) // 4
        mean = np.average(y[idx], weights=weights)
        total += k * mean
        selected += k
        if n > 1:
            sample_variance = np.sum(weights * (y[idx] - mean) ** 2) / (n - 1)
            variance += k * (1 - k / n) * sample_variance
    if not selected:
        raise ValueError("Empty selection population")
    return total / selected, variance / selected ** 2, selected


def ranked_orders(frame, methods):
    # Use the existing Route 1 ordering, including its outcome-free tie rule.
    ties = np.array([hashlib.sha256(edge.encode()).hexdigest() for edge in frame.edge_id])
    sources = list(frame.groupby("source_sha256", sort=True).indices.values())
    orders = {c: [idx[np.lexsort((ties[idx], frame[c].to_numpy()[idx]))]
                  for idx in sources] for c in methods}
    return sources, orders


def bootstrap_selection(frame, methods, repetitions=BOOTSTRAPS):
    y = frame.target.to_numpy()
    sources, orders = ranked_orders(frame, methods)
    groups, inverse = np.unique(np.r_[frame.resample_group_a, frame.resample_group_b],
                                return_inverse=True)
    a, b = np.split(inverse, 2)
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    rows = []
    for rep in range(repetitions + 1):
        counts = (np.ones(len(groups), dtype=int) if rep == 0 else
                  rng.multinomial(len(groups), np.full(len(groups), 1 / len(groups))))
        w = counts[a] * np.where(a == b, 1, counts[b])
        mean, _, n = random_moments(y, w, sources)
        row = {"random_expected": mean}
        for c, order in orders.items():
            row[c], count = selection(y, w, order)
            assert count == n
            row[c + "_minus_random"] = row[c] - mean
            row[c + "_percent_lower_than_random"] = 100 * (1 - row[c] / mean)
        for c in methods:
            if c != "hypersphere":
                row["hypersphere_minus_" + c] = row["hypersphere"] - row[c]
        row["selected_records"] = n
        rows.append(row)
    return pd.DataFrame(rows), len(groups)


def load_cohort(inputs):
    def read(path):
        f = pd.read_csv(path, keep_default_na=False, low_memory=False)
        if not f.edge_id.is_unique or not f.split.eq("test").all():
            raise ValueError(f"Invalid frozen test identities: {path}")
        return f.set_index("edge_id")

    sphere = read(inputs["hypersphere_predictions"])
    hybrid = read(inputs["hybrid_predictions"])
    if set(sphere.index) != set(hybrid.index):
        raise ValueError("GNN test cohorts differ")
    hybrid = hybrid.loc[sphere.index]
    for c in ("source_sha256", "smi_a", "smi_b", "resample_group_a", "resample_group_b"):
        if not sphere[c].equals(hybrid[c]):
            raise ValueError(f"GNN identity mismatch: {c}")
    for c in ("target", "gnn", "tree_structure", "lomap"):
        sphere[c] = pd.to_numeric(sphere[c], errors="coerce")
    np.testing.assert_allclose(sphere.target, hybrid.target, rtol=1e-12, atol=1e-12)
    sphere["hypersphere"] = sphere.gnn
    sphere["hybrid"] = pd.to_numeric(hybrid.gnn, errors="coerce")
    if not np.isfinite(sphere[["target", "hypersphere", "hybrid", "tree_structure"]]).all().all():
        raise ValueError("Unexpected missing model predictions")
    excluded = sphere.loc[~np.isfinite(sphere.lomap)].index.tolist()
    frame = sphere.loc[np.isfinite(sphere.lomap)].copy()
    methods = ["lomap", "tree_structure", "hybrid", "hypersphere"]
    if "component_predictions" in inputs:
        components = read(inputs["component_predictions"])
        if set(frame.index) != set(components.index):
            raise ValueError("Component test cohort must match the frozen Route 1 cohort exactly")
        components = components.loc[frame.index]
        for c in ("source_sha256", "smi_a", "smi_b", "resample_group_a", "resample_group_b"):
            if not frame[c].equals(components[c]):
                raise ValueError(f"Component identity mismatch: {c}")
        for c in ("target", "lomap", "tree_structure", "hybrid", "hypersphere"):
            np.testing.assert_allclose(frame[c], components[c], rtol=1e-12, atol=1e-12)
        frame["lomap_components"] = pd.to_numeric(components.lomap_components)
        if not np.isfinite(frame.lomap_components).all():
            raise ValueError("Nonfinite component predictions")
        methods.insert(1, "lomap_components")
    if not frame.resample_group_a.equals(frame.resample_group_b):
        raise ValueError("Expected known-reference variable-group resampling")
    if not frame.target.gt(0).all():
        raise ValueError("Expected positive historical uncertainties")
    return frame.reset_index(), methods, excluded


def analyze(frame, methods, output, headline_path):
    boot, groups = bootstrap_selection(frame, methods)
    point, replicates = boot.iloc[0], boot.iloc[1:]
    summary = {key: {"point": float(point[key]),
                     "ci95": np.quantile(replicates[key], [.025, .975]).tolist(),
                     "valid_replicates": len(replicates)}
               for key in point.index if key != "selected_records"}
    # Reproduce the original Route 1 means and intervals before extending it.
    old = json.loads(headline_path.read_text())["known_reference/edge"]
    assert len(frame) == old["rows"] and int(point.selected_records) == old["selected"]
    for new, previous in (("hypersphere", "gnn.selected"), ("lomap", "lomap.selected"),
                          ("hypersphere_minus_lomap", "difference.selected")):
        actual = summary[new]
        np.testing.assert_allclose([actual["point"], *actual["ci95"]],
                                   old["statistics"][previous][:3], rtol=1e-10, atol=1e-12)

    sources, orders = ranked_orders(frame, methods)
    y = frame.target.to_numpy()
    expectation, variance, selected = random_moments(y, np.ones(len(y), dtype=int), sources)
    rng = np.random.default_rng(RANDOM_SEED)
    totals = np.zeros(RANDOM_DRAWS)
    for idx in sources:
        k = (len(idx) + 3) // 4
        for i in range(RANDOM_DRAWS):
            totals[i] += y[rng.choice(idx, size=k, replace=False)].sum()
    draws = totals / selected
    # Diagnostic agreement with the analytic result, not selection of seeds.
    mc_se = np.sqrt(variance / RANDOM_DRAWS)
    if abs(draws.mean() - expectation) > 6 * mc_se:
        raise ValueError("Monte Carlo mean unexpectedly far from analytic expectation")
    random = {
        "draws": RANDOM_DRAWS, "seed": RANDOM_SEED,
        "exact_expectation": expectation, "exact_sd": np.sqrt(variance),
        "monte_carlo_mean": float(draws.mean()), "monte_carlo_sd": float(draws.std(ddof=1)),
        "monte_carlo_mean_se": mc_se,
        "central95_selection_distribution": np.quantile(draws, [.025, .975]).tolist(),
        "scope": "Random selections on the fixed test cohort; not a confidence interval",
    }
    rows = []
    selections = frame[["edge_id", "source_sha256", "target"]].copy()
    for c in methods:
        selections[c + "_selected"] = False
    for i, idx in enumerate(sources):
        k = (len(idx) + 3) // 4
        source = frame.iloc[idx[0]]
        row = {"source_sha256": source.source_sha256, "series_name": source.series_name,
               "eligible": len(idx), "selected": k, "random_expected": float(y[idx].mean())}
        for c in methods:
            chosen = orders[c][i][:k]
            selections.loc[chosen, c + "_selected"] = True
            row[c] = float(y[chosen].mean())
        rows.append(row)
    selections.to_csv(output / "selected_records.csv", index=False)
    pd.DataFrame(rows).to_csv(output / "per_source.csv", index=False)
    replicates.to_csv(output / "bootstrap_replicates.csv", index=False)
    pd.DataFrame({"selected_mean": draws}).to_csv(output / "random_draws.csv", index=False)
    return {"rows": len(frame), "sources": len(sources), "chemistry_groups": groups,
            "selected_records": selected, "methods": methods, "statistics": summary,
            "random_selection": random, "original_route1_reproduced": True}


def plot(result, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), gridspec_kw={"width_ratios": [1.35, 1]})
    methods = ["random_expected", *result["methods"]]
    random = result["random_selection"]
    for i, c in enumerate(methods):
        stat = result["statistics"][c]
        lo, hi = stat["ci95"]
        color = "#2465a8" if c == "hypersphere" else "#555555"
        axes[0].errorbar(stat["point"], i, xerr=[[stat["point"] - lo], [hi - stat["point"]]],
                        fmt="o", color=color, capsize=4)
        if c != "random_expected":
            stat = result["statistics"][c + "_minus_random"]
            lo, hi = stat["ci95"]
            axes[1].errorbar(stat["point"], i, xerr=[[stat["point"] - lo], [hi - stat["point"]]],
                            fmt="o", color=color, capsize=4)
    lo, hi = random["central95_selection_distribution"]
    axes[0].plot([lo, hi], [0, 0], color="#d18b20", lw=6, alpha=.7,
                 label="Random draws: central 95% (fixed cohort)")
    axes[0].set_yticks(range(len(methods)), [LABELS[c] for c in methods])
    axes[1].set_yticks(range(len(methods)), [""] * len(methods))
    for ax in axes:
        ax.set_ylim(len(methods) - .5, -.5)
        ax.grid(axis="x", alpha=.25)
    axes[0].set_title("Mean observed uncertainty of selected edges")
    axes[1].set_title("Paired difference from random expectation")
    axes[0].set_xlabel("Reported edge standard error (source units)")
    axes[1].set_xlabel("Difference in reported standard error\nNegative favors scoring policy")
    axes[1].axvline(0, color="black", ls="--", lw=1)
    axes[0].legend(loc="lower right", fontsize=8)
    fig.suptitle(f"Route 1: {result['selected_records']:,} of {result['rows']:,} edges across "
                 f"{result['sources']} sources\n25% per source, rounded up; black/blue bars: "
                 "95% chemistry-group bootstrap intervals", fontsize=12)
    fig.tight_layout()
    for ext in ("png", "svg"):
        fig.savefig(output / f"random_selection.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--artifact_root", type=Path, required=True)
    p.add_argument("--components_predictions", type=Path)
    p.add_argument("--output_dir", type=Path, required=True)
    args = p.parse_args()
    if args.output_dir.exists():
        raise FileExistsError("Use a fresh output directory")
    base = args.artifact_root / "fah_gnn_results_v1/known_reference"
    inputs = {c + "_predictions": base / c / "edge/structure/predictions.csv"
              for c in ("hypersphere", "hybrid")}
    inputs["original_headline"] = Path(__file__).resolve().parents[1] / "docs/fah_headline_intervals.json"
    if args.components_predictions:
        inputs["component_predictions"] = args.components_predictions
    request = {
        "version": 1,
        "scripts": {str(p.resolve()): file_hash(p) for p in (
            Path(__file__), Path(__file__).with_name("fah_headline_intervals.py"),
            Path(__file__).with_name("rbfe_artifacts.py"))},
        "inputs": {k: {"path": str(v.resolve()), "sha256": file_hash(v)} for k, v in inputs.items()},
        "packages": {p: version(p) for p in ("numpy", "pandas", "matplotlib")},
        "protocol": {
            "cohort": "Original known-reference Route 1 finite-LOMAP cohort; all methods identical rows",
            "unit": "Historical source-scoped edge record, not unique chemistry or a new anchor",
            "quota": "ceil(N_source/4); equal selected record counts, not equal compute",
            "ordering": "Lowest frozen score first; tie = ascending SHA256(edge_id)",
            "random": "Uniform sampling without replacement within each source",
            "outcome": "Pooled mean selected reported edge stderr in native source units",
            "bootstrap": {"draws": BOOTSTRAPS, "seed": BOOTSTRAP_SEED,
                          "unit": "global variable chemistry group; established sources/references fixed",
                          "policy": "Repeat selection; recompute analytic random expectation in each draw"},
            "monte_carlo": {"draws": RANDOM_DRAWS, "seed": RANDOM_SEED,
                           "scope": "selection variability on fixed cohort only"},
            "primary_comparisons": "Each scoring policy minus random expectation; unadjusted percentile intervals",
            "secondary_comparisons": "Hypersphere minus every other scoring policy",
            "component_policy": "included" if args.components_predictions else "unavailable; no substitution",
        },
    }
    args.output_dir.mkdir()
    (args.output_dir / "request.json").write_text(json.dumps(request, indent=2) + "\n")
    frame, methods, excluded = load_cohort(inputs)
    result = analyze(frame, methods, args.output_dir, inputs["original_headline"])
    result["excluded_nonfinite_lomap_edge_ids"] = excluded
    for entry in request["inputs"].values():
        if file_hash(Path(entry["path"])) != entry["sha256"]:
            raise ValueError("Input artifact changed during analysis")
    (args.output_dir / "results.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    plot(result, args.output_dir)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
