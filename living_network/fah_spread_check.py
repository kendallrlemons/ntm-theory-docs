"""Spread check on the frozen allocation cohorts; no fitting, frozen labels only.

Quantifies heterogeneity of the reference spread s (stderr * sqrt(retained
work pairs)) in the strict-campaign pilot cohorts, reproduces the oracle
bound, and separates observed dispersion from the estimation-noise floor
implied by the retained work-pair counts. Writes a fresh output directory.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from rbfe_artifacts import file_hash

QUANTILES = [0, 1, 5, 25, 50, 75, 95, 99, 100]


def spread_summary(s):
    s = np.asarray(s, dtype=float)
    out = {
        "n": int(len(s)),
        "quantiles_pct": {q: float(np.percentile(s, q)) for q in QUANTILES},
        "sd_ln_s": float(np.log(s).std()),
        "cv_s": float(s.std() / s.mean()),
        "oracle_ratio_mean_sq_over_mean_sq": float(s.mean() ** 2 / np.mean(s ** 2)),
    }
    return out


def winsorize(s, lo=1, hi=99):
    a, b = np.percentile(s, lo), np.percentile(s, hi)
    return np.clip(s, a, b)


def count_stats(frame, count_col, s):
    n = frame[count_col].to_numpy(dtype=float)
    noise = 1. / np.sqrt(2 * (n - 1))
    out = {
        "count_column": count_col,
        "count_quantiles_pct": {q: float(np.percentile(n, q)) for q in QUANTILES},
        "count_min": int(n.min()), "count_max": int(n.max()),
        "pearson_s_vs_count": float(np.corrcoef(s, n)[0, 1]),
        "spearman_s_vs_count": float(pd.Series(s).corr(pd.Series(n), method="spearman")),
        "pearson_ln_s_vs_ln_count": float(np.corrcoef(np.log(s), np.log(n))[0, 1]),
        "expected_sd_ln_s_from_noise": {
            "median": float(np.median(noise)),
            "min": float(noise.min()), "max": float(noise.max())},
        "observed_sd_ln_s": float(np.log(s).std()),
    }
    observed_var = float(np.log(s).var())
    mean_noise_var = float(np.mean(noise ** 2))
    out["excess_sd_ln_s_over_noise"] = float(np.sqrt(max(0.0, observed_var - mean_noise_var)))
    out["sd_ln_s_over_noise_ratio"] = float(out["observed_sd_ln_s"] / np.sqrt(mean_noise_var))
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--allocation_dir", type=Path, required=True,
                   help="Frozen fah_allocation_v1 outputs (policy inputs)")
    p.add_argument("--strict_dir", type=Path, required=True,
                   help="Strict-campaign tree outputs (pilot_*_predictions.csv with late counts)")
    p.add_argument("--benchmark_dir", type=Path, required=True,
                   help="Regenerated v2 benchmark (known_reference pilot tables)")
    p.add_argument("--audit_dir", type=Path, required=True,
                   help="Pilot work audit (selected_transformations.json case cohort)")
    p.add_argument("--output_dir", type=Path, required=True)
    args = p.parse_args()
    if args.output_dir.exists():
        raise FileExistsError("Use a fresh output directory")
    inputs = {
        "pilot_complex_policy_inputs": args.allocation_dir / "pilot_complex_policy_inputs.csv",
        "pilot_solvent_policy_inputs": args.allocation_dir / "pilot_solvent_policy_inputs.csv",
        "strict_pilot_complex_predictions": args.strict_dir / "pilot_complex_predictions.csv",
        "strict_pilot_solvent_predictions": args.strict_dir / "pilot_solvent_predictions.csv",
        "known_pilot_complex_table": args.benchmark_dir / "known_reference" / "pilot_complex.csv",
        "known_pilot_solvent_table": args.benchmark_dir / "known_reference" / "pilot_solvent.csv",
        "audit_selected": args.audit_dir / "selected_transformations.json",
    }
    request = {
        "version": 1,
        "script_sha256": file_hash(Path(__file__)),
        "inputs": {k: {"path": str(v), "sha256": file_hash(v)} for k, v in inputs.items()},
        "spread_definition": "s = stderr * sqrt(retained work pairs); pilot task proxy in source units",
        "noise_model": "SD(ln s_hat) ~ 1/sqrt(2(n-1)) for a normal-scale estimate from n pairs",
        "anomaly_rule": "frozen audit cohort: hypersphere_plus_pilot < 0.01, ten complex cases",
        "winsorize_pct": [1, 99],
    }
    args.output_dir.mkdir(parents=True)
    temp = args.output_dir / "request.partial"
    temp.write_text(json.dumps(request, indent=2) + "\n")
    temp.replace(args.output_dir / "request.json")

    cases = {r["edge_id"] for r in json.loads(inputs["audit_selected"].read_text())
             if r.get("cohort") == "case"}
    policy = {t: pd.read_csv(inputs[f"pilot_{t}_policy_inputs"])
              for t in ("complex", "solvent")}
    strict = {t: pd.read_csv(inputs[f"strict_pilot_{t}_predictions"])
              for t in ("complex", "solvent")}
    known = {t: pd.read_csv(inputs[f"known_pilot_{t}_table.csv".replace("_table.csv", "_table")])
             for t in ("complex", "solvent")}

    result = {}
    for task in ("complex", "solvent"):
        pi, st = policy[task], strict[task]
        if not pi.edge_id.is_unique or set(pi.edge_id) != set(st.edge_id):
            raise ValueError(f"Policy and strict {task} cohorts differ")
        st = st.set_index("edge_id").loc[pi.edge_id]
        s = pi.target.to_numpy(dtype=float)
        entry = {"primary": spread_summary(s)}
        anomalous = pi.edge_id.isin(cases)
        entry["n_anomalous_audit_cases"] = int(anomalous.sum())
        if task == "complex" and anomalous.sum() != 10:
            raise ValueError("Expected ten anomalous complex audit cases")
        keep = ~anomalous
        entry["without_anomalous_cases"] = spread_summary(s[keep])
        entry["winsorized_1_99"] = spread_summary(winsorize(s))
        # s (target) is estimated from late-generation retained pairs; the
        # pilot_proxy estimate uses early-generation pairs.
        entry["work_counts_for_target"] = count_stats(
            st, "late_num_work_pairs", s)
        s_early = pi.pilot_direct.to_numpy(dtype=float)
        entry["early_proxy_summary"] = spread_summary(s_early)
        entry["early_proxy_without_anomalous"] = spread_summary(s_early[keep])
        entry["work_counts_for_early_proxy"] = count_stats(
            st, "early_num_work_pairs", s_early)
        kt = known[task]
        kt_test = kt[kt.split.eq("test")]
        entry["known_reference_test"] = {
            "rows": len(kt_test),
            "target_summary": spread_summary(kt_test.target.to_numpy(dtype=float)),
            "early_proxy_summary": spread_summary(kt_test.pilot_proxy.to_numpy(dtype=float)),
            "work_counts_for_target": count_stats(
                kt_test, "late_num_work_pairs", kt_test.target.to_numpy(dtype=float)),
        }
        result[task] = entry

    result["interpretation_bounds"] = {
        "s_is": "observed generation proxy at realized effort, not intrinsic difficulty",
        "noise_floor_is": "expected SD(ln s) if every edge had equal true s and only count noise",
    }
    temp = args.output_dir / "results.partial"
    temp.write_text(json.dumps(result, indent=2) + "\n")
    temp.replace(args.output_dir / "results.json")
    print(json.dumps({t: {"sd_ln_s": result[t]["primary"]["sd_ln_s"],
                          "ratio": result[t]["primary"]["oracle_ratio_mean_sq_over_mean_sq"]}
                      for t in result if t != "interpretation_bounds"}, indent=2))


if __name__ == "__main__":
    main()
