"""Reproduce the two analysis tables from a completed dual-polarization run."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def rms(values):
    return np.sqrt(np.mean(np.square(values))) if len(values) else np.nan


def summarize(trials):
    """Each seed and condition receives equal weight. Keep lock warnings."""
    t = trials.copy()
    t["arm"] = np.where(t.layout == "chin", "Chin_" + t.power, t.method)
    if t.duplicated(["seed", "case_index", "arm"]).any():
        raise ValueError("Duplicate seed, case and receiver")
    if not t.status.isin(["ok", "lock_warning"]).all():
        raise ValueError("Review incomplete trials before aggregating")
    out = []
    for arm, g in t.groupby("arm", sort=False):
        nonzero = g[g.true_ppm != 0]
        row = dict(arm=arm, n_conditions=len(g), n_seeds=g.seed.nunique(),
                   warning_count=int(g.lock_warning.sum()), freq_rmse_ppm=rms(g.error_ppm),
                   phase_rmse_ui=rms(g.phase_rmse_ui), phase_rmse_ps=rms(g.phase_rmse_ps),
                   freq_rmse_nonzero_ppm=rms(nonzero.error_ppm),
                   phase_rmse_nonzero_ps=rms(nonzero.phase_rmse_ps))
        for port in "XY":
            for metric in ("snr_db", "transmission", "excess_alice_snu", "excess_bob_snu"):
                key = port + "_" + metric
                row[key + "_mean"] = g[key].mean()
            row[port + "_eligible_count"] = int(g[port + "_skr_eligible"].sum())
        for metric in ("snr_db", "transmission"):
            row["XY_" + metric + "_mean"] = g[["X_" + metric, "Y_" + metric]].to_numpy().mean()
        row["XY_negative_xi_count"] = int(
            (g[["X_excess_alice_snu", "Y_excess_alice_snu"]].to_numpy() < 0).sum())
        out.append(row)
    return pd.DataFrame(out)


def offline(trials, traces):
    """Use saved rate traces only. No phase correction or PE is repeated."""
    rows = []
    for r in trials[trials.layout == "tdm"].itertuples():
        filename = f"s{r.seed}_c{r.case_index:03d}_tdm_common_{r.method}.npz"
        if Path(filename).name != filename:
            raise ValueError("Invalid trace name")
        with np.load(traces / filename, allow_pickle=False) as trace:
            scan = trace["scan_ppm"]
            if len(scan) != r.scan_blocks or len(scan) < 8000 or not np.isclose(
                    scan[-1], r.estimated_ppm, rtol=0, atol=3e-10):
                raise ValueError(f"Inconsistent frequency trace in {filename}")
            estimate = float(scan[-8000:].mean())
            updates = int(trace["scan_update"][-8000:].sum())
        rows.append(dict(seed=r.seed, case_index=r.case_index, method=r.method,
                         injected_ppm=r.true_ppm, injected_phase_ui=r.injected_phase_ui,
                         original_status=r.status, scan_blocks=len(scan), tail_blocks=8000,
                         tail_mode2_updates=updates, last_ppm=r.estimated_ppm,
                         last_error_ppm=r.error_ppm, offline_tail_mean_ppm=estimate,
                         offline_mean_error_ppm=estimate-r.true_ppm,
                         abs_error_reduced=abs(estimate-r.true_ppm) < abs(r.error_ppm),
                         original_applied_phase_rmse_ps=r.phase_rmse_ps, trace_file=filename))
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="Published tables or a completed local run directory")
    parser.add_argument("--output", type=Path, required=True, help="New directory for analysis CSVs")
    args = parser.parse_args()
    meta = json.loads((args.run/"metadata.json").read_text(encoding="utf-8-sig"))
    data = pd.read_csv(args.run/"trials.csv", float_precision="round_trip")
    if meta["status"] != "complete" or len(data) != meta["planned"]:
        parser.error("Expected a complete run with all planned trials")
    reports = {"timing_system_summary.csv": summarize(data)}
    if (args.run/"traces").is_dir():
        reports["offline_tail8000.csv"] = offline(data, args.run/"traces")
    else:
        print("No local traces. Skipping the offline tail calculation.")
    args.output.mkdir(parents=True, exist_ok=False)
    for name, table in reports.items():
        table.to_csv(args.output/name, index=False, encoding="utf-8-sig",
                     float_format="%.13g", lineterminator="\n")
        print(args.output/name)


if __name__ == "__main__":
    main()
