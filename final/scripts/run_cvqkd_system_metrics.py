"""Run natural-clock CV-QKD system metrics for the two timing detectors.

sp201-sp220 are used for the sampling-phase data set and sp101-sp120 for the
natural sampling-clock-frequency-difference data set.  No synthetic clock
error is added in this script.  Gardner clearcode3promax and the corrected
Godard detector use the same PI/NCO/four-point-Lagrange compensation path.

Results are written incrementally so a long batch can be resumed safely.
"""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
import sys

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt


SCRIPT_DIR = Path(__file__).resolve().parent
FINAL_DIR = SCRIPT_DIR.parent
ROOT = FINAL_DIR.parent
for path in (SCRIPT_DIR, ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import run_nco_lagrange_system_metrics as system_runner


RESULT_ROOT = FINAL_DIR / "results"
CALIBRATION_ID = 102
DEFAULT_ITERATIONS = 512 * 20
ALGORITHMS = ("Gardner", "Godard")
DATASETS = {
    "phase": list(range(201, 221)),
    "frequency": list(range(101, 121)),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset", choices=("phase", "frequency", "both"), default="both"
    )
    parser.add_argument("--file-ids", type=int, nargs="+", default=None)
    parser.add_argument("--algorithms", choices=ALGORITHMS, nargs="+", default=list(ALGORITHMS))
    parser.add_argument("--iterations", type=int, default=DEFAULT_ITERATIONS)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--summarize-only", action="store_true")
    return parser.parse_args()


def dataset_result_dir(dataset: str) -> Path:
    suffix = "sp2_phase" if dataset == "phase" else "sp1_frequency"
    return RESULT_ROOT / f"cvqkd_system_metrics_{suffix}"


def truthy(series: pd.Series) -> pd.Series:
    if series.dtype == bool:
        return series
    return series.astype(str).str.lower().isin(("true", "1", "yes"))


def completed_keys(path: Path, iterations: int) -> set[tuple[str, int]]:
    if not path.exists():
        return set()
    frame = pd.read_csv(path)
    if frame.empty:
        return set()
    good = frame[
        truthy(frame["dsp_success"])
        & (frame["iterations"].astype(int) == int(iterations))
        & (frame["calibration_id"].astype(int) == CALIBRATION_ID)
    ]
    return {(str(row.algorithm), int(row.file_id)) for row in good.itertuples(index=False)}


def append_row(path: Path, row: dict) -> None:
    new = pd.DataFrame([row])
    if not path.exists():
        new.to_csv(path, index=False)
        return
    old = pd.read_csv(path)
    match = (
        (old["algorithm"].astype(str) == str(row["algorithm"]))
        & (old["file_id"].astype(int) == int(row["file_id"]))
        & (old["iterations"].astype(int) == int(row["iterations"]))
        & (old["calibration_id"].astype(int) == int(row["calibration_id"]))
    )
    pd.concat((old.loc[~match], new), ignore_index=True, sort=False).to_csv(path, index=False)


def successful_subset(runs: pd.DataFrame) -> pd.DataFrame:
    return runs[truthy(runs["dsp_success"])].copy()


def summarize(runs: pd.DataFrame) -> pd.DataFrame:
    successful = successful_subset(runs)
    rows: list[dict] = []
    for algorithm in ALGORITHMS:
        requested = runs[runs["algorithm"] == algorithm]
        group = successful[successful["algorithm"] == algorithm]
        row = {
            "algorithm": algorithm,
            "requested_captures": int(len(requested)),
            "successful_captures": int(len(group)),
        }
        for column, label in (
            ("snr_db", "snr_db"),
            ("transmittance", "transmittance"),
            ("excess_noise_alice_snu", "excess_noise_snu"),
            ("skr_bit_per_symbol", "skr_bit_per_symbol"),
            ("valid_symbols", "valid_symbols"),
        ):
            values = pd.to_numeric(group[column], errors="coerce")
            row[f"{label}_mean"] = float(values.mean())
            row[f"{label}_std"] = float(values.std(ddof=1))
        rows.append(row)
    return pd.DataFrame(rows)


def paired_differences(runs: pd.DataFrame) -> pd.DataFrame:
    successful = successful_subset(runs)
    columns = [
        "snr_db",
        "transmittance",
        "excess_noise_alice_snu",
        "skr_bit_per_symbol",
        "valid_symbols",
    ]
    rows: list[dict] = []
    for file_id, group in successful.groupby("file_id"):
        indexed = group.set_index("algorithm")
        if not set(ALGORITHMS).issubset(indexed.index):
            continue
        row = {"file_id": int(file_id), "capture": f"sp{int(file_id):03d}"}
        for column in columns:
            gardner = float(indexed.loc["Gardner", column])
            godard = float(indexed.loc["Godard", column])
            row[f"gardner_{column}"] = gardner
            row[f"godard_{column}"] = godard
            row[f"godard_minus_gardner_{column}"] = godard - gardner
        rows.append(row)
    return pd.DataFrame(rows)


def set_plot_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["SimSun", "Microsoft YaHei", "DejaVu Sans"],
            "axes.unicode_minus": False,
            "font.size": 10,
            "axes.linewidth": 0.9,
            "xtick.direction": "in",
            "ytick.direction": "in",
        }
    )


def plot_metrics(runs: pd.DataFrame, result_dir: Path, dataset: str) -> None:
    successful = successful_subset(runs)
    if successful.empty:
        return
    colors = {"Gardner": "#2F6B9A", "Godard": "#D87532"}
    markers = {"Gardner": "o", "Godard": "s"}
    base = 200 if dataset == "phase" else 100
    set_plot_style()
    fig, axes = plt.subplots(2, 1, figsize=(7.5, 6.3), sharex=True)
    for algorithm in ALGORITHMS:
        group = successful[successful["algorithm"] == algorithm].sort_values("file_id")
        labels = group["file_id"].astype(int) - base
        axes[0].plot(
            labels,
            group["excess_noise_alice_snu"],
            color=colors[algorithm],
            marker=markers[algorithm],
            linewidth=1.2,
            markersize=4,
            label=algorithm,
        )
        axes[1].plot(
            labels,
            group["skr_bit_per_symbol"],
            color=colors[algorithm],
            marker=markers[algorithm],
            linewidth=1.2,
            markersize=4,
            label=algorithm,
        )
    axes[0].set_ylabel("过量噪声 / SNU")
    axes[1].set_ylabel("SKR / (bit/symbol)")
    axes[1].set_xlabel("采集记录编号")
    axes[0].legend(frameon=False, ncol=2)
    available_labels = sorted((successful["file_id"].astype(int) - base).unique())
    axes[1].set_xticks(available_labels)
    for axis in axes:
        axis.grid(axis="y", color="#D9D9D9", linewidth=0.6)
        axis.spines["top"].set_visible(False)
        axis.spines["right"].set_visible(False)
    fig.tight_layout()
    for suffix in ("png", "pdf"):
        fig.savefig(result_dir / f"{dataset}_cvqkd_metrics.{suffix}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def write_outputs(
    dataset: str,
    result_dir: Path,
    runs_path: Path,
    selected_files: list[int],
    algorithms: list[str],
    iterations: int,
) -> None:
    runs = pd.read_csv(runs_path)
    runs = runs[
        runs["file_id"].astype(int).isin(selected_files)
        & runs["algorithm"].astype(str).isin(algorithms)
        & (runs["iterations"].astype(int) == int(iterations))
        & (runs["calibration_id"].astype(int) == CALIBRATION_ID)
    ].sort_values(["file_id", "algorithm"])
    summary = summarize(runs)
    paired = paired_differences(runs)
    summary.to_csv(result_dir / "cvqkd_metrics_summary.csv", index=False)
    paired.to_csv(result_dir / "paired_algorithm_comparison.csv", index=False)
    plot_metrics(runs, result_dir, dataset)
    metadata = {
        "dataset": dataset,
        "captures": selected_files,
        "artificial_clock_error_injected": False,
        "iterations": int(iterations),
        "calibration_id": CALIBRATION_ID,
        "algorithms": algorithms,
        "gardner_version": "gardner_clearcode3promax",
        "godard_empirical_scale_factor": None,
        "godard_agc": False,
        "godard_timing_error": "angle(mean(conj(upper) * lower)) / (2*pi), in UI",
        "shared_compensation": "PI loop, NCO, four-point cubic Lagrange interpolation",
        "system_metrics": [
            "SNR",
            "channel transmittance",
            "excess noise referred to channel input",
            "asymptotic secret key rate",
        ],
    }
    (result_dir / "test_metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"\n{dataset} summary", flush=True)
    print(summary.to_string(index=False), flush=True)


def run_dataset(dataset: str, args: argparse.Namespace, shared: dict | None) -> None:
    selected_files = (
        [int(value) for value in args.file_ids]
        if args.file_ids is not None
        else DATASETS[dataset]
    )
    algorithms = [str(value) for value in args.algorithms]
    result_dir = dataset_result_dir(dataset)
    result_dir.mkdir(parents=True, exist_ok=True)
    runs_path = result_dir / "cvqkd_metrics_runs.csv"
    if args.overwrite:
        runs_path.unlink(missing_ok=True)
    complete = completed_keys(runs_path, int(args.iterations))

    if not args.summarize_only:
        if shared is None:
            raise RuntimeError("shared data must be loaded for DSP execution")
        for algorithm in algorithms:
            receiver = system_runner.load_variant(algorithm)
            for file_id in selected_files:
                if (algorithm, file_id) in complete and not args.overwrite:
                    print(f"skip {dataset} {algorithm} sp{file_id:03d}", flush=True)
                    continue
                print(f"run  {dataset} {algorithm} sp{file_id:03d}", flush=True)
                row = system_runner.run_one(
                    receiver,
                    algorithm,
                    file_id,
                    0.0,
                    0.0,
                    int(args.iterations),
                    shared,
                )
                row["dataset"] = dataset
                append_row(runs_path, row)
                print(
                    f"  success={row['dsp_success']} "
                    f"xi={row.get('excess_noise_alice_snu', np.nan):.6f} "
                    f"SKR={row.get('skr_bit_per_symbol', np.nan):.6f} "
                    f"elapsed={row['elapsed_s']:.1f}s",
                    flush=True,
                )
                gc.collect()

    if not runs_path.exists():
        raise FileNotFoundError(f"No result rows available: {runs_path}")
    write_outputs(
        dataset,
        result_dir,
        runs_path,
        selected_files,
        algorithms,
        int(args.iterations),
    )


def main() -> None:
    args = parse_args()
    datasets = list(DATASETS) if args.dataset == "both" else [args.dataset]
    shared = None if args.summarize_only else system_runner.common.load_shared_data(CALIBRATION_ID)
    for dataset in datasets:
        run_dataset(dataset, args, shared)


if __name__ == "__main__":
    main()
