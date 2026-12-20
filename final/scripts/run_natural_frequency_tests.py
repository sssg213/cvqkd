"""Measure natural sampling-clock frequency difference in sp101-sp120.

The script does not inject an artificial frequency difference.  Each capture
is converted to the received quantum-band waveform at two samples per symbol,
then processed by Gardner clearcode3promax and Godard timing-error detectors
driving the same PI/NCO/four-point-Lagrange retimer.  A second pass over the
corrected waveform reports the residual frequency difference.
"""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
import sys
import time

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

from gardner_clearcode3promax import gardner_clearcode3promax_shared_retime
from godard_nco_lagrange import godard_nco_lagrange_shared_retime
from run_nco_lagrange_accuracy_tests import (
    MAX_2SPS_SAMPLES,
    OPTIONS,
    RAW_LIMIT,
    baseband_resample_to_2sps,
    fastpath,
    load_h5_prefix,
    common,
)


RESULT_DIR = FINAL_DIR / "results" / "natural_frequency_sp1"
CACHE_DIR = FINAL_DIR / "cache" / "sp1_baseband_2sps"
ALGORITHMS = ("Gardner", "Godard")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--file-ids", type=int, nargs="+", default=list(range(101, 121)))
    parser.add_argument("--raw-limit", type=int, default=RAW_LIMIT)
    parser.add_argument("--max-2sps-samples", type=int, default=MAX_2SPS_SAMPLES)
    parser.add_argument("--overwrite-cache", action="store_true")
    parser.add_argument("--overwrite-results", action="store_true")
    return parser.parse_args()


def prepare_2sps(file_id: int, raw_limit: int, max_samples: int, overwrite: bool) -> np.ndarray:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache = CACHE_DIR / f"sp{file_id:03d}_{raw_limit}_{max_samples}.npy"
    if cache.exists() and not overwrite:
        return np.load(cache, mmap_mode=None)

    receiver = common.load_rxdsp_variant("godard")
    data, pilot = load_h5_prefix(file_id, raw_limit)
    try:
        quantum_band, _ = fastpath.frequency_frontend(receiver, data, pilot)
    finally:
        del data, pilot
        gc.collect()

    waveform = baseband_resample_to_2sps(quantum_band)
    del quantum_band
    edge = min(2048, max(0, waveform.size // 20))
    waveform = np.asarray(waveform[edge : waveform.size - edge], dtype=np.complex128)
    waveform = waveform[: min(max_samples, waveform.size)].copy()
    np.save(cache, waveform)
    return waveform


def retime(signal: np.ndarray, algorithm: str):
    if algorithm == "Gardner":
        corrected, result = gardner_clearcode3promax_shared_retime(signal, options=OPTIONS)
        detector_error = np.asarray(result.error, dtype=float)
        loop_output = np.asarray(result.w_i, dtype=float)
    elif algorithm == "Godard":
        corrected, result = godard_nco_lagrange_shared_retime(
            signal,
            options=OPTIONS,
            roll_off=common.ROLL_OFF,
        )
        detector_error = np.asarray(result.timing_error_ui, dtype=float)
        loop_output = np.asarray(result.loop_output, dtype=float)
    else:
        raise ValueError(algorithm)
    return np.asarray(corrected[0]), result, detector_error, loop_output


def tail_rms(values: np.ndarray) -> float:
    start = max(4, int(0.8 * len(values)))
    return float(np.sqrt(np.mean(np.square(values[start:]))))


def append_result(path: Path, row: dict) -> None:
    new = pd.DataFrame([row])
    if not path.exists():
        new.to_csv(path, index=False)
        return
    old = pd.read_csv(path)
    keep = ~((old["file_id"] == row["file_id"]) & (old["algorithm"] == row["algorithm"]))
    pd.concat((old.loc[keep], new), ignore_index=True).to_csv(path, index=False)


def summarize(runs: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for algorithm, group in runs.groupby("algorithm"):
        values = group["estimated_frequency_difference_ppm"].astype(float)
        residual = group["residual_frequency_difference_ppm"].astype(float)
        rows.append(
            {
                "algorithm": algorithm,
                "captures": int(len(group)),
                "frequency_difference_mean_ppm": float(values.mean()),
                "frequency_difference_std_ppm": float(values.std(ddof=1)),
                "frequency_difference_min_ppm": float(values.min()),
                "frequency_difference_max_ppm": float(values.max()),
                "residual_mean_ppm": float(residual.mean()),
                "residual_mean_absolute_ppm": float(residual.abs().mean()),
                "residual_maximum_absolute_ppm": float(residual.abs().max()),
            }
        )
    return pd.DataFrame(rows)


def make_plot(runs: pd.DataFrame) -> None:
    colors = {"Gardner": "#2F6B9A", "Godard": "#D87532"}
    markers = {"Gardner": "o", "Godard": "s"}
    styles = {"Gardner": "-", "Godard": "--"}
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["SimSun", "Microsoft YaHei", "DejaVu Sans"],
            "axes.unicode_minus": False,
            "font.size": 10,
            "axes.linewidth": 0.9,
        }
    )
    fig, axes = plt.subplots(2, 1, figsize=(7.4, 6.2), sharex=True)
    for algorithm in ALGORITHMS:
        group = runs[runs["algorithm"] == algorithm].sort_values("file_id")
        labels = group["file_id"].astype(int) - 100
        axes[0].plot(
            labels,
            group["estimated_frequency_difference_ppm"],
            color=colors[algorithm],
            marker=markers[algorithm],
            linestyle=styles[algorithm],
            linewidth=1.3,
            markersize=4,
            label=algorithm,
        )
        axes[1].plot(
            labels,
            group["residual_frequency_difference_ppm"],
            color=colors[algorithm],
            marker=markers[algorithm],
            linestyle=styles[algorithm],
            linewidth=1.3,
            markersize=4,
            label=algorithm,
        )
    axes[0].set_ylabel("估计频差 / ppm")
    axes[1].set_ylabel("补偿后残余频差 / ppm")
    axes[1].set_xlabel("采集记录编号")
    axes[1].axhline(0.0, color="black", linewidth=0.9)
    axes[0].legend(frameon=False, ncol=2)
    axes[1].set_xticks(np.arange(1, 21))
    for axis in axes:
        axis.grid(axis="y", color="#D9D9D9", linewidth=0.6)
        axis.spines["top"].set_visible(False)
        axis.spines["right"].set_visible(False)
    fig.tight_layout()
    for suffix in ("png", "pdf"):
        fig.savefig(RESULT_DIR / f"natural_frequency_estimation.{suffix}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    args = parse_args()
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    runs_path = RESULT_DIR / "natural_frequency_runs.csv"
    if args.overwrite_results and runs_path.exists():
        runs_path.unlink()

    for file_id in args.file_ids:
        waveform = prepare_2sps(
            int(file_id),
            int(args.raw_limit),
            int(args.max_2sps_samples),
            bool(args.overwrite_cache),
        )
        for algorithm in ALGORITHMS:
            if runs_path.exists() and not args.overwrite_results:
                existing = pd.read_csv(runs_path)
                done = ((existing["file_id"] == file_id) & (existing["algorithm"] == algorithm)).any()
                if done:
                    print(f"skip {algorithm} sp{file_id:03d}", flush=True)
                    continue
            print(f"run  {algorithm} sp{file_id:03d}", flush=True)
            started = time.perf_counter()
            corrected, result, detector_error, loop_output = retime(waveform, algorithm)
            _, residual_result, residual_error, _ = retime(corrected, algorithm)
            estimated_ppm = float(result.estimated_sfo * 1e6)
            residual_ppm = float(residual_result.estimated_sfo * 1e6)
            symbols = float(result.input_length) / 2.0
            row = {
                "file_id": int(file_id),
                "capture": f"sp{file_id:03d}",
                "algorithm": algorithm,
                "estimated_frequency_difference_ppm": estimated_ppm,
                "estimated_timing_drift_ui": estimated_ppm * 1e-6 * symbols,
                "residual_frequency_difference_ppm": residual_ppm,
                "detector_error_tail_rms": tail_rms(detector_error),
                "residual_detector_error_tail_rms": tail_rms(residual_error),
                "loop_output_tail_mean": float(np.mean(loop_output[int(0.8 * len(loop_output)) :])),
                "input_samples": int(result.input_length),
                "output_samples": int(result.output_length),
                "net_sample_slip": int(result.output_length - result.input_length),
                "elapsed_s": time.perf_counter() - started,
            }
            append_result(runs_path, row)
        del waveform
        gc.collect()

    runs = pd.read_csv(runs_path)
    requested = set(int(value) for value in args.file_ids)
    runs = runs[runs["file_id"].isin(requested)].copy()
    runs.sort_values(["file_id", "algorithm"]).to_csv(runs_path, index=False)
    summarize(runs).to_csv(RESULT_DIR / "natural_frequency_summary.csv", index=False)
    make_plot(runs)
    metadata = {
        "captures": sorted(requested),
        "artificial_frequency_difference_injected": False,
        "algorithms": list(ALGORITHMS),
        "gardner_version": "gardner_clearcode3promax",
        "godard_timing_error_unit": "UI from phase of averaged spectral correlation",
        "godard_empirical_scale_factor": None,
        "godard_agc": False,
        "godard_correlation_average_frames": 32,
        "shared_compensation": "PI loop, NCO, four-point cubic Lagrange interpolation",
        "raw_prefix_samples": int(args.raw_limit),
        "two_sps_samples_per_capture": int(args.max_2sps_samples),
        "frequency_reference": "No external clock reference; report estimator output and post-compensation residual.",
    }
    (RESULT_DIR / "test_metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(summarize(runs).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
