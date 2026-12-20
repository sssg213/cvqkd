"""Formal sampling-phase recovery tests for sp201-sp220.

Two complementary measurements are kept separate:

1. Known phase offsets are applied only to sp201.  Estimates are measured
   relative to the unshifted sp201 result, providing an accuracy test with a
   known reference without repeating equivalent injections on every capture.
2. The unmodified sp201-sp220 captures are processed to measure acquisition
   time, steady-state timing jitter, and the recovered sampling phase.

Gardner clearcode3promax and the corrected Godard detector drive the same
PI/NCO/four-point-Lagrange retiming structure.  No known transmitted symbols
are used by either timing-error detector.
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

from run_nco_lagrange_accuracy_tests import (
    MAX_2SPS_SAMPLES,
    OPTIONS,
    PHASE_OFFSETS_UI,
    RAW_LIMIT,
    SYMBOL_PERIOD_PS,
    inject_phase_error,
    prepare_2sps,
    run_retimer,
    tail_median,
    wrap_phase_samples,
)


RESULT_DIR = FINAL_DIR / "results" / "phase_recovery_sp2"
ALGORITHMS = ("Gardner", "Godard")
SPS = 2.0
SMOOTHING_UPDATES = 32
ACQUISITION_HOLD_UPDATES = 20
STEADY_FRACTION = 0.20


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--file-ids", type=int, nargs="+", default=list(range(201, 221)))
    parser.add_argument("--accuracy-file-id", type=int, default=201)
    parser.add_argument("--phase-offsets-ui", type=float, nargs="+", default=PHASE_OFFSETS_UI)
    parser.add_argument("--raw-limit", type=int, default=RAW_LIMIT)
    parser.add_argument("--max-2sps-samples", type=int, default=MAX_2SPS_SAMPLES)
    parser.add_argument("--overwrite-cache", action="store_true")
    parser.add_argument("--overwrite-results", action="store_true")
    return parser.parse_args()


def tail_start(length: int) -> int:
    return max(4, int((1.0 - STEADY_FRACTION) * length))


def linear_detrend(values: np.ndarray, positions: np.ndarray) -> tuple[np.ndarray, float]:
    values = np.asarray(values, dtype=float)
    positions = np.asarray(positions, dtype=float)
    if values.size < 2:
        return values - np.mean(values), 0.0
    coefficients = np.polyfit(positions, values, 1)
    return values - np.polyval(coefficients, positions), float(coefficients[0])


def moving_average(values: np.ndarray, length: int) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    if values.size < length:
        return values.copy()
    return np.convolve(values, np.ones(length, dtype=float) / length, mode="valid")


def first_held_interval(mask: np.ndarray, hold: int) -> int | None:
    mask = np.asarray(mask, dtype=bool)
    if mask.size < hold:
        return None
    run = np.convolve(mask.astype(np.int16), np.ones(hold, dtype=np.int16), mode="valid")
    matches = np.flatnonzero(run == hold)
    return int(matches[0]) if matches.size else None


def phase_trajectory(result) -> tuple[np.ndarray, np.ndarray]:
    """Return input-symbol positions and the NCO phase correction in UI."""

    phase_ui = -(np.asarray(result.u_unwrapped, dtype=float) - OPTIONS.u_start) / SPS
    symbol_positions = np.arange(phase_ui.size, dtype=float) * OPTIONS.npar / SPS
    return symbol_positions, phase_ui


def analyse_native_capture(file_id: int, algorithm: str, waveform: np.ndarray):
    started = time.perf_counter()
    result, detector_error, loop_output = run_retimer(waveform, algorithm)
    symbols, phase_ui = phase_trajectory(result)
    start = tail_start(phase_ui.size)
    steady_phase = phase_ui[start:]
    steady_symbols = symbols[start:]
    detrended, phase_slope_per_symbol = linear_detrend(steady_phase, steady_symbols)
    steady_jitter_ui = float(np.std(detrended, ddof=1))
    steady_center_ui = float(np.median(steady_phase))

    smoothed = moving_average(phase_ui, SMOOTHING_UPDATES)
    # Three steady-state standard deviations is used as the acquisition band.
    # Requiring a continuous hold prevents a single crossing from being counted
    # as acquisition.
    acquisition_band_ui = max(3.0 * steady_jitter_ui, 1e-6)
    within_band = np.abs(smoothed - steady_center_ui) <= acquisition_band_ui
    acquisition_start = first_held_interval(within_band, ACQUISITION_HOLD_UPDATES)
    if acquisition_start is None:
        acquisition_update = np.nan
        acquisition_symbols = np.nan
    else:
        acquisition_update = acquisition_start + SMOOTHING_UPDATES - 1
        acquisition_symbols = acquisition_update * OPTIONS.npar / SPS

    error_start = tail_start(detector_error.size)
    loop_start = tail_start(loop_output.size)
    row = {
        "file_id": int(file_id),
        "capture": f"sp{file_id:03d}",
        "algorithm": algorithm,
        "recovered_phase_ui": steady_center_ui,
        "steady_jitter_ui": steady_jitter_ui,
        "steady_jitter_ps": steady_jitter_ui * SYMBOL_PERIOD_PS,
        "steady_phase_slope_ppm": phase_slope_per_symbol * 1e6,
        "estimated_frequency_difference_ppm": float(result.estimated_sfo * 1e6),
        "acquisition_band_ui": acquisition_band_ui,
        "acquisition_update": acquisition_update,
        "acquisition_symbols": acquisition_symbols,
        "acquisition_time_ns": acquisition_symbols * SYMBOL_PERIOD_PS / 1e3,
        "detector_error_tail_rms": float(
            np.sqrt(np.mean(np.square(detector_error[error_start:])))
        ),
        "loop_output_tail_mean": float(np.mean(loop_output[loop_start:])),
        "input_samples": int(result.input_length),
        "output_samples": int(result.output_length),
        "net_sample_slip": int(result.output_length - result.input_length),
        "elapsed_s": time.perf_counter() - started,
    }
    trajectory = pd.DataFrame(
        {
            "file_id": int(file_id),
            "algorithm": algorithm,
            "symbol_index": symbols,
            "phase_correction_ui": phase_ui,
        }
    )
    return row, trajectory


def run_accuracy_test(
    file_id: int,
    waveform: np.ndarray,
    offsets_ui: np.ndarray,
) -> pd.DataFrame:
    baselines: dict[str, float] = {}
    for algorithm in ALGORITHMS:
        result, _, _ = run_retimer(waveform, algorithm)
        baselines[algorithm] = tail_median(result.u_unwrapped)

    rows: list[dict] = []
    for offset_ui in offsets_ui:
        shifted = inject_phase_error(waveform, float(offset_ui))
        for algorithm in ALGORITHMS:
            started = time.perf_counter()
            result, detector_error, _ = run_retimer(shifted, algorithm)
            delta_samples = wrap_phase_samples(
                tail_median(result.u_unwrapped) - baselines[algorithm]
            )
            estimate_ui = -delta_samples / SPS
            estimation_error_ui = estimate_ui - float(offset_ui)
            start = tail_start(detector_error.size)
            rows.append(
                {
                    "file_id": int(file_id),
                    "capture": f"sp{file_id:03d}",
                    "algorithm": algorithm,
                    "applied_phase_offset_ui": float(offset_ui),
                    "estimated_phase_offset_ui": estimate_ui,
                    "estimation_error_ui": estimation_error_ui,
                    "absolute_error_ui": abs(estimation_error_ui),
                    "estimation_error_ps": estimation_error_ui * SYMBOL_PERIOD_PS,
                    "absolute_error_ps": abs(estimation_error_ui) * SYMBOL_PERIOD_PS,
                    "detector_error_tail_rms": float(
                        np.sqrt(np.mean(np.square(detector_error[start:])))
                    ),
                    "elapsed_s": time.perf_counter() - started,
                }
            )
        del shifted
    return pd.DataFrame(rows)


def summarize_native(runs: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict] = []
    for algorithm, group in runs.groupby("algorithm"):
        rows.append(
            {
                "algorithm": algorithm,
                "captures": int(len(group)),
                "successful_acquisitions": int(group["acquisition_symbols"].notna().sum()),
                "acquisition_symbols_mean": float(group["acquisition_symbols"].mean()),
                "acquisition_symbols_std": float(group["acquisition_symbols"].std(ddof=1)),
                "steady_jitter_mean_ui": float(group["steady_jitter_ui"].mean()),
                "steady_jitter_std_ui": float(group["steady_jitter_ui"].std(ddof=1)),
                "steady_jitter_mean_ps": float(group["steady_jitter_ps"].mean()),
                "steady_jitter_std_ps": float(group["steady_jitter_ps"].std(ddof=1)),
                "absolute_residual_frequency_mean_ppm": float(
                    group["estimated_frequency_difference_ppm"].abs().mean()
                ),
            }
        )
    return pd.DataFrame(rows)


def summarize_accuracy(runs: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict] = []
    for algorithm, group in runs.groupby("algorithm"):
        rows.append(
            {
                "algorithm": algorithm,
                "test_points": int(len(group)),
                "mean_error_ui": float(group["estimation_error_ui"].mean()),
                "mean_absolute_error_ui": float(group["absolute_error_ui"].mean()),
                "maximum_absolute_error_ui": float(group["absolute_error_ui"].max()),
                "mean_absolute_error_ps": float(group["absolute_error_ps"].mean()),
                "maximum_absolute_error_ps": float(group["absolute_error_ps"].max()),
            }
        )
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


def finish_axis(axis) -> None:
    axis.grid(axis="y", color="#D9D9D9", linewidth=0.6)
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)


def save_figure(fig, name: str) -> None:
    fig.tight_layout()
    for suffix in ("png", "pdf"):
        fig.savefig(RESULT_DIR / f"{name}.{suffix}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_accuracy(accuracy: pd.DataFrame) -> None:
    colors = {"Gardner": "#2F6B9A", "Godard": "#D87532"}
    markers = {"Gardner": "o", "Godard": "s"}
    set_plot_style()
    fig, axis = plt.subplots(figsize=(6.8, 4.6))
    lower = float(accuracy["applied_phase_offset_ui"].min())
    upper = float(accuracy["applied_phase_offset_ui"].max())
    axis.plot([lower, upper], [lower, upper], color="black", linewidth=1.1, label="理想估计")
    for algorithm in ALGORITHMS:
        group = accuracy[accuracy["algorithm"] == algorithm].sort_values(
            "applied_phase_offset_ui"
        )
        axis.plot(
            group["applied_phase_offset_ui"],
            group["estimated_phase_offset_ui"],
            color=colors[algorithm],
            marker=markers[algorithm],
            linewidth=1.3,
            markersize=4.5,
            label=algorithm,
        )
    axis.set_xlabel("施加的采样相位偏移 / UI")
    axis.set_ylabel("估计的采样相位偏移 / UI")
    axis.legend(frameon=False)
    finish_axis(axis)
    save_figure(fig, "phase_estimation_accuracy")


def plot_native_statistics(runs: pd.DataFrame) -> None:
    colors = {"Gardner": "#2F6B9A", "Godard": "#D87532"}
    markers = {"Gardner": "o", "Godard": "s"}
    set_plot_style()
    fig, axes = plt.subplots(2, 1, figsize=(7.4, 6.2), sharex=True)
    for algorithm in ALGORITHMS:
        group = runs[runs["algorithm"] == algorithm].sort_values("file_id")
        labels = group["file_id"].astype(int) - 200
        axes[0].plot(
            labels,
            group["acquisition_symbols"],
            color=colors[algorithm],
            marker=markers[algorithm],
            linewidth=1.2,
            markersize=4,
            label=algorithm,
        )
        axes[1].plot(
            labels,
            group["steady_jitter_ps"],
            color=colors[algorithm],
            marker=markers[algorithm],
            linewidth=1.2,
            markersize=4,
            label=algorithm,
        )
    axes[0].set_ylabel("捕获所需符号数")
    axes[1].set_ylabel("稳态定时抖动 / ps")
    axes[1].set_xlabel("采集记录编号")
    axes[0].legend(frameon=False, ncol=2)
    axes[1].set_xticks(np.arange(1, 21))
    for axis in axes:
        finish_axis(axis)
    save_figure(fig, "phase_acquisition_and_jitter")


def plot_example_trajectory(trajectories: pd.DataFrame, file_id: int) -> None:
    colors = {"Gardner": "#2F6B9A", "Godard": "#D87532"}
    set_plot_style()
    fig, axis = plt.subplots(figsize=(7.4, 4.5))
    for algorithm in ALGORITHMS:
        group = trajectories[
            (trajectories["file_id"] == file_id)
            & (trajectories["algorithm"] == algorithm)
        ]
        stride = max(1, len(group) // 2500)
        shown = group.iloc[::stride]
        axis.plot(
            shown["symbol_index"],
            shown["phase_correction_ui"],
            color=colors[algorithm],
            linewidth=1.0,
            label=algorithm,
        )
    axis.set_xlabel("符号序号")
    axis.set_ylabel("采样相位校正量 / UI")
    axis.legend(frameon=False)
    finish_axis(axis)
    save_figure(fig, f"sp{file_id:03d}_phase_tracking")


def main() -> None:
    args = parse_args()
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    native_path = RESULT_DIR / "native_phase_recovery_runs.csv"
    trajectory_path = RESULT_DIR / "phase_trajectories.csv"
    accuracy_path = RESULT_DIR / "phase_estimation_accuracy_runs.csv"
    if args.overwrite_results:
        for path in (native_path, trajectory_path, accuracy_path):
            path.unlink(missing_ok=True)

    native_rows: list[dict] = []
    example_trajectories: list[pd.DataFrame] = []
    for file_id in args.file_ids:
        waveform = prepare_2sps(
            int(file_id),
            int(args.raw_limit),
            int(args.max_2sps_samples),
            bool(args.overwrite_cache),
        )
        for algorithm in ALGORITHMS:
            print(f"native {algorithm} sp{file_id:03d}", flush=True)
            row, trajectory = analyse_native_capture(int(file_id), algorithm, waveform)
            native_rows.append(row)
            if int(file_id) == int(args.accuracy_file_id):
                example_trajectories.append(trajectory)
        del waveform
        gc.collect()

    native = pd.DataFrame(native_rows).sort_values(["file_id", "algorithm"])
    native.to_csv(native_path, index=False)
    trajectories = pd.concat(example_trajectories, ignore_index=True)
    trajectories.to_csv(trajectory_path, index=False)

    accuracy_waveform = prepare_2sps(
        int(args.accuracy_file_id),
        int(args.raw_limit),
        int(args.max_2sps_samples),
        bool(args.overwrite_cache),
    )
    print(f"accuracy offsets on sp{args.accuracy_file_id:03d}", flush=True)
    accuracy = run_accuracy_test(
        int(args.accuracy_file_id),
        accuracy_waveform,
        np.asarray(args.phase_offsets_ui, dtype=float),
    ).sort_values(["applied_phase_offset_ui", "algorithm"])
    accuracy.to_csv(accuracy_path, index=False)
    del accuracy_waveform
    gc.collect()

    native_summary = summarize_native(native)
    accuracy_summary = summarize_accuracy(accuracy)
    native_summary.to_csv(RESULT_DIR / "native_phase_recovery_summary.csv", index=False)
    accuracy_summary.to_csv(RESULT_DIR / "phase_estimation_accuracy_summary.csv", index=False)
    plot_accuracy(accuracy)
    plot_native_statistics(native)
    plot_example_trajectory(trajectories, int(args.accuracy_file_id))

    metadata = {
        "native_captures": sorted(int(value) for value in args.file_ids),
        "phase_accuracy_capture": int(args.accuracy_file_id),
        "applied_phase_offsets_ui": [float(value) for value in args.phase_offsets_ui],
        "gardner_version": "gardner_clearcode3promax",
        "godard_empirical_scale_factor": None,
        "godard_agc": False,
        "godard_timing_error": "angle(mean(conj(upper) * lower)) / (2*pi), in UI",
        "godard_correlation_average_frames": 32,
        "shared_compensation": "PI loop, NCO, four-point cubic Lagrange interpolation",
        "steady_state_interval": "last 20 percent of timing-loop updates",
        "steady_jitter": "standard deviation after removing a first-order trend from the steady interval",
        "acquisition_definition": (
            "32-update moving-average phase enters the steady median +/- three detrended "
            "steady-state standard deviations and remains there for 20 consecutive updates"
        ),
        "raw_prefix_samples": int(args.raw_limit),
        "two_sps_samples_per_capture": int(args.max_2sps_samples),
    }
    (RESULT_DIR / "test_metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("\nNative phase-recovery summary", flush=True)
    print(native_summary.to_string(index=False), flush=True)
    print("\nKnown phase-offset accuracy summary", flush=True)
    print(accuracy_summary.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
