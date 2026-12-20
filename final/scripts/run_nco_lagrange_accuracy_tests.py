"""Evaluate Gardner/Godard PI-NCO-Lagrange timing recovery on sp2 captures.

The received quantum-band waveform is obtained from each capture without
using known symbol values.  Controlled sampling-phase errors and sampling
clock frequency differences are then injected into the same 2-sps waveform.
Both detectors drive the same PI/NCO/four-point-Lagrange architecture.
"""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
import sys
import time

import h5py
import matplotlib
import numpy as np
import pandas as pd
from scipy.interpolate import interp1d
from scipy.ndimage import shift as spline_shift
from scipy.signal import resample_poly

matplotlib.use("Agg")
import matplotlib.pyplot as plt


SCRIPT_DIR = Path(__file__).resolve().parent
FINAL_DIR = SCRIPT_DIR.parent
ROOT = FINAL_DIR.parent
SYSTEM_TEST_DIR = ROOT / "tr_algorithm_tests" / "system_tests"
for path in (SCRIPT_DIR, ROOT, SYSTEM_TEST_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from gardner_clearcode3promax import (
    GardnerClearcodeOptions,
    gardner_clearcode3promax_shared_retime,
)
from godard_nco_lagrange import godard_nco_lagrange_shared_retime
import distance_frequency_fastpath as fastpath
import run_first_order_system_metrics as common


DATA_DIR = ROOT / "26"
RESULT_DIR = FINAL_DIR / "results" / "nco_lagrange_accuracy"
CACHE_DIR = FINAL_DIR / "cache" / "sp2_baseband_2sps"

RAW_LIMIT = 10_000_000
MAX_2SPS_SAMPLES = 1_200_000
SPS = 2.0
SYMBOL_PERIOD_PS = 1e12 / common.SYMBOL_RATE
PHASE_OFFSETS_UI = np.arange(-0.4, 0.4001, 0.1)
FREQUENCY_DIFFERENCES_PPM = np.arange(-5.0, 5.0001, 1.0)

OPTIONS = GardnerClearcodeOptions(
    reg_bit=16,
    npar=64,
    filter_type="lag",
    kp=5.41e-2,
    ki=3.82e-6,
    u_start=0.5,
    cal_delay=0,
    normalize_output=False,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--file-ids", type=int, nargs="+", default=list(range(201, 221))
    )
    parser.add_argument("--raw-limit", type=int, default=RAW_LIMIT)
    parser.add_argument("--max-2sps-samples", type=int, default=MAX_2SPS_SAMPLES)
    parser.add_argument(
        "--phase-offsets-ui", type=float, nargs="+", default=PHASE_OFFSETS_UI
    )
    parser.add_argument(
        "--frequency-differences-ppm",
        type=float,
        nargs="+",
        default=FREQUENCY_DIFFERENCES_PPM,
    )
    parser.add_argument("--overwrite-cache", action="store_true")
    parser.add_argument("--summarize-only", action="store_true")
    return parser.parse_args()


def load_h5_prefix(file_id: int, limit: int) -> tuple[np.ndarray, np.ndarray]:
    path = DATA_DIR / f"sp{file_id:03d}.h5"
    if not path.exists():
        raise FileNotFoundError(path)
    channels = []
    with h5py.File(path, "r") as handle:
        for channel_name in ("Channel 2", "Channel 3"):
            group = handle[f"/Waveforms/{channel_name}"]
            dataset = group[f"{channel_name}Data"]
            count = min(int(limit), int(dataset.shape[0]))
            values = np.asarray(dataset[:count], dtype=np.float64)
            values *= float(group.attrs["YInc"])
            values += float(group.attrs["YOrg"])
            channels.append(values)
    return channels[0], channels[1]


def baseband_resample_to_2sps(signal: np.ndarray) -> np.ndarray:
    input_sps = int(round(common.ADC_RATE / common.SYMBOL_RATE))
    samples = np.asarray(signal, dtype=np.complex128)
    phase = np.exp(
        -1j
        * 2.0
        * np.pi
        * common.FREQUENCY_SHIFT
        * np.arange(samples.size, dtype=float)
        / common.ADC_RATE
    )
    divisor = np.gcd(input_sps, 2)
    return resample_poly(
        samples * phase,
        2 // divisor,
        input_sps // divisor,
        padtype="line",
    )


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
    # Remove filter boundaries and use the same bounded record length for all
    # captures and all injected conditions.
    edge = min(2048, max(0, waveform.size // 20))
    waveform = np.asarray(waveform[edge : waveform.size - edge], dtype=np.complex128)
    waveform = waveform[: min(max_samples, waveform.size)].copy()
    np.save(cache, waveform)
    return waveform


def inject_phase_error(signal: np.ndarray, phase_ui: float) -> np.ndarray:
    delay_samples = float(phase_ui) * SPS
    if abs(delay_samples) < 1e-15:
        return signal.copy()
    # Cubic B-spline shifting is independent of the four-point Lagrange
    # interpolator used by the compensator.
    return np.asarray(
        spline_shift(
            signal,
            shift=delay_samples,
            order=3,
            mode="nearest",
            prefilter=True,
        ),
        dtype=np.complex128,
    )


def inject_frequency_difference(signal: np.ndarray, difference_ppm: float) -> np.ndarray:
    if abs(difference_ppm) < 1e-15:
        return signal.copy()
    scale = 1.0 / (1.0 + float(difference_ppm) * 1e-6)
    output_count = int(signal.size - 32)
    source_positions = scale * np.arange(output_count, dtype=np.float64)
    interpolator = interp1d(
        np.arange(signal.size, dtype=np.float64),
        signal,
        kind="cubic",
        copy=False,
        bounds_error=True,
        assume_sorted=True,
    )
    return np.asarray(interpolator(source_positions), dtype=np.complex128)


def run_retimer(signal: np.ndarray, algorithm: str):
    if algorithm == "Gardner":
        _, result = gardner_clearcode3promax_shared_retime(
            signal,
            options=OPTIONS,
        )
        error = result.error
        loop_output = result.w_i
    elif algorithm == "Godard":
        _, result = godard_nco_lagrange_shared_retime(
            signal,
            options=OPTIONS,
            roll_off=common.ROLL_OFF,
        )
        error = result.timing_error_ui
        loop_output = result.loop_output
    else:
        raise ValueError(algorithm)
    return result, np.asarray(error), np.asarray(loop_output)


def tail_median(values: np.ndarray) -> float:
    array = np.asarray(values, dtype=float)
    start = max(4, int(0.8 * array.size))
    return float(np.median(array[start:]))


def wrap_phase_samples(value: float) -> float:
    return float((value + 1.0) % 2.0 - 1.0)


def append_csv(path: Path, rows: list[dict]) -> None:
    frame = pd.DataFrame(rows)
    if path.exists():
        existing = pd.read_csv(path)
        key_columns = [
            col
            for col in ("file_id", "algorithm", "injected_phase_ui", "injected_frequency_difference_ppm")
            if col in frame.columns
        ]
        keys = set(tuple(row) for row in frame[key_columns].itertuples(index=False, name=None))
        keep = [
            tuple(row) not in keys
            for row in existing[key_columns].itertuples(index=False, name=None)
        ]
        frame = pd.concat((existing.loc[keep], frame), ignore_index=True)
    frame.to_csv(path, index=False)


def run_phase_tests(file_id: int, waveform: np.ndarray, offsets: np.ndarray) -> list[dict]:
    rows: list[dict] = []
    baselines = {}
    for algorithm in ("Gardner", "Godard"):
        result, _, _ = run_retimer(waveform, algorithm)
        baselines[algorithm] = tail_median(result.u_unwrapped)

    for phase_ui in offsets:
        shifted = inject_phase_error(waveform, float(phase_ui))
        for algorithm in ("Gardner", "Godard"):
            started = time.perf_counter()
            result, error, loop_output = run_retimer(shifted, algorithm)
            delta_samples = wrap_phase_samples(
                tail_median(result.u_unwrapped) - baselines[algorithm]
            )
            # scipy.ndimage.shift defines a positive injected shift as a
            # waveform delay.  The NCO interpolation position is the applied
            # correction, so the received sampling-phase error has the
            # opposite sign.
            estimate_ui = -delta_samples / SPS
            error_ui = estimate_ui - float(phase_ui)
            rows.append(
                {
                    "file_id": file_id,
                    "algorithm": algorithm,
                    "injected_phase_ui": float(phase_ui),
                    "estimated_phase_ui": estimate_ui,
                    "phase_error_ui": error_ui,
                    "absolute_phase_error_ui": abs(error_ui),
                    "phase_error_ps": error_ui * SYMBOL_PERIOD_PS,
                    "absolute_phase_error_ps": abs(error_ui) * SYMBOL_PERIOD_PS,
                    "tail_nco_position_2sps_samples": tail_median(result.u_unwrapped),
                    "baseline_nco_position_2sps_samples": baselines[algorithm],
                    "tail_detector_error_rms": float(
                        np.sqrt(np.mean(error[int(0.8 * len(error)) :] ** 2))
                    ),
                    "tail_loop_output_mean": float(
                        np.mean(loop_output[int(0.8 * len(loop_output)) :])
                    ),
                    "net_sample_slip": int(result.output_length - result.input_length),
                    "elapsed_s": time.perf_counter() - started,
                }
            )
        del shifted
    return rows


def run_frequency_tests(
    file_id: int,
    waveform: np.ndarray,
    differences_ppm: np.ndarray,
) -> list[dict]:
    rows: list[dict] = []
    baselines = {}
    for algorithm in ("Gardner", "Godard"):
        result, _, _ = run_retimer(waveform, algorithm)
        baselines[algorithm] = float(result.estimated_sfo * 1e6)

    for difference_ppm in differences_ppm:
        shifted = inject_frequency_difference(waveform, float(difference_ppm))
        for algorithm in ("Gardner", "Godard"):
            started = time.perf_counter()
            result, error, loop_output = run_retimer(shifted, algorithm)
            total_estimate_ppm = float(result.estimated_sfo * 1e6)
            estimate_ppm = total_estimate_ppm - baselines[algorithm]
            estimation_error_ppm = estimate_ppm - float(difference_ppm)
            rows.append(
                {
                    "file_id": file_id,
                    "algorithm": algorithm,
                    "injected_frequency_difference_ppm": float(difference_ppm),
                    "estimated_frequency_difference_ppm": estimate_ppm,
                    "frequency_estimation_error_ppm": estimation_error_ppm,
                    "absolute_frequency_estimation_error_ppm": abs(estimation_error_ppm),
                    "unsubtracted_frequency_estimate_ppm": total_estimate_ppm,
                    "baseline_frequency_estimate_ppm": baselines[algorithm],
                    "tail_detector_error_rms": float(
                        np.sqrt(np.mean(error[int(0.8 * len(error)) :] ** 2))
                    ),
                    "tail_loop_output_mean": float(
                        np.mean(loop_output[int(0.8 * len(loop_output)) :])
                    ),
                    "net_sample_slip": int(result.output_length - result.input_length),
                    "elapsed_s": time.perf_counter() - started,
                }
            )
        del shifted
    return rows


def make_summary(phase: pd.DataFrame, frequency: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    phase_rows = []
    for algorithm, all_rows in phase.groupby("algorithm"):
        rows = all_rows[np.abs(all_rows["injected_phase_ui"]) > 1e-12]
        phase_rows.append(
            {
                "algorithm": algorithm,
                "all_trials": int(len(all_rows)),
                "evaluated_nonzero_trials": int(len(rows)),
                "mean_error_ui": float(rows["phase_error_ui"].mean()),
                "mean_absolute_error_ui": float(rows["absolute_phase_error_ui"].mean()),
                "rmse_ui": float(np.sqrt(np.mean(np.square(rows["phase_error_ui"])))),
                "maximum_absolute_error_ui": float(rows["absolute_phase_error_ui"].max()),
                "mean_absolute_error_ps": float(rows["absolute_phase_error_ps"].mean()),
                "rmse_ps": float(np.sqrt(np.mean(np.square(rows["phase_error_ps"])))),
                "maximum_absolute_error_ps": float(rows["absolute_phase_error_ps"].max()),
            }
        )
    phase_summary = pd.DataFrame(phase_rows)

    frequency_rows = []
    for algorithm, all_rows in frequency.groupby("algorithm"):
        rows = all_rows[
            np.abs(all_rows["injected_frequency_difference_ppm"]) > 1e-12
        ]
        frequency_rows.append(
            {
                "algorithm": algorithm,
                "all_trials": int(len(all_rows)),
                "evaluated_nonzero_trials": int(len(rows)),
                "mean_error_ppm": float(rows["frequency_estimation_error_ppm"].mean()),
                "mean_absolute_error_ppm": float(rows["absolute_frequency_estimation_error_ppm"].mean()),
                "rmse_ppm": float(
                    np.sqrt(np.mean(np.square(rows["frequency_estimation_error_ppm"])))
                ),
                "maximum_absolute_error_ppm": float(
                    rows["absolute_frequency_estimation_error_ppm"].max()
                ),
            }
        )
    frequency_summary = pd.DataFrame(frequency_rows)
    return phase_summary, frequency_summary


def plot_results(phase: pd.DataFrame, frequency: pd.DataFrame) -> None:
    colors = {"Gardner": "#2F6B9A", "Godard": "#D87532"}
    linestyles = {"Gardner": "-", "Godard": "--"}
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["SimSun", "Microsoft YaHei", "DejaVu Sans"],
            "axes.unicode_minus": False,
            "font.size": 10,
            "axes.linewidth": 0.9,
        }
    )

    phase_grouped = (
        phase.groupby(["algorithm", "injected_phase_ui"], as_index=False)
        .agg(
            mean_estimate=("estimated_phase_ui", "mean"),
            std_estimate=("estimated_phase_ui", "std"),
            mean_abs_error=("absolute_phase_error_ui", "mean"),
        )
    )
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.0))
    lim = 0.44
    axes[0].plot([-lim, lim], [-lim, lim], color="black", linewidth=1.1, label="理想值")
    for algorithm, group in phase_grouped.groupby("algorithm"):
        group = group.sort_values("injected_phase_ui")
        axes[0].errorbar(
            group["injected_phase_ui"],
            group["mean_estimate"],
            yerr=group["std_estimate"].fillna(0.0),
            color=colors[algorithm],
            linestyle=linestyles[algorithm],
            marker="o" if algorithm == "Gardner" else "s",
            markersize=4,
            linewidth=1.4,
            capsize=2.5,
            label=algorithm,
        )
        axes[1].plot(
            group["injected_phase_ui"],
            group["mean_abs_error"],
            color=colors[algorithm],
            linestyle=linestyles[algorithm],
            marker="o" if algorithm == "Gardner" else "s",
            markersize=4,
            linewidth=1.4,
            label=algorithm,
        )
    axes[0].set(xlabel="注入采样相位误差 / UI", ylabel="估计采样相位误差 / UI", xlim=(-lim, lim), ylim=(-lim, lim))
    axes[1].set(xlabel="注入采样相位误差 / UI", ylabel="平均绝对误差 / UI")
    for axis in axes:
        axis.grid(True, color="#D9D9D9", linewidth=0.6)
        axis.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(RESULT_DIR / "phase_estimation_accuracy.png", dpi=300)
    fig.savefig(RESULT_DIR / "phase_estimation_accuracy.pdf")
    plt.close(fig)

    frequency_grouped = (
        frequency.groupby(["algorithm", "injected_frequency_difference_ppm"], as_index=False)
        .agg(
            mean_estimate=("estimated_frequency_difference_ppm", "mean"),
            std_estimate=("estimated_frequency_difference_ppm", "std"),
            mean_abs_error=("absolute_frequency_estimation_error_ppm", "mean"),
        )
    )
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.0))
    fmin = float(frequency["injected_frequency_difference_ppm"].min())
    fmax = float(frequency["injected_frequency_difference_ppm"].max())
    margin = max(0.5, 0.05 * (fmax - fmin))
    axes[0].plot([fmin, fmax], [fmin, fmax], color="black", linewidth=1.1, label="理想值")
    for algorithm, group in frequency_grouped.groupby("algorithm"):
        group = group.sort_values("injected_frequency_difference_ppm")
        axes[0].errorbar(
            group["injected_frequency_difference_ppm"],
            group["mean_estimate"],
            yerr=group["std_estimate"].fillna(0.0),
            color=colors[algorithm],
            linestyle=linestyles[algorithm],
            marker="o" if algorithm == "Gardner" else "s",
            markersize=4,
            linewidth=1.4,
            capsize=2.5,
            label=algorithm,
        )
        axes[1].plot(
            group["injected_frequency_difference_ppm"],
            group["mean_abs_error"],
            color=colors[algorithm],
            linestyle=linestyles[algorithm],
            marker="o" if algorithm == "Gardner" else "s",
            markersize=4,
            linewidth=1.4,
            label=algorithm,
        )
    axes[0].set(
        xlabel="注入采样时钟频差 / ppm",
        ylabel="估计采样时钟频差 / ppm",
        xlim=(fmin - margin, fmax + margin),
        ylim=(fmin - margin, fmax + margin),
    )
    axes[1].set(xlabel="注入采样时钟频差 / ppm", ylabel="平均绝对误差 / ppm")
    for axis in axes:
        axis.grid(True, color="#D9D9D9", linewidth=0.6)
        axis.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(RESULT_DIR / "frequency_estimation_accuracy.png", dpi=300)
    fig.savefig(RESULT_DIR / "frequency_estimation_accuracy.pdf")
    plt.close(fig)


def main() -> None:
    args = parse_args()
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    phase_path = RESULT_DIR / "phase_estimation_runs.csv"
    frequency_path = RESULT_DIR / "frequency_estimation_runs.csv"

    if not args.summarize_only:
        for file_id in args.file_ids:
            print(f"sp{file_id:03d}: preparing 2-sps quantum-band waveform", flush=True)
            waveform = prepare_2sps(
                file_id,
                int(args.raw_limit),
                int(args.max_2sps_samples),
                bool(args.overwrite_cache),
            )
            print(f"sp{file_id:03d}: phase tests", flush=True)
            phase_rows = run_phase_tests(
                file_id, waveform, np.asarray(args.phase_offsets_ui, dtype=float)
            )
            append_csv(phase_path, phase_rows)
            print(f"sp{file_id:03d}: frequency-difference tests", flush=True)
            frequency_rows = run_frequency_tests(
                file_id,
                waveform,
                np.asarray(args.frequency_differences_ppm, dtype=float),
            )
            append_csv(frequency_path, frequency_rows)
            del waveform
            gc.collect()

    phase = pd.read_csv(phase_path)
    frequency = pd.read_csv(frequency_path)
    phase["injected_phase_ui"] = phase["injected_phase_ui"].astype(float).round(12)
    frequency["injected_frequency_difference_ppm"] = (
        frequency["injected_frequency_difference_ppm"].astype(float).round(12)
    )
    phase = phase.drop_duplicates(
        ["file_id", "algorithm", "injected_phase_ui"], keep="last"
    )
    frequency = frequency.drop_duplicates(
        ["file_id", "algorithm", "injected_frequency_difference_ppm"], keep="last"
    )
    selected_files = {int(value) for value in args.file_ids}
    selected_phases = np.asarray(args.phase_offsets_ui, dtype=float)
    selected_frequencies = np.asarray(args.frequency_differences_ppm, dtype=float)
    phase = phase[
        phase["file_id"].astype(int).isin(selected_files)
        & phase["injected_phase_ui"].apply(
            lambda value: bool(np.any(np.isclose(float(value), selected_phases, atol=1e-12)))
        )
    ].copy()
    frequency = frequency[
        frequency["file_id"].astype(int).isin(selected_files)
        & frequency["injected_frequency_difference_ppm"].apply(
            lambda value: bool(np.any(np.isclose(float(value), selected_frequencies, atol=1e-12)))
        )
    ].copy()
    phase.to_csv(phase_path, index=False)
    frequency.to_csv(frequency_path, index=False)
    phase_summary, frequency_summary = make_summary(phase, frequency)
    phase_summary.to_csv(RESULT_DIR / "phase_estimation_summary.csv", index=False)
    frequency_summary.to_csv(RESULT_DIR / "frequency_estimation_summary.csv", index=False)
    plot_results(phase, frequency)

    metadata = {
        "captures": [int(value) for value in args.file_ids],
        "source_directory": str(DATA_DIR),
        "raw_prefix_samples": int(args.raw_limit),
        "2sps_samples_per_capture": int(args.max_2sps_samples),
        "symbol_rate_hz": common.SYMBOL_RATE,
        "receiver_samples_per_symbol": 2,
        "phase_offsets_ui": [float(value) for value in args.phase_offsets_ui],
        "frequency_differences_ppm": [float(value) for value in args.frequency_differences_ppm],
        "gardner_version": "gardner_clearcode3promax",
        "timing_error_detectors": ["Gardner", "Godard"],
        "loop_filter": {"type": "PI", "kp": OPTIONS.kp, "ki": OPTIONS.ki},
        "nco_initial_fractional_interval": OPTIONS.u_start,
        "interpolator": "four-point cubic Lagrange",
        "phase_injection": "cubic B-spline shift at 2 sps",
        "frequency_injection": "cubic interpolation time scaling at 2 sps",
        "known_symbol_values_used_by_timing_detector": False,
    }
    (RESULT_DIR / "test_metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("Phase summary")
    print(phase_summary.to_string(index=False))
    print("Frequency summary")
    print(frequency_summary.to_string(index=False))
    print(f"Results: {RESULT_DIR}")


if __name__ == "__main__":
    main()
