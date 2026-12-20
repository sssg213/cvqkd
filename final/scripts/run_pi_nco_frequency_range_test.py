"""Measure the frequency-difference range of the shared PI/NCO retimer.

One representative sp201 waveform is used.  Controlled clock-frequency
differences are injected by centre-aligned cubic time scaling with guard
samples at both ends.  Gardner and Godard drive the same PI loop, NCO and
four-point Lagrange interpolator.  Detection is evaluated from the unwrapped
NCO trajectory; compensation is checked against the zero-offset output by an
independent block-correlation drift estimate and by the expected sample-slip
count.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time
import traceback

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.interpolate import interp1d
from scipy.signal import correlate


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
    common,
    prepare_2sps,
)


RESULT_DIR = FINAL_DIR / "results" / "pi_nco_frequency_range_sp201"
RUNS_PATH = RESULT_DIR / "frequency_range_runs.csv"
SUMMARY_PATH = RESULT_DIR / "frequency_range_summary.csv"
ROBUST_SUMMARY_PATH = RESULT_DIR / "phase_robust_frequency_range_summary.csv"
PAIRED_PATH = RESULT_DIR / "paired_algorithm_comparison.csv"
METADATA_PATH = RESULT_DIR / "test_metadata.json"

ALGORITHMS = ("Gardner", "Godard")
DEFAULT_FILE_ID = 201
DEFAULT_INJECTED_SAMPLES = 1_000_000
SPS = 2.0
TAIL_LOCAL_WINDOWS = 4
DETECTION_ABSOLUTE_TOLERANCE_PPM = 2.0
DETECTION_RELATIVE_TOLERANCE = 0.02
MAX_RESIDUAL_DRIFT_UI = 0.05
MAX_SAMPLE_SLIP_ERROR = 2.0
MIN_CORRELATION = 0.80
ROBUST_PHASE_OFFSETS_UI = (-0.4, -0.2, 0.0, 0.2, 0.4)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--file-id", type=int, default=DEFAULT_FILE_ID)
    parser.add_argument("--raw-limit", type=int, default=RAW_LIMIT)
    parser.add_argument("--max-2sps-samples", type=int, default=MAX_2SPS_SAMPLES)
    parser.add_argument(
        "--injected-samples", type=int, default=DEFAULT_INJECTED_SAMPLES
    )
    parser.add_argument(
        "--frequency-differences-ppm",
        type=float,
        nargs="+",
        required=True,
    )
    parser.add_argument(
        "--phase-offsets-ui", type=float, nargs="+", default=[0.0]
    )
    parser.add_argument(
        "--algorithms", choices=ALGORITHMS, nargs="+", default=list(ALGORITHMS)
    )
    parser.add_argument("--stage", default="unspecified")
    parser.add_argument("--overwrite-cache", action="store_true")
    parser.add_argument("--overwrite-points", action="store_true")
    parser.add_argument("--summarize-only", action="store_true")
    return parser.parse_args()


def make_injector(base: np.ndarray):
    source = np.asarray(base, dtype=np.complex128).reshape(-1)
    grid = np.arange(source.size, dtype=np.float64)
    interpolator = interp1d(
        grid,
        source,
        kind="cubic",
        copy=False,
        bounds_error=True,
        assume_sorted=True,
    )

    def inject(
        requested_ppm: float, phase_ui: float, output_samples: int
    ) -> tuple[np.ndarray, dict[str, float]]:
        epsilon = float(requested_ppm) * 1e-6
        if 1.0 + epsilon <= 0.0:
            raise ValueError("frequency difference must be greater than -1e6 ppm")
        source_step = 1.0 / (1.0 + epsilon)
        output_index = np.arange(int(output_samples), dtype=np.float64)
        source_centre = 0.5 * (source.size - 1)
        output_centre = 0.5 * (int(output_samples) - 1)
        positions = (
            source_centre
            + source_step * (output_index - output_centre)
            - float(phase_ui) * SPS
        )
        if positions[0] < 2.0 or positions[-1] > source.size - 3.0:
            raise ValueError(
                "injection positions exceed the cubic-interpolation guard: "
                f"[{positions[0]:.3f}, {positions[-1]:.3f}] for {source.size} samples"
            )
        values = np.asarray(interpolator(positions), dtype=np.complex128)
        realized_ppm = (1.0 / source_step - 1.0) * 1e6
        return values, {
            "source_step": float(source_step),
            "source_position_start": float(positions[0]),
            "source_position_stop": float(positions[-1]),
            "realized_frequency_difference_ppm": float(realized_ppm),
        }

    return inject


def retime(signal: np.ndarray, algorithm: str):
    if algorithm == "Gardner":
        outputs, result = gardner_clearcode3promax_shared_retime(
            signal, options=OPTIONS
        )
        detector_error = np.asarray(result.error, dtype=float)
        loop_output = np.asarray(result.w_i, dtype=float)
    elif algorithm == "Godard":
        outputs, result = godard_nco_lagrange_shared_retime(
            signal,
            options=OPTIONS,
            roll_off=common.ROLL_OFF,
        )
        detector_error = np.asarray(result.timing_error_ui, dtype=float)
        loop_output = np.asarray(result.loop_output, dtype=float)
    else:
        raise ValueError(algorithm)
    return (
        np.asarray(outputs[0], dtype=np.complex128),
        result,
        detector_error,
        loop_output,
    )


def tail_rms(values: np.ndarray) -> float:
    array = np.asarray(values, dtype=float)
    start = max(4, int(0.8 * array.size))
    return float(np.sqrt(np.mean(np.square(array[start:]))))


def local_sfo_estimates_ppm(result) -> np.ndarray:
    trajectory = np.asarray(result.u_unwrapped, dtype=float)
    positions = np.arange(trajectory.size, dtype=float) * float(OPTIONS.npar)
    start = int(0.8 * trajectory.size)
    edges = np.linspace(start, trajectory.size, TAIL_LOCAL_WINDOWS + 1, dtype=int)
    estimates = []
    for left, right in zip(edges[:-1], edges[1:]):
        if right - left < 8:
            continue
        slope = float(np.polyfit(positions[left:right], trajectory[left:right], 1)[0])
        estimates.append(-slope * 1e6)
    return np.asarray(estimates, dtype=float)


def parabolic_peak(values: np.ndarray, index: int) -> float:
    if index <= 0 or index >= len(values) - 1:
        return float(index)
    left, centre, right = map(float, values[index - 1 : index + 2])
    denominator = left - 2.0 * centre + right
    if abs(denominator) <= np.finfo(float).eps:
        return float(index)
    offset = 0.5 * (left - right) / denominator
    return float(index + np.clip(offset, -0.5, 0.5))


def estimate_relative_drift(
    reference: np.ndarray,
    corrected: np.ndarray,
    requested_ppm: float,
) -> dict[str, float | list[float]]:
    reference = np.asarray(reference, dtype=np.complex128)
    corrected = np.asarray(corrected, dtype=np.complex128)
    common_length = min(reference.size, corrected.size)
    block_size = min(16384, max(4096, common_length // 40))
    if common_length < 6 * block_size:
        raise ValueError("corrected output is too short for block-correlation drift")

    estimated_edge_shift = abs(float(requested_ppm)) * 1e-6 * common_length / 2.0
    max_lag = int(max(2048, min(common_length // 8, estimated_edge_shift + 1024)))
    centres = np.linspace(
        int(0.22 * common_length),
        int(0.78 * common_length),
        7,
        dtype=int,
    )
    delays = []
    correlations = []
    used_centres = []
    for centre in centres:
        test_start = int(centre - block_size // 2)
        test_stop = test_start + block_size
        test_block = corrected[test_start:test_stop]
        reference_start = max(0, test_start - max_lag)
        reference_stop = min(reference.size, test_stop + max_lag)
        reference_window = reference[reference_start:reference_stop]
        if reference_window.size < test_block.size:
            continue
        correlation = correlate(
            reference_window, test_block, mode="valid", method="fft"
        )
        magnitude = np.abs(correlation)
        peak_index = int(np.argmax(magnitude))
        fractional_peak = parabolic_peak(magnitude, peak_index)
        reference_match_start = reference_start + fractional_peak
        delay = reference_match_start - test_start
        integer_start = reference_start + peak_index
        reference_block = reference[integer_start : integer_start + block_size]
        coefficient = float(
            np.abs(np.vdot(test_block, reference_block))
            / (
                np.linalg.norm(test_block)
                * np.linalg.norm(reference_block)
                + np.finfo(float).tiny
            )
        )
        used_centres.append(float(centre))
        delays.append(float(delay))
        correlations.append(coefficient)

    if len(delays) < 5:
        raise ValueError("fewer than five valid block-correlation delays")
    centres_array = np.asarray(used_centres, dtype=float)
    delays_array = np.asarray(delays, dtype=float)
    slope, intercept = np.polyfit(centres_array, delays_array, 1)
    fitted = intercept + slope * centres_array
    fit_rms_samples = float(np.sqrt(np.mean(np.square(delays_array - fitted))))
    residual_ppm = float((1.0 / (1.0 + slope) - 1.0) * 1e6)
    centre_span_samples = float(centres_array[-1] - centres_array[0])
    evaluation_symbols = centre_span_samples / SPS
    accumulated_drift_ui = float(abs(slope) * centre_span_samples / SPS)
    return {
        "independent_residual_frequency_ppm": residual_ppm,
        "independent_residual_accumulated_drift_ui": accumulated_drift_ui,
        "correlation_fit_rms_samples": fit_rms_samples,
        "correlation_delay_slope": float(slope),
        "correlation_minimum": float(np.min(correlations)),
        "correlation_median": float(np.median(correlations)),
        "correlation_delays_samples": delays,
        "correlation_centres_samples": used_centres,
        "evaluation_symbols": evaluation_symbols,
    }


def key_mask(frame: pd.DataFrame, row: dict) -> pd.Series:
    return (
        (frame["file_id"].astype(int) == int(row["file_id"]))
        & (frame["algorithm"] == row["algorithm"])
        & np.isclose(
            frame["requested_frequency_difference_ppm"].astype(float),
            float(row["requested_frequency_difference_ppm"]),
            atol=1e-9,
            rtol=0.0,
        )
        & np.isclose(
            frame["initial_phase_offset_ui"].astype(float),
            float(row["initial_phase_offset_ui"]),
            atol=1e-12,
            rtol=0.0,
        )
    )


def upsert_row(path: Path, row: dict) -> None:
    new = pd.DataFrame([row])
    if path.exists():
        old = pd.read_csv(path)
        old = old.loc[~key_mask(old, row)]
        new = pd.concat((old, new), ignore_index=True)
    new.sort_values(
        ["initial_phase_offset_ui", "requested_frequency_difference_ppm", "algorithm"]
    ).to_csv(path, index=False)


def point_exists(frame: pd.DataFrame, row: dict) -> bool:
    return bool(key_mask(frame, row).any())


def recompute_derived_pass_columns(frame: pd.DataFrame) -> pd.DataFrame:
    """Apply the recorded pass criteria to all persisted rows."""

    result = frame.copy()
    ok = result["status"].eq("ok")
    expected_rounded = np.rint(
        pd.to_numeric(result.get("expected_net_sample_slip"), errors="coerce")
    )
    result["expected_net_sample_slip_rounded"] = expected_rounded
    result["sample_slip_error"] = (
        pd.to_numeric(result.get("actual_net_sample_slip_delta"), errors="coerce")
        - expected_rounded
    )
    result["sample_slip_ok"] = (
        ok & result["sample_slip_error"].abs().le(MAX_SAMPLE_SLIP_ERROR)
    )
    for column in (
        "detection_pass",
        "second_pass_residual_consistency_ok",
        "independent_residual_drift_ok",
        "correlation_ok",
    ):
        result[column] = result[column].fillna(False).astype(bool)
    independent_residual = pd.to_numeric(
        result.get("independent_residual_frequency_ppm"), errors="coerce"
    )
    residual_tolerance = pd.to_numeric(
        result.get("detection_tolerance_ppm"), errors="coerce"
    )
    result["independent_residual_frequency_ok"] = (
        ok & independent_residual.abs().le(residual_tolerance)
    )
    result["frequency_compensation_pass"] = (
        ok
        & result["detection_pass"]
        & result["second_pass_residual_consistency_ok"]
        & result["independent_residual_frequency_ok"]
        & result["correlation_ok"]
    )
    result["strict_frame_compensation_pass"] = (
        ok
        & result["frequency_compensation_pass"]
        & result["sample_slip_ok"]
        & result["independent_residual_drift_ok"]
    )
    # Retain the original field name for compatibility with earlier result files.
    result["compensation_pass"] = result["strict_frame_compensation_pass"]
    return result


def make_success_row(
    *,
    file_id: int,
    algorithm: str,
    stage: str,
    phase_ui: float,
    requested_ppm: float,
    injection: dict[str, float],
    baseline: dict,
    corrected: np.ndarray,
    result,
    detector_error: np.ndarray,
    loop_output: np.ndarray,
    residual_result,
    residual_detector_error: np.ndarray,
    drift: dict,
    elapsed_s: float,
) -> dict:
    realized_ppm = float(injection["realized_frequency_difference_ppm"])
    total_estimate_ppm = float(result.estimated_sfo * 1e6)
    estimate_ppm = total_estimate_ppm - float(baseline["total_estimate_ppm"])
    estimation_error_ppm = estimate_ppm - realized_ppm
    local_total = local_sfo_estimates_ppm(result)
    local_baseline = np.asarray(baseline["local_estimates_ppm"], dtype=float)
    local_count = min(local_total.size, local_baseline.size)
    local_increment = local_total[:local_count] - local_baseline[:local_count]
    local_errors = local_increment - realized_ppm
    tolerance_ppm = max(
        DETECTION_ABSOLUTE_TOLERANCE_PPM,
        DETECTION_RELATIVE_TOLERANCE * abs(realized_ppm),
    )
    sign_ok = bool(
        abs(realized_ppm) < 1e-12 or estimate_ppm * realized_ppm > 0.0
    )
    finite_ok = bool(
        np.isfinite(total_estimate_ppm)
        and np.all(np.isfinite(local_increment))
        and np.isfinite(float(residual_result.estimated_sfo))
    )
    global_estimate_ok = bool(abs(estimation_error_ppm) <= tolerance_ppm)
    local_estimates_ok = bool(
        local_count == TAIL_LOCAL_WINDOWS
        and np.all(np.abs(local_errors) <= tolerance_ppm)
    )
    detection_pass = bool(
        finite_ok and sign_ok and global_estimate_ok and local_estimates_ok
    )

    residual_total_ppm = float(residual_result.estimated_sfo * 1e6)
    residual_ppm = residual_total_ppm - float(baseline["residual_total_ppm"])
    residual_consistency_ok = bool(abs(residual_ppm) <= tolerance_ppm)
    net_slip = int(result.output_length - result.input_length)
    net_slip_delta = int(net_slip - baseline["net_sample_slip"])
    expected_net_slip = float(result.input_length) * (
        float(injection["source_step"]) - 1.0
    )
    expected_net_slip_rounded = int(np.rint(expected_net_slip))
    sample_slip_error = float(net_slip_delta - expected_net_slip_rounded)
    sample_slip_ok = bool(abs(sample_slip_error) <= MAX_SAMPLE_SLIP_ERROR)
    independent_drift_ok = bool(
        float(drift["independent_residual_accumulated_drift_ui"])
        <= MAX_RESIDUAL_DRIFT_UI
    )
    correlation_ok = bool(float(drift["correlation_minimum"]) >= MIN_CORRELATION)
    independent_residual_frequency_ok = bool(
        abs(float(drift["independent_residual_frequency_ppm"])) <= tolerance_ppm
    )
    frequency_compensation_pass = bool(
        detection_pass
        and residual_consistency_ok
        and independent_residual_frequency_ok
        and correlation_ok
    )
    strict_frame_compensation_pass = bool(
        frequency_compensation_pass
        and sample_slip_ok
        and independent_drift_ok
    )
    return {
        "file_id": int(file_id),
        "capture": f"sp{file_id:03d}",
        "algorithm": algorithm,
        "scan_stage": stage,
        "initial_phase_offset_ui": float(phase_ui),
        "requested_frequency_difference_ppm": float(requested_ppm),
        "realized_frequency_difference_ppm": realized_ppm,
        "source_step_samples_per_output_sample": float(injection["source_step"]),
        "source_position_start": float(injection["source_position_start"]),
        "source_position_stop": float(injection["source_position_stop"]),
        "baseline_frequency_estimate_ppm": float(baseline["total_estimate_ppm"]),
        "unsubtracted_frequency_estimate_ppm": total_estimate_ppm,
        "estimated_injected_frequency_ppm": estimate_ppm,
        "frequency_estimation_error_ppm": estimation_error_ppm,
        "absolute_frequency_estimation_error_ppm": abs(estimation_error_ppm),
        "detection_tolerance_ppm": tolerance_ppm,
        "tail_local_estimates_ppm": json.dumps(local_increment.tolist()),
        "tail_local_maximum_absolute_error_ppm": (
            float(np.max(np.abs(local_errors))) if local_errors.size else np.nan
        ),
        "sign_ok": sign_ok,
        "global_estimate_ok": global_estimate_ok,
        "local_estimates_ok": local_estimates_ok,
        "detection_pass": detection_pass,
        "second_pass_residual_frequency_ppm": residual_ppm,
        "second_pass_residual_consistency_ok": residual_consistency_ok,
        "independent_residual_frequency_ppm": float(
            drift["independent_residual_frequency_ppm"]
        ),
        "independent_residual_accumulated_drift_ui": float(
            drift["independent_residual_accumulated_drift_ui"]
        ),
        "independent_residual_drift_ok": independent_drift_ok,
        "independent_residual_frequency_ok": independent_residual_frequency_ok,
        "correlation_fit_rms_samples": float(drift["correlation_fit_rms_samples"]),
        "correlation_delay_slope": float(drift.get("correlation_delay_slope", 0.0)),
        "correlation_minimum": float(drift["correlation_minimum"]),
        "correlation_median": float(drift["correlation_median"]),
        "correlation_ok": correlation_ok,
        "correlation_delays_samples": json.dumps(
            drift["correlation_delays_samples"]
        ),
        "correlation_centres_samples": json.dumps(
            drift["correlation_centres_samples"]
        ),
        "evaluation_symbols": float(drift["evaluation_symbols"]),
        "expected_net_sample_slip": expected_net_slip,
        "expected_net_sample_slip_rounded": expected_net_slip_rounded,
        "actual_net_sample_slip_delta": net_slip_delta,
        "sample_slip_error": sample_slip_error,
        "sample_slip_ok": sample_slip_ok,
        "frequency_compensation_pass": frequency_compensation_pass,
        "strict_frame_compensation_pass": strict_frame_compensation_pass,
        "compensation_pass": strict_frame_compensation_pass,
        "detector_error_tail_rms": tail_rms(detector_error),
        "residual_detector_error_tail_rms": tail_rms(residual_detector_error),
        "loop_output_tail_mean": float(
            np.mean(loop_output[int(0.8 * len(loop_output)) :])
        ),
        "input_samples": int(result.input_length),
        "output_samples": int(result.output_length),
        "net_sample_slip": net_slip,
        "corrected_output_samples": int(corrected.size),
        "status": "ok",
        "error": "",
        "elapsed_s": float(elapsed_s),
    }


def make_failure_row(
    *,
    file_id: int,
    algorithm: str,
    stage: str,
    phase_ui: float,
    requested_ppm: float,
    error: str,
    elapsed_s: float,
) -> dict:
    return {
        "file_id": int(file_id),
        "capture": f"sp{file_id:03d}",
        "algorithm": algorithm,
        "scan_stage": stage,
        "initial_phase_offset_ui": float(phase_ui),
        "requested_frequency_difference_ppm": float(requested_ppm),
        "realized_frequency_difference_ppm": float(requested_ppm),
        "detection_pass": False,
        "frequency_compensation_pass": False,
        "strict_frame_compensation_pass": False,
        "compensation_pass": False,
        "status": "failed",
        "error": error,
        "elapsed_s": float(elapsed_s),
    }


def boundary_row(group: pd.DataFrame, metric: str, direction: str) -> dict:
    if direction == "positive":
        side = group[group["realized_frequency_difference_ppm"] > 0].copy()
    else:
        side = group[group["realized_frequency_difference_ppm"] < 0].copy()
    side["magnitude"] = side["realized_frequency_difference_ppm"].abs()
    side = side.sort_values("magnitude")
    last_pass = 0.0
    first_fail = np.nan
    nonmonotonic_pass_beyond_failure = False
    failed_seen = False
    for row in side.itertuples(index=False):
        passed = bool(getattr(row, metric))
        magnitude = float(row.magnitude)
        if failed_seen and passed:
            nonmonotonic_pass_beyond_failure = True
        if not failed_seen and passed:
            last_pass = magnitude
        elif not passed and not failed_seen:
            first_fail = magnitude
            failed_seen = True
    return {
        "direction": direction,
        "metric": metric,
        "last_passing_tested_magnitude_ppm": last_pass,
        "first_failing_tested_magnitude_ppm": first_fail,
        "tested_points": int(len(side)),
        "no_failure_within_tested_range": bool(not failed_seen),
        "nonmonotonic_pass_beyond_failure": nonmonotonic_pass_beyond_failure,
    }


def write_summaries(runs: pd.DataFrame) -> None:
    valid = runs[np.isclose(runs["initial_phase_offset_ui"], 0.0)].copy()
    rows = []
    for algorithm, group in valid.groupby("algorithm"):
        for metric in (
            "detection_pass",
            "frequency_compensation_pass",
            "strict_frame_compensation_pass",
        ):
            for direction in ("negative", "positive"):
                row = boundary_row(group, metric, direction)
                row["algorithm"] = algorithm
                rows.append(row)
    pd.DataFrame(rows).to_csv(SUMMARY_PATH, index=False)

    robust = runs.copy()
    robust = robust[
        robust["initial_phase_offset_ui"].apply(
            lambda value: any(
                np.isclose(float(value), phase, atol=1e-12, rtol=0.0)
                for phase in ROBUST_PHASE_OFFSETS_UI
            )
        )
    ]
    robust_points = []
    metrics = (
        "detection_pass",
        "frequency_compensation_pass",
        "strict_frame_compensation_pass",
    )
    for (algorithm, requested_ppm), group in robust.groupby(
        ["algorithm", "requested_frequency_difference_ppm"]
    ):
        phases = sorted(group["initial_phase_offset_ui"].astype(float).tolist())
        if len(phases) != len(ROBUST_PHASE_OFFSETS_UI) or not all(
            any(np.isclose(phase, target, atol=1e-12, rtol=0.0) for phase in phases)
            for target in ROBUST_PHASE_OFFSETS_UI
        ):
            continue
        point = {
            "algorithm": algorithm,
            "realized_frequency_difference_ppm": float(
                group["realized_frequency_difference_ppm"].mean()
            ),
            "tested_phase_count": len(phases),
        }
        for metric in metrics:
            point[metric] = bool(group[metric].all())
        robust_points.append(point)

    robust_points_frame = pd.DataFrame(robust_points)
    robust_rows = []
    if not robust_points_frame.empty:
        for algorithm, group in robust_points_frame.groupby("algorithm"):
            for metric in metrics:
                for direction in ("negative", "positive"):
                    row = boundary_row(group, metric, direction)
                    row["algorithm"] = algorithm
                    row["phase_offsets_ui"] = json.dumps(
                        ROBUST_PHASE_OFFSETS_UI
                    )
                    robust_rows.append(row)
    pd.DataFrame(robust_rows).to_csv(ROBUST_SUMMARY_PATH, index=False)

    paired_columns = [
        "initial_phase_offset_ui",
        "requested_frequency_difference_ppm",
        "algorithm",
        "estimated_injected_frequency_ppm",
        "frequency_estimation_error_ppm",
        "independent_residual_frequency_ppm",
        "independent_residual_accumulated_drift_ui",
        "actual_net_sample_slip_delta",
        "detection_pass",
        "frequency_compensation_pass",
        "strict_frame_compensation_pass",
        "compensation_pass",
        "status",
    ]
    available = [column for column in paired_columns if column in runs.columns]
    runs[available].sort_values(
        ["initial_phase_offset_ui", "requested_frequency_difference_ppm", "algorithm"]
    ).to_csv(PAIRED_PATH, index=False)


def make_plots(runs: pd.DataFrame) -> None:
    data = runs[(runs["status"] == "ok") & np.isclose(runs["initial_phase_offset_ui"], 0.0)].copy()
    if data.empty:
        return
    colors = {"Gardner": "#2F5597", "Godard": "#C55A11"}
    markers = {"Gardner": "o", "Godard": "s"}
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["SimSun", "Microsoft YaHei", "DejaVu Sans"],
            "axes.unicode_minus": False,
            "mathtext.fontset": "stix",
            "font.size": 10,
            "axes.linewidth": 0.9,
            "pdf.fonttype": 42,
        }
    )
    figure, axes = plt.subplots(2, 1, figsize=(7.2, 6.4), sharex=True)
    limit = float(data["realized_frequency_difference_ppm"].abs().max())
    axes[0].plot([-limit, limit], [-limit, limit], color="black", linewidth=1.0, label="理想值")
    for algorithm in ALGORITHMS:
        group = data[data["algorithm"] == algorithm].sort_values(
            "realized_frequency_difference_ppm"
        )
        if group.empty:
            continue
        axes[0].plot(
            group["realized_frequency_difference_ppm"],
            group["estimated_injected_frequency_ppm"],
            color=colors[algorithm],
            marker=markers[algorithm],
            linewidth=1.3,
            markersize=4.5,
            label=algorithm,
        )
        axes[1].plot(
            group["realized_frequency_difference_ppm"],
            group["independent_residual_accumulated_drift_ui"].clip(lower=1e-9),
            color=colors[algorithm],
            marker=markers[algorithm],
            linewidth=1.3,
            markersize=4.5,
            label=algorithm,
        )
    axes[0].set_ylabel("估计频差 / ppm")
    axes[1].set_ylabel("残余累计漂移 / UI")
    axes[1].set_xlabel("注入频差 / ppm")
    axes[1].axhline(
        MAX_RESIDUAL_DRIFT_UI,
        color="black",
        linewidth=1.0,
        linestyle="--",
        label="补偿判据",
    )
    axes[1].set_yscale("log")
    for axis in axes:
        axis.grid(True, color="#D9D9D9", linewidth=0.6)
        axis.spines["top"].set_visible(False)
        axis.spines["right"].set_visible(False)
        axis.legend(frameon=False, ncol=3)
    figure.tight_layout()
    for suffix in ("png", "pdf"):
        figure.savefig(
            RESULT_DIR / f"frequency_range_estimation_and_residual.{suffix}",
            dpi=400,
            bbox_inches="tight",
            facecolor="white",
        )
    plt.close(figure)

    if ROBUST_SUMMARY_PATH.exists():
        summary = pd.read_csv(ROBUST_SUMMARY_PATH)
        range_rows = []
        labels = {
            "frequency_compensation_pass": "频差锁定与补偿",
            "strict_frame_compensation_pass": "累计漂移不超过0.05 UI",
        }
        for algorithm in ALGORITHMS:
            for metric in labels:
                subset = summary[
                    (summary["algorithm"] == algorithm)
                    & (summary["metric"] == metric)
                ]
                negative = subset[subset["direction"] == "negative"]
                positive = subset[subset["direction"] == "positive"]
                if negative.empty or positive.empty:
                    continue
                range_rows.append(
                    (
                        algorithm,
                        labels[metric],
                        -float(
                            negative.iloc[0]["last_passing_tested_magnitude_ppm"]
                        ),
                        float(
                            positive.iloc[0]["last_passing_tested_magnitude_ppm"]
                        ),
                    )
                )
        if range_rows:
            range_figure, axis = plt.subplots(figsize=(7.2, 3.4))
            y_positions = np.arange(len(range_rows))[::-1]
            for y, (algorithm, criterion, left, right) in zip(
                y_positions, range_rows
            ):
                color = colors[algorithm]
                axis.hlines(y, left, right, color=color, linewidth=4.0)
                axis.plot([left, right], [y, y], "o", color=color, markersize=6)
                axis.text(left - 8, y, f"{left:.0f}", ha="right", va="center")
                axis.text(right + 8, y, f"+{right:.0f}", ha="left", va="center")
            axis.axvline(0.0, color="black", linewidth=0.8)
            axis.set_yticks(
                y_positions,
                [f"{algorithm}：{criterion}" for algorithm, criterion, _, _ in range_rows],
            )
            axis.set_xlabel("频差 / ppm")
            axis.grid(True, axis="x", color="#D9D9D9", linewidth=0.6)
            axis.spines["top"].set_visible(False)
            axis.spines["right"].set_visible(False)
            range_figure.tight_layout()
            for suffix in ("png", "pdf"):
                range_figure.savefig(
                    RESULT_DIR / f"phase_robust_frequency_range.{suffix}",
                    dpi=400,
                    bbox_inches="tight",
                    facecolor="white",
                )
            plt.close(range_figure)


def write_metadata(args: argparse.Namespace, runs: pd.DataFrame) -> None:
    metadata = {
        "capture": f"sp{int(args.file_id):03d}",
        "source_directory": str(ROOT / "26"),
        "artificial_frequency_difference_injected": True,
        "frequency_injection": (
            "centre-aligned cubic interpolation with source step "
            "1/(1+frequency_difference); independent of the four-point "
            "Lagrange compensator"
        ),
        "algorithms": sorted(runs["algorithm"].dropna().unique().tolist()),
        "gardner_version": "gardner_clearcode3promax",
        "godard_timing_error": "phase of 32-frame averaged spectral correlation divided by 2*pi",
        "godard_empirical_scale_factor": None,
        "godard_agc": False,
        "shared_compensation": "PI loop, NCO, four-point cubic Lagrange interpolation",
        "pi_loop": {"kp": float(OPTIONS.kp), "ki": float(OPTIONS.ki)},
        "npar": int(OPTIONS.npar),
        "nco_initial_fractional_interval": float(OPTIONS.u_start),
        "raw_prefix_samples": int(args.raw_limit),
        "base_two_sps_samples": int(args.max_2sps_samples),
        "injected_two_sps_samples": int(args.injected_samples),
        "detection_criterion": {
            "global_and_each_tail_local_estimate_error_ppm": "max(2 ppm, 2% of absolute injected frequency difference)",
            "tail_local_windows": TAIL_LOCAL_WINDOWS,
            "sign_must_match": True,
        },
        "frequency_compensation_criterion": {
            "detection_must_pass": True,
            "independent_residual_frequency_tolerance": "same as detection tolerance",
            "block_correlation_minimum": MIN_CORRELATION,
            "second_pass_residual_consistency_tolerance": "same as detection tolerance",
        },
        "strict_frame_criterion": {
            "frequency_compensation_must_pass": True,
            "independent_residual_accumulated_drift_ui_max": MAX_RESIDUAL_DRIFT_UI,
            "sample_slip_error_max_samples": MAX_SAMPLE_SLIP_ERROR,
        },
        "phase_robust_boundary_offsets_ui": list(ROBUST_PHASE_OFFSETS_UI),
        "tested_frequency_differences_ppm": sorted(
            runs["requested_frequency_difference_ppm"].dropna().unique().tolist()
        ),
        "tested_initial_phase_offsets_ui": sorted(
            runs["initial_phase_offset_ui"].dropna().unique().tolist()
        ),
        "result_scope": (
            "Controlled frequency-range test on one representative recorded "
            "CV-QKD waveform; boundaries are reported as tested pass/fail brackets."
        ),
    }
    METADATA_PATH.write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def main() -> None:
    args = parse_args()
    if int(args.file_id) != DEFAULT_FILE_ID:
        raise ValueError(
            "This formal result directory is reserved for the representative sp201 scan"
        )
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    if args.summarize_only:
        runs = recompute_derived_pass_columns(pd.read_csv(RUNS_PATH))
        runs.to_csv(RUNS_PATH, index=False)
        write_summaries(runs)
        make_plots(runs)
        write_metadata(args, runs)
        return

    base = prepare_2sps(
        int(args.file_id),
        int(args.raw_limit),
        int(args.max_2sps_samples),
        bool(args.overwrite_cache),
    )
    if int(args.injected_samples) > base.size - 16:
        raise ValueError("injected-samples leaves no interpolation guard")
    inject = make_injector(base)

    requested_points = sorted(
        set(float(value) for value in args.frequency_differences_ppm) | {0.0}
    )
    algorithms = tuple(args.algorithms)
    phase_points = sorted(set(float(value) for value in args.phase_offsets_ui))
    for phase_ui in phase_points:
        zero_signal, zero_injection = inject(0.0, phase_ui, int(args.injected_samples))
        baselines: dict[str, dict] = {}
        for algorithm in algorithms:
            corrected, result, detector_error, loop_output = retime(
                zero_signal, algorithm
            )
            _, residual_result, residual_error, _ = retime(corrected, algorithm)
            baselines[algorithm] = {
                "corrected": corrected,
                "total_estimate_ppm": float(result.estimated_sfo * 1e6),
                "local_estimates_ppm": local_sfo_estimates_ppm(result),
                "residual_total_ppm": float(residual_result.estimated_sfo * 1e6),
                "net_sample_slip": int(result.output_length - result.input_length),
            }
            zero_key = {
                "file_id": int(args.file_id),
                "algorithm": algorithm,
                "initial_phase_offset_ui": phase_ui,
                "requested_frequency_difference_ppm": 0.0,
            }
            existing = pd.read_csv(RUNS_PATH) if RUNS_PATH.exists() else pd.DataFrame()
            if args.overwrite_points or existing.empty or not point_exists(existing, zero_key):
                zero_drift = {
                    "independent_residual_frequency_ppm": 0.0,
                    "independent_residual_accumulated_drift_ui": 0.0,
                    "correlation_fit_rms_samples": 0.0,
                    "correlation_minimum": 1.0,
                    "correlation_median": 1.0,
                    "correlation_delays_samples": [0.0] * 7,
                    "correlation_centres_samples": [0.0] * 7,
                    "evaluation_symbols": 0.0,
                }
                row = make_success_row(
                    file_id=int(args.file_id),
                    algorithm=algorithm,
                    stage=args.stage,
                    phase_ui=phase_ui,
                    requested_ppm=0.0,
                    injection=zero_injection,
                    baseline=baselines[algorithm],
                    corrected=corrected,
                    result=result,
                    detector_error=detector_error,
                    loop_output=loop_output,
                    residual_result=residual_result,
                    residual_detector_error=residual_error,
                    drift=zero_drift,
                    elapsed_s=0.0,
                )
                upsert_row(RUNS_PATH, row)

        for requested_ppm in requested_points:
            if abs(requested_ppm) < 1e-12:
                continue
            try:
                signal, injection = inject(
                    requested_ppm, phase_ui, int(args.injected_samples)
                )
            except Exception as exc:
                traceback.print_exc()
                for algorithm in algorithms:
                    row = make_failure_row(
                        file_id=int(args.file_id),
                        algorithm=algorithm,
                        stage=args.stage,
                        phase_ui=phase_ui,
                        requested_ppm=requested_ppm,
                        error=f"{type(exc).__name__}: {exc}",
                        elapsed_s=0.0,
                    )
                    upsert_row(RUNS_PATH, row)
                continue
            for algorithm in algorithms:
                key = {
                    "file_id": int(args.file_id),
                    "algorithm": algorithm,
                    "initial_phase_offset_ui": phase_ui,
                    "requested_frequency_difference_ppm": requested_ppm,
                }
                existing = pd.read_csv(RUNS_PATH) if RUNS_PATH.exists() else pd.DataFrame()
                if (
                    not args.overwrite_points
                    and not existing.empty
                    and point_exists(existing, key)
                ):
                    print(
                        f"skip {algorithm} phase={phase_ui:+.3f} UI freq={requested_ppm:+.3f} ppm",
                        flush=True,
                    )
                    continue
                print(
                    f"run  {algorithm} phase={phase_ui:+.3f} UI freq={requested_ppm:+.3f} ppm",
                    flush=True,
                )
                started = time.perf_counter()
                try:
                    corrected, result, detector_error, loop_output = retime(
                        signal, algorithm
                    )
                    _, residual_result, residual_error, _ = retime(
                        corrected, algorithm
                    )
                    drift = estimate_relative_drift(
                        baselines[algorithm]["corrected"],
                        corrected,
                        requested_ppm,
                    )
                    row = make_success_row(
                        file_id=int(args.file_id),
                        algorithm=algorithm,
                        stage=args.stage,
                        phase_ui=phase_ui,
                        requested_ppm=requested_ppm,
                        injection=injection,
                        baseline=baselines[algorithm],
                        corrected=corrected,
                        result=result,
                        detector_error=detector_error,
                        loop_output=loop_output,
                        residual_result=residual_result,
                        residual_detector_error=residual_error,
                        drift=drift,
                        elapsed_s=time.perf_counter() - started,
                    )
                except Exception as exc:
                    traceback.print_exc()
                    row = make_failure_row(
                        file_id=int(args.file_id),
                        algorithm=algorithm,
                        stage=args.stage,
                        phase_ui=phase_ui,
                        requested_ppm=requested_ppm,
                        error=f"{type(exc).__name__}: {exc}",
                        elapsed_s=time.perf_counter() - started,
                    )
                upsert_row(RUNS_PATH, row)

    runs = recompute_derived_pass_columns(pd.read_csv(RUNS_PATH))
    runs.to_csv(RUNS_PATH, index=False)
    write_summaries(runs)
    make_plots(runs)
    write_metadata(args, runs)
    print(pd.read_csv(SUMMARY_PATH).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
