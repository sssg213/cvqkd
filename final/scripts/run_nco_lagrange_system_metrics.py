"""System-level CV-QKD metrics for Gardner/Godard NCO-Lagrange recovery."""

from __future__ import annotations

import argparse
import gc
import importlib.util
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
SYSTEM_TEST_DIR = ROOT / "tr_algorithm_tests" / "system_tests"
for path in (SCRIPT_DIR, ROOT, SYSTEM_TEST_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import run_first_order_system_metrics as common
from excess_noise_policy import asymptotic_point_skr, physical_boundary_excess_noise
from qosst_bob.parameters_estimation.base import complex_to_real


RESULT_DIR = FINAL_DIR / "results" / "nco_lagrange_system_metrics"
ALGORITHMS = ("Gardner", "Godard")
CALIBRATION_ID = 102
ITERATIONS = 512 * 20


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline-file-ids", type=int, nargs="+", default=[201, 202, 203])
    parser.add_argument("--injection-file-ids", type=int, nargs="+", default=[201, 202, 203])
    parser.add_argument("--phase-offsets-ui", type=float, nargs="+", default=[0.0])
    parser.add_argument("--frequency-differences-ppm", type=float, nargs="+", default=[-5.0, 0.0, 5.0])
    parser.add_argument("--iterations", type=int, default=ITERATIONS)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--summarize-only", action="store_true")
    return parser.parse_args()


def load_variant(algorithm: str):
    stem = algorithm.lower()
    path = SCRIPT_DIR / "rxdsp_variants" / f"rxdsp_overlapFFT_{stem}_nco_lagrange_system.py"
    if not path.exists():
        raise FileNotFoundError(path)
    module_name = f"qosst_bob.dsp.final_{stem}_nco_lagrange_system"
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise ImportError(path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def scalar(value) -> float:
    array = np.asarray(value)
    if array.size != 1:
        raise ValueError(f"Expected scalar, got {array.shape}")
    return float(array.item())


def scalar_diagnostics(values: dict) -> dict:
    output = {}
    for key, value in values.items():
        array = np.asarray(value)
        if array.size == 1:
            output[key] = array.item()
    return output


def estimate_noshot_without_internal_skr(
    alice_symbols: np.ndarray,
    bob_symbols: np.ndarray,
    alice_photon_number: float,
    vel,
) -> tuple[float, float, float, float, float]:
    """Reproduce ``DefaultEstimator.estimate_noshot`` before its SKR call.

    The project estimator computes a legacy SKR before returning the channel
    estimates.  For some valid covariance estimates that legacy calculation
    raises a math-domain exception, hiding SNR, transmittance and excess
    noise.  Keeping parameter estimation separate lets the caller report the
    measured parameters and conservatively set SKR to zero when the security
    expression has no real-valued result.
    """

    alice_real = complex_to_real(np.asarray(alice_symbols))
    bob_real = complex_to_real(np.asarray(bob_symbols))
    vel_value = scalar(vel)
    conversion_factor = np.sqrt(
        float(alice_photon_number) / np.mean(np.abs(alice_real) ** 2)
    )
    factor = np.cov([alice_real, bob_real])[0][1].real / np.var(alice_real)
    transmittance_total = factor**2 / conversion_factor**2
    alice_iq = (
        np.sqrt(2.0 * float(alice_photon_number) / np.var(alice_real))
        * alice_real
    )
    covariance = np.cov(alice_iq, bob_real)[0][1]
    auto = np.cov(alice_iq, alice_iq)[0][0]
    gain = (covariance * np.conj(auto)) / (auto * np.conj(auto))
    residual = bob_real - gain * alice_iq
    snr_db = 10.0 * np.log10(
        np.var(np.sqrt(2.0) * (bob_real - residual)) / np.var(residual)
    )
    eta = 0.44
    transmittance = transmittance_total / eta
    excess_noise = (
        transmittance_total
        * 2.0
        * float(alice_photon_number)
        / (10.0 ** (snr_db / 10.0))
        - 1.0
        - vel_value
    ) / (0.5 * transmittance_total)
    return (
        float(snr_db),
        float(eta),
        float(vel_value),
        float(transmittance),
        float(excess_noise),
    )


def run_one(
    receiver,
    algorithm: str,
    file_id: int,
    phase_ui: float,
    frequency_difference_ppm: float,
    iterations: int,
    shared: dict,
) -> dict:
    data, pilot = common.load_capture(file_id)
    diagnostics: dict = {}
    started = time.perf_counter()
    base = {
        "algorithm": algorithm,
        "file_id": int(file_id),
        "capture": f"sp{file_id:03d}",
        "injected_phase_ui": float(phase_ui),
        "injected_frequency_difference_ppm": float(frequency_difference_ppm),
        "iterations": int(iterations),
        "calibration_id": int(shared["calibration_id"]),
    }
    try:
        result = receiver.dual_dsp_bob_shared_clock_unshared_lo_sig_modified(
            shared["sequence_x"],
            data,
            pilot,
            shared["train_sequence"],
            shared["dsp_symbols"],
            common.SYMBOL_RATE,
            shared["dsp_symbols"],
            common.C_SYMBOL_RATE,
            common.C_ROLL_OFF,
            common.C_FREQUENCIES,
            shared["alice_photon_number"],
            common.DAC_RATE,
            common.ADC_RATE,
            common.DATA_NUM_SYMBOLS,
            common.TRAIN_NUM_SYMBOLS,
            int(iterations),
            common.ROLL_OFF,
            frequency_shift=common.FREQUENCY_SHIFT,
            zc_length=common.ZC_LENGTH,
            zc_root=common.ZC_ROOT,
            zc_rate=common.ZC_RATE,
            Qtone_filtering_cutoff=common.QTONE_FILTERING_CUTOFF,
            Ctone_filtering_cutoff=common.CTONE_FILTERING_CUTOFF,
            Ptone_filtering_cutoff=common.PTONE_FILTERING_CUTOFF,
            process_subframes=common.PROCESS_SUBFRAMES,
            subframe_length=common.SUBFRAME_LENGTH,
            fir_size=common.FIR_SIZE,
            excl=common.EXCL,
            pilot_phase_filtering_size=common.PILOT_PHASE_FILTERING_SIZE,
            schema=common.SCHEMA,
            debug=False,
            electronic_sequence=shared["elec_raw"],
            electronic_shot_sequence=shared["shot_raw"],
            _tr_2nd_en=False,
            _freq_out=diagnostics,
            _injected_phase_ui=0.0,
            _injected_frequency_difference_ppm=float(frequency_difference_ppm),
        )
        snr, eta, vel, transmittance, excess_noise = (
            estimate_noshot_without_internal_skr(
                result[1][0, :], result[0][0, :],
                shared["alice_photon_number"], result[2][0, :]
            )
        )
        try:
            excess_noise_for_skr, skr = asymptotic_point_skr(
                alice_photon_number=shared["alice_photon_number"],
                transmittance=transmittance,
                excess_noise_estimate=excess_noise,
                eta=eta,
                vel=vel,
            )
            skr_success = True
            skr_error = ""
        except (ArithmeticError, ValueError) as exc:
            excess_noise_for_skr = physical_boundary_excess_noise(excess_noise)
            skr = 0.0
            skr_success = False
            skr_error = repr(exc)
        return {
            **base,
            "dsp_success": True,
            "error": "",
            "snr_db": scalar(snr),
            "eta": scalar(eta),
            "vel": scalar(vel),
            "transmittance": scalar(transmittance),
            "excess_noise_alice_snu": scalar(excess_noise),
            "excess_noise_for_skr_snu": scalar(excess_noise_for_skr),
            "skr_bit_per_symbol": scalar(skr),
            "skr_success": skr_success,
            "skr_error": skr_error,
            "legacy_skr_bit_per_symbol": np.nan,
            "valid_symbols": int(result[0].shape[1]),
            "snr_tr_db": scalar(result[3]),
            "elapsed_s": time.perf_counter() - started,
            **scalar_diagnostics(diagnostics),
        }
    except Exception as exc:
        return {
            **base,
            "dsp_success": False,
            "error": repr(exc),
            "elapsed_s": time.perf_counter() - started,
            **scalar_diagnostics(diagnostics),
        }
    finally:
        del data, pilot
        gc.collect()


def condition_rows(args: argparse.Namespace) -> list[tuple[int, float, float, str]]:
    rows: list[tuple[int, float, float, str]] = []
    for file_id in args.baseline_file_ids:
        rows.append((int(file_id), 0.0, 0.0, "baseline"))
    for file_id in args.injection_file_ids:
        for value in args.phase_offsets_ui:
            if abs(float(value)) > 1e-12:
                rows.append((int(file_id), float(value), 0.0, "phase"))
        for value in args.frequency_differences_ppm:
            if abs(float(value)) > 1e-12:
                rows.append((int(file_id), 0.0, float(value), "frequency"))
    return rows


def append_result(path: Path, row: dict) -> None:
    new = pd.DataFrame([row])
    if not path.exists():
        new.to_csv(path, index=False)
        return
    old = pd.read_csv(path)
    keys = [
        "algorithm",
        "file_id",
        "injected_phase_ui",
        "injected_frequency_difference_ppm",
        "iterations",
        "calibration_id",
    ]
    match = np.ones(len(old), dtype=bool)
    for key in keys:
        if isinstance(row[key], float):
            match &= np.isclose(old[key].astype(float), float(row[key]), atol=1e-12)
        else:
            match &= old[key] == row[key]
    merged = pd.concat((old.loc[~match], new), ignore_index=True, sort=False)
    merged.to_csv(path, index=False)


def summarize(runs: pd.DataFrame) -> pd.DataFrame:
    successful = runs[runs["dsp_success"].astype(bool)].copy()
    successful["test_type"] = np.where(
        np.abs(successful["injected_phase_ui"]) > 1e-12,
        "phase",
        np.where(
            np.abs(successful["injected_frequency_difference_ppm"]) > 1e-12,
            "frequency",
            "baseline",
        ),
    )
    summary = (
        successful.groupby(
            [
                "test_type",
                "algorithm",
                "injected_phase_ui",
                "injected_frequency_difference_ppm",
            ],
            as_index=False,
        )
        .agg(
            captures=("file_id", "nunique"),
            excess_noise_mean_snu=("excess_noise_alice_snu", "mean"),
            excess_noise_std_snu=("excess_noise_alice_snu", "std"),
            skr_mean_bit_per_symbol=("skr_bit_per_symbol", "mean"),
            skr_std_bit_per_symbol=("skr_bit_per_symbol", "std"),
            transmittance_mean=("transmittance", "mean"),
            snr_mean_db=("snr_db", "mean"),
        )
        .sort_values(["test_type", "algorithm", "injected_phase_ui", "injected_frequency_difference_ppm"])
    )
    return summary


def plot_system_metrics(summary: pd.DataFrame) -> None:
    colors = {"Gardner": "#2F6B9A", "Godard": "#D87532"}
    styles = {"Gardner": "-", "Godard": "--"}
    markers = {"Gardner": "o", "Godard": "s"}
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["SimSun", "Microsoft YaHei", "DejaVu Sans"],
            "axes.unicode_minus": False,
            "font.size": 10,
            "axes.linewidth": 0.9,
        }
    )

    for test_type, x_column, x_label, name in (
        ("phase", "injected_phase_ui", "注入采样相位误差 / UI", "phase_system_metrics"),
        ("frequency", "injected_frequency_difference_ppm", "注入采样时钟频差 / ppm", "frequency_system_metrics"),
    ):
        current = summary[summary["test_type"].isin(["baseline", test_type])].copy()
        if current.empty:
            continue
        fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.0))
        for algorithm in ALGORITHMS:
            group = current[current["algorithm"] == algorithm].sort_values(x_column)
            axes[0].errorbar(
                group[x_column],
                group["excess_noise_mean_snu"],
                yerr=group["excess_noise_std_snu"].fillna(0.0),
                color=colors[algorithm],
                linestyle=styles[algorithm],
                marker=markers[algorithm],
                markersize=4.5,
                linewidth=1.4,
                capsize=2.5,
                label=algorithm,
            )
            axes[1].errorbar(
                group[x_column],
                group["skr_mean_bit_per_symbol"],
                yerr=group["skr_std_bit_per_symbol"].fillna(0.0),
                color=colors[algorithm],
                linestyle=styles[algorithm],
                marker=markers[algorithm],
                markersize=4.5,
                linewidth=1.4,
                capsize=2.5,
                label=algorithm,
            )
        axes[0].set(xlabel=x_label, ylabel="过量噪声 / SNU")
        axes[1].set(xlabel=x_label, ylabel="SKR / (bit/symbol)")
        for axis in axes:
            axis.grid(True, color="#D9D9D9", linewidth=0.6)
            axis.legend(frameon=False)
        fig.tight_layout()
        fig.savefig(RESULT_DIR / f"{name}.png", dpi=300)
        fig.savefig(RESULT_DIR / f"{name}.pdf")
        plt.close(fig)


def main() -> None:
    args = parse_args()
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    runs_path = RESULT_DIR / "system_metrics_runs.csv"
    conditions = condition_rows(args)
    existing = pd.read_csv(runs_path) if runs_path.exists() and not args.overwrite else pd.DataFrame()
    completed = set()
    if not existing.empty:
        completed = {
            (
                str(row.algorithm),
                int(row.file_id),
                round(float(row.injected_phase_ui), 12),
                round(float(row.injected_frequency_difference_ppm), 12),
                int(row.iterations),
                int(row.calibration_id),
            )
            for row in existing.itertuples(index=False)
            if bool(row.dsp_success)
        }

    if not args.summarize_only:
        shared = common.load_shared_data(CALIBRATION_ID)
        for algorithm in ALGORITHMS:
            receiver = load_variant(algorithm)
            for file_id, phase_ui, frequency_ppm, test_type in conditions:
                key = (
                    algorithm,
                    file_id,
                    round(phase_ui, 12),
                    round(frequency_ppm, 12),
                    int(args.iterations),
                    CALIBRATION_ID,
                )
                if key in completed and not args.overwrite:
                    print(f"skip {algorithm} sp{file_id:03d} {test_type}", flush=True)
                    continue
                print(
                    f"run {algorithm} sp{file_id:03d}: "
                    f"phase={phase_ui:+.3f} UI, frequency={frequency_ppm:+.3f} ppm",
                    flush=True,
                )
                row = run_one(
                    receiver,
                    algorithm,
                    file_id,
                    phase_ui,
                    frequency_ppm,
                    int(args.iterations),
                    shared,
                )
                append_result(runs_path, row)
                print(
                    f"  success={row['dsp_success']} "
                    f"xi={row.get('excess_noise_alice_snu', np.nan):.6f} "
                    f"SKR={row.get('skr_bit_per_symbol', np.nan):.6f} "
                    f"elapsed={row['elapsed_s']:.1f}s",
                    flush=True,
                )

    runs = pd.read_csv(runs_path)
    selected_files = set(args.baseline_file_ids) | set(args.injection_file_ids)
    selected_conditions = {
        (int(file_id), round(float(phase_ui), 12), round(float(frequency_ppm), 12))
        for file_id, phase_ui, frequency_ppm, _ in conditions
    }
    runs = runs[
        runs["file_id"].astype(int).isin(selected_files)
        & (runs["iterations"].astype(int) == int(args.iterations))
        & (runs["calibration_id"].astype(int) == CALIBRATION_ID)
    ].copy()
    runs = runs[
        [
            (
                int(row.file_id),
                round(float(row.injected_phase_ui), 12),
                round(float(row.injected_frequency_difference_ppm), 12),
            )
            in selected_conditions
            for row in runs.itertuples(index=False)
        ]
    ].copy()
    summary = summarize(runs)
    runs.to_csv(runs_path, index=False)
    summary.to_csv(RESULT_DIR / "system_metrics_summary.csv", index=False)
    plot_system_metrics(summary)
    metadata = {
        "baseline_captures": args.baseline_file_ids,
        "injection_captures": args.injection_file_ids,
        "phase_offsets_ui": args.phase_offsets_ui,
        "frequency_differences_ppm": args.frequency_differences_ppm,
        "iterations": int(args.iterations),
        "calibration_id": CALIBRATION_ID,
        "algorithms": list(ALGORITHMS),
        "timing_error_detectors": ["Gardner clearcode3promax", "Godard"],
        "shared_compensation": "PI loop, NCO, four-point cubic Lagrange interpolation",
        "frequency_injection_location": "2-sps timing-recovery input, applied identically to signal and noise records",
        "known_symbol_values_used_by_timing_detector": False,
    }
    (RESULT_DIR / "test_metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(summary.to_string(index=False))
    print(f"Results: {RESULT_DIR}")


if __name__ == "__main__":
    main()
