"""Test TED averaging length versus input SNR for Gaussian-modulated signals.

This is an open-loop, near-lock detector test.  Gardner and Godard observe the
same RRC-shaped complex Gaussian waveform and the same number of symbols.  For
each SNR and observation length, the detector gain around the zero crossing is
estimated from phase offsets of -0.05 UI and +0.05 UI.  The detector output at
zero offset is then divided by that gain, yielding an equivalent timing-error
jitter in UI.

The test intentionally excludes the PI loop, NCO and interpolator so that only
the effect of detector averaging length is measured.  Existing project scripts
are imported but never modified.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from scipy.signal import fftconvolve

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager


SCRIPT_DIR = Path(__file__).resolve().parent
FINAL_DIR = SCRIPT_DIR.parent
RESULT_DIR = FINAL_DIR / "results" / "ted_average_length_snr"
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from gardner_clearcode3promax import (  # noqa: E402
    GardnerClearcodeOptions,
    TR_gardner_clearcode3promax,
)
from godard_nco_lagrange import godard_spectral_correlation_2sps  # noqa: E402
from run_ted_s_curve_test import (  # noqa: E402
    interpolate_complex,
    root_raised_cosine,
)


SEED = 20260926
NUM_SYMBOLS = 80_000
HIGH_SPS = 32
OUTPUT_SPS = 2
RRC_ROLL_OFF = 0.25
RRC_SPAN_SYMBOLS = 10
EDGE_GUARD_SYMBOLS = 24
PHASE_PROBES_UI = (-0.05, 0.0, 0.05)
SNR_DB_VALUES = (-12.0, -9.0, -6.0, -3.0, 0.0, 3.0, 6.0)
AVERAGE_LENGTHS_SYMBOLS = (32, 128, 512, 2048)
MONTE_CARLO_TRIALS = 200
SYMBOL_RATE_HZ = 0.5e9


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials", type=int, default=MONTE_CARLO_TRIALS)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def generate_phase_probe_waveforms() -> dict[float, np.ndarray]:
    """Generate one common Gaussian-modulated waveform at three phase probes."""

    rng = np.random.default_rng(SEED)
    symbols = (
        rng.standard_normal(NUM_SYMBOLS) + 1j * rng.standard_normal(NUM_SYMBOLS)
    ) / np.sqrt(2.0)
    upsampled = np.zeros(NUM_SYMBOLS * HIGH_SPS, dtype=np.complex128)
    upsampled[::HIGH_SPS] = symbols
    pulse = root_raised_cosine(RRC_ROLL_OFF, RRC_SPAN_SYMBOLS, HIGH_SPS)
    shaped = fftconvolve(upsampled, pulse, mode="full")
    group_delay = (pulse.size - 1) / 2.0

    usable_symbols = NUM_SYMBOLS - 2 * EDGE_GUARD_SYMBOLS
    output_count = usable_symbols * OUTPUT_SPS
    start = group_delay + EDGE_GUARD_SYMBOLS * HIGH_SPS
    step = HIGH_SPS / OUTPUT_SPS
    base_positions = start + np.arange(output_count, dtype=float) * step

    return {
        float(offset): interpolate_complex(
            shaped,
            base_positions + float(offset) * HIGH_SPS,
        )
        for offset in PHASE_PROBES_UI
    }


def add_complex_awgn(
    signal: np.ndarray,
    snr_db: float,
    unit_noise: np.ndarray,
) -> np.ndarray:
    """Add circular complex AWGN at a measured sample-power SNR.

    The same unit-noise realization is used at the three nearby phase probes
    within one trial.  This common-random-number construction removes the
    irrelevant noise difference between the probes when estimating the local
    S-curve slope; it does not reduce the noise at the zero-offset estimate.
    """

    signal_power = float(np.mean(np.abs(signal) ** 2))
    noise_power = signal_power / (10.0 ** (float(snr_db) / 10.0))
    return signal + np.sqrt(noise_power) * unit_noise


def gardner_error(signal_2sps: np.ndarray) -> float:
    """Return the copied Gardner promax detector's averaged error."""

    options = GardnerClearcodeOptions(normalize_output=False)
    detector = TR_gardner_clearcode3promax(
        OUTPUT_SPS,
        max(1, signal_2sps.size // OUTPUT_SPS),
        0,
        options=options,
    )
    return float(detector.gardner_estimate(signal_2sps))


def godard_error(signal_2sps: np.ndarray) -> float:
    """Return Godard correlation phase in UI with Gardner's polarity."""

    spectrum = np.fft.fft(signal_2sps) / np.sqrt(signal_2sps.size)
    correlation = godard_spectral_correlation_2sps(
        spectrum,
        roll_off=RRC_ROLL_OFF,
    )
    # Positive sample-phase displacement gives a negative correlation phase;
    # reverse only that sign so both TEDs use the same convention.
    return float(-np.angle(correlation) / (2.0 * np.pi))


def run_trials(trials: int) -> pd.DataFrame:
    waveforms = generate_phase_probe_waveforms()
    available_symbols = min(values.size for values in waveforms.values()) // 2
    rng = np.random.default_rng(SEED + 1)
    rows: list[dict[str, float | int | str]] = []

    for average_symbols in AVERAGE_LENGTHS_SYMBOLS:
        if average_symbols >= available_symbols:
            raise ValueError("averaging length exceeds the generated waveform")
        for snr_db in SNR_DB_VALUES:
            for trial in range(trials):
                start_symbol = int(
                    rng.integers(0, available_symbols - average_symbols)
                )
                start = 2 * start_symbol
                stop = start + 2 * average_symbols
                unit_noise = (
                    rng.standard_normal(stop - start)
                    + 1j * rng.standard_normal(stop - start)
                ) / np.sqrt(2.0)
                noisy_by_phase: dict[float, np.ndarray] = {}
                for offset, waveform in waveforms.items():
                    noisy_by_phase[offset] = add_complex_awgn(
                        waveform[start:stop],
                        snr_db,
                        unit_noise,
                    )

                for algorithm, detector in (
                    ("Gardner", gardner_error),
                    ("Godard", godard_error),
                ):
                    e_minus = detector(noisy_by_phase[-0.05])
                    e_zero = detector(noisy_by_phase[0.0])
                    e_plus = detector(noisy_by_phase[0.05])
                    rows.append(
                        {
                            "algorithm": algorithm,
                            "snr_db": float(snr_db),
                            "average_length_symbols": int(average_symbols),
                            "average_time_ns": float(
                                average_symbols / SYMBOL_RATE_HZ * 1e9
                            ),
                            "trial": int(trial + 1),
                            "start_symbol": start_symbol,
                            "error_minus_0p05": e_minus,
                            "error_zero": e_zero,
                            "error_plus_0p05": e_plus,
                        }
                    )
    return pd.DataFrame(rows)


def summarize_runs(runs: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    gain_rows: list[dict[str, float | int | str]] = []
    augmented: list[pd.DataFrame] = []
    group_columns = ["algorithm", "snr_db", "average_length_symbols"]
    for keys, group in runs.groupby(group_columns, sort=True):
        algorithm, snr_db, average_symbols = keys
        detector_gain = float(
            (group["error_plus_0p05"].mean() - group["error_minus_0p05"].mean())
            / 0.1
        )
        current = group.copy()
        if np.isfinite(detector_gain) and abs(detector_gain) > 1e-6:
            current["equivalent_timing_error_ui"] = (
                current["error_zero"] / detector_gain
            )
        else:
            current["equivalent_timing_error_ui"] = np.nan
        current["detector_gain"] = detector_gain
        augmented.append(current)

        timing_error = current["equivalent_timing_error_ui"].dropna().to_numpy()
        gain_rows.append(
            {
                "algorithm": algorithm,
                "snr_db": float(snr_db),
                "average_length_symbols": int(average_symbols),
                "average_time_ns": float(current["average_time_ns"].iloc[0]),
                "trials": int(len(current)),
                "valid_trials": int(timing_error.size),
                "detector_gain": detector_gain,
                "timing_error_bias_ui": float(np.mean(timing_error)),
                "timing_error_mae_ui": float(np.mean(np.abs(timing_error))),
                "timing_error_rmse_ui": float(
                    np.sqrt(np.mean(np.square(timing_error)))
                ),
                "timing_error_std_ui": float(np.std(timing_error, ddof=1)),
                "timing_error_p90_abs_ui": float(
                    np.quantile(np.abs(timing_error), 0.90)
                ),
            }
        )
    return pd.concat(augmented, ignore_index=True), pd.DataFrame(gain_rows)


def configure_style() -> font_manager.FontProperties:
    times_path = Path(r"C:\Windows\Fonts\times.ttf")
    chinese_path = Path(r"C:\Windows\Fonts\simsun.ttc")
    for font_path in (times_path, chinese_path):
        if font_path.exists():
            font_manager.fontManager.addfont(str(font_path))
    plt.rcParams.update(
        {
            "font.family": "Times New Roman",
            "font.size": 9,
            "axes.labelsize": 9,
            "axes.linewidth": 0.8,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "xtick.major.width": 0.8,
            "ytick.major.width": 0.8,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "axes.unicode_minus": False,
        }
    )
    if chinese_path.exists():
        return font_manager.FontProperties(fname=str(chinese_path), size=9)
    return font_manager.FontProperties(family="sans-serif", size=9)


def plot_summary(summary: pd.DataFrame) -> None:
    chinese_font = configure_style()
    colors = {
        32: "#2F5597",
        128: "#5B9BD5",
        512: "#ED7D31",
        2048: "#A5A5A5",
    }
    markers = {32: "o", 128: "s", 512: "^", 2048: "D"}
    figure, axes = plt.subplots(
        1,
        2,
        figsize=(7.2, 3.15),
        sharex=True,
        sharey=True,
        constrained_layout=True,
    )
    for axis, algorithm in zip(axes, ("Gardner", "Godard")):
        data = summary[summary["algorithm"] == algorithm]
        for average_symbols in AVERAGE_LENGTHS_SYMBOLS:
            group = data[data["average_length_symbols"] == average_symbols].sort_values(
                "snr_db"
            )
            axis.plot(
                group["snr_db"],
                group["timing_error_rmse_ui"],
                color=colors[int(average_symbols)],
                marker=markers[int(average_symbols)],
                markersize=4.0,
                linewidth=1.35,
                label=f"{average_symbols} symbols",
            )
        axis.set_title(algorithm)
        axis.set_xlabel("鉴相输入波形信噪比 / dB", fontproperties=chinese_font)
        axis.set_yscale("log")
        axis.grid(True, which="major", color="#D9D9D9", linewidth=0.5)
        axis.spines["top"].set_visible(False)
        axis.spines["right"].set_visible(False)
        axis.legend(frameon=False, fontsize=7.8, loc="upper right")
    axes[0].set_ylabel(
        "等效采样相位误差 RMSE / UI", fontproperties=chinese_font
    )
    figure.savefig(
        RESULT_DIR / "ted_average_length_snr.png",
        dpi=600,
        bbox_inches="tight",
        facecolor="white",
    )
    figure.savefig(
        RESULT_DIR / "ted_average_length_snr.pdf",
        bbox_inches="tight",
        facecolor="white",
    )
    plt.close(figure)


def main() -> None:
    args = parse_args()
    if args.trials < 10:
        raise ValueError("at least 10 Monte Carlo trials are required")
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    runs_path = RESULT_DIR / "ted_average_length_snr_runs.csv"
    if runs_path.exists() and not args.overwrite:
        raise FileExistsError(
            f"{runs_path} already exists; pass --overwrite to replace it"
        )

    raw_runs = run_trials(args.trials)
    runs, summary = summarize_runs(raw_runs)
    runs.to_csv(runs_path, index=False, encoding="utf-8-sig")
    summary.to_csv(
        RESULT_DIR / "ted_average_length_snr_summary.csv",
        index=False,
        encoding="utf-8-sig",
    )
    metadata = {
        "purpose": "effect of detector averaging length and input SNR on timing-estimation accuracy",
        "test_type": "open-loop near-lock Monte Carlo simulation",
        "modulation": "complex Gaussian modulation",
        "pulse_shaping": "root-raised-cosine",
        "rrc_roll_off": RRC_ROLL_OFF,
        "samples_per_symbol_at_detector": OUTPUT_SPS,
        "phase_probe_offsets_ui": list(PHASE_PROBES_UI),
        "snr_definition": "mean 2-sps waveform power divided by circular complex AWGN power",
        "snr_relation_to_cvqkd_system_snr": "not the SNR obtained by CV-QKD parameter estimation after the complete receiver DSP; the two values must not be directly equated",
        "snr_db_values": list(SNR_DB_VALUES),
        "average_lengths_symbols": list(AVERAGE_LENGTHS_SYMBOLS),
        "monte_carlo_trials": int(args.trials),
        "random_seed": SEED,
        "gardner_implementation": "gardner_clearcode3promax.gardner_estimate",
        "godard_implementation": "angle of mean upper/lower spectral correlation; no AGC and no empirical scale factor",
        "reported_metric": "detector output at zero phase divided by measured local S-curve slope",
        "excluded_components": ["PI loop", "NCO", "interpolator"],
        "interpretation_limit": "detector-only result; it does not directly determine closed-loop acquisition time or tracking bandwidth",
    }
    (RESULT_DIR / "test_metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    plot_summary(summary)
    print(summary.to_string(index=False))
    print(f"Results written to: {RESULT_DIR}")


if __name__ == "__main__":
    main()
