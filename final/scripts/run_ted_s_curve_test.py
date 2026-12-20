"""Generate Gardner and Godard timing-error detector S-curves.

The two detectors use the same complex Gaussian symbols and the same sampling-
phase sweep.  Gardner is evaluated with the copied clearcode3promax fixed-point
detector.  Godard is evaluated with the copied project implementation and its
native frequency-domain sideband product.
"""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import matplotlib
import numpy as np
from numpy.fft import fft
from scipy.signal import fftconvolve

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

from gardner_clearcode3promax import (
    GardnerClearcodeOptions,
    TR_gardner_clearcode3promax,
)
from godard import TR_godard


SCRIPT_DIR = Path(__file__).resolve().parent
FINAL_DIR = SCRIPT_DIR.parent
RESULT_DIR = FINAL_DIR / "results"

SEED = 20260923
NUM_SYMBOLS = 60_000
HIGH_SPS = 40
RECEIVER_SPS = 10
GARDNER_SPS = 2
IF_CYCLES_PER_SYMBOL = 2.0
RRC_ROLL_OFF = 0.25
RRC_SPAN_SYMBOLS = 10
EDGE_GUARD_SYMBOLS = 20
GODARD_FFT_SIZE = 1280
PHASE_OFFSETS_UI = np.linspace(-0.5, 0.5, 101)


def root_raised_cosine(beta: float, span_symbols: int, sps: int) -> np.ndarray:
    """Return a unit-energy root-raised-cosine impulse response."""
    time = np.arange(
        -span_symbols * sps // 2,
        span_symbols * sps // 2 + 1,
        dtype=float,
    ) / sps
    impulse = np.empty_like(time)
    at_zero = np.isclose(time, 0.0)
    at_singularity = np.isclose(np.abs(time), 1.0 / (4.0 * beta))
    regular = ~(at_zero | at_singularity)

    impulse[at_zero] = 1.0 + beta * (4.0 / np.pi - 1.0)
    impulse[at_singularity] = beta / np.sqrt(2.0) * (
        (1.0 + 2.0 / np.pi) * np.sin(np.pi / (4.0 * beta))
        + (1.0 - 2.0 / np.pi) * np.cos(np.pi / (4.0 * beta))
    )
    t = time[regular]
    impulse[regular] = (
        np.sin(np.pi * t * (1.0 - beta))
        + 4.0 * beta * t * np.cos(np.pi * t * (1.0 + beta))
    ) / (np.pi * t * (1.0 - (4.0 * beta * t) ** 2))
    return impulse / np.linalg.norm(impulse)


def generate_waveform() -> tuple[np.ndarray, float]:
    """Generate an RRC-shaped Gaussian-modulated waveform at high rate."""
    rng = np.random.default_rng(SEED)
    symbols = (
        rng.standard_normal(NUM_SYMBOLS)
        + 1j * rng.standard_normal(NUM_SYMBOLS)
    ) / np.sqrt(2.0)

    upsampled = np.zeros(NUM_SYMBOLS * HIGH_SPS, dtype=np.complex128)
    upsampled[::HIGH_SPS] = symbols
    rrc = root_raised_cosine(RRC_ROLL_OFF, RRC_SPAN_SYMBOLS, HIGH_SPS)
    shaped = fftconvolve(upsampled, rrc, mode="full")
    group_delay = (len(rrc) - 1) / 2.0

    high_rate_index = np.arange(shaped.size, dtype=float)
    carrier = np.exp(
        1j
        * 2.0
        * np.pi
        * IF_CYCLES_PER_SYMBOL
        * high_rate_index
        / HIGH_SPS
    )
    waveform = shaped * carrier
    return waveform, group_delay


def interpolate_complex(signal: np.ndarray, positions: np.ndarray) -> np.ndarray:
    """Sample a complex waveform at fractional high-rate positions."""
    sample_index = np.arange(signal.size, dtype=float)
    return np.interp(positions, sample_index, signal.real) + 1j * np.interp(
        positions, sample_index, signal.imag
    )


def sample_waveform(
    waveform: np.ndarray,
    group_delay: float,
    phase_offset_ui: float,
    output_sps: int,
) -> np.ndarray:
    """Resample the common waveform at a fixed phase offset."""
    usable_symbols = NUM_SYMBOLS - 2 * EDGE_GUARD_SYMBOLS
    output_count = usable_symbols * output_sps
    step = HIGH_SPS / output_sps
    start = group_delay + EDGE_GUARD_SYMBOLS * HIGH_SPS
    positions = (
        start
        + phase_offset_ui * HIGH_SPS
        + np.arange(output_count, dtype=float) * step
    )
    return interpolate_complex(waveform, positions)


def measure_gardner(
    waveform: np.ndarray,
    group_delay: float,
) -> np.ndarray:
    """Measure the copied clearcode3promax Gardner detector output."""
    options = GardnerClearcodeOptions(normalize_output=False)
    detector = TR_gardner_clearcode3promax(
        GARDNER_SPS,
        NUM_SYMBOLS,
        0,
        options=options,
    )
    errors = np.zeros_like(PHASE_OFFSETS_UI)
    for index, offset in enumerate(PHASE_OFFSETS_UI):
        signal_2sps = sample_waveform(
            waveform,
            group_delay,
            float(offset),
            GARDNER_SPS,
        )
        errors[index] = detector.gardner_estimate(signal_2sps)
    return errors


def build_godard_spectra(signal_10sps: np.ndarray) -> np.ndarray:
    """Build the same 50%-overlapped FFT frames used by the receiver."""
    payload = GODARD_FFT_SIZE // 2
    block_count = signal_10sps.size // payload
    fft_buffer = np.zeros(GODARD_FFT_SIZE, dtype=np.complex128)
    spectra = np.zeros((block_count, GODARD_FFT_SIZE), dtype=np.complex128)
    for block in range(block_count):
        start = block * payload
        fft_buffer = np.concatenate(
            (fft_buffer[payload:], signal_10sps[start : start + payload])
        )
        spectra[block] = fft(fft_buffer) / np.sqrt(GODARD_FFT_SIZE)
    return spectra


def godard_error_for_offset(spectra: np.ndarray, phase_offset_ui: float) -> float:
    """Average the native Godard error after receiver-style phase shifting."""
    detector = TR_godard(GODARD_FFT_SIZE, RECEIVER_SPS)
    per_frame_errors: list[float] = []
    angular_frequency = 2.0 * np.pi * np.concatenate(
        (
            np.arange(GODARD_FFT_SIZE // 2),
            np.arange(-GODARD_FFT_SIZE // 2, 0),
        )
    ) / GODARD_FFT_SIZE
    phase_shift = np.exp(
        1j * angular_frequency * phase_offset_ui * RECEIVER_SPS
    )

    for block, spectrum in enumerate(spectra):
        shifted_spectrum = spectrum * phase_shift
        _, _, _, _, raw_error = detector.godard(shifted_spectrum)
        if block >= 2:
            per_frame_errors.append(float(raw_error))

    if not per_frame_errors:
        raise RuntimeError("Godard test record is too short")
    return float(np.mean(per_frame_errors))


def measure_godard(
    waveform: np.ndarray,
    group_delay: float,
) -> np.ndarray:
    """Measure the copied Godard detector output."""
    signal_10sps = sample_waveform(
        waveform,
        group_delay,
        0.0,
        RECEIVER_SPS,
    )
    spectra = build_godard_spectra(signal_10sps)
    errors = np.zeros_like(PHASE_OFFSETS_UI)
    for index, offset in enumerate(PHASE_OFFSETS_UI):
        errors[index] = godard_error_for_offset(spectra, float(offset))
    return errors


def normalize_curve(values: np.ndarray) -> np.ndarray:
    """Scale a detector characteristic by its largest absolute value."""
    scale = float(np.max(np.abs(values)))
    if not np.isfinite(scale) or scale <= np.finfo(float).tiny:
        raise RuntimeError("Timing-error characteristic has zero amplitude")
    return values / scale


def configure_academic_style() -> font_manager.FontProperties:
    """Apply a compact thesis-figure style with Chinese font fallback."""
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
            "axes.titlesize": 9.5,
            "axes.linewidth": 0.8,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "xtick.major.width": 0.8,
            "ytick.major.width": 0.8,
            "axes.unicode_minus": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )
    if chinese_path.exists():
        return font_manager.FontProperties(fname=str(chinese_path), size=9)
    return font_manager.FontProperties(family="sans-serif", size=9)


def plot_curves(gardner: np.ndarray, godard: np.ndarray) -> None:
    """Save the two normalized S-curves and an ideal linear characteristic."""
    chinese_font = configure_academic_style()
    figure, axis = plt.subplots(figsize=(5.3, 5.0), constrained_layout=True)
    ideal = 2.0 * PHASE_OFFSETS_UI

    axis.plot(
        PHASE_OFFSETS_UI,
        gardner,
        color="#2F5597",
        linewidth=2.0,
        linestyle="-",
        label="Gardner",
        zorder=3,
    )
    axis.plot(
        PHASE_OFFSETS_UI,
        godard,
        color="#C55A11",
        linewidth=1.8,
        linestyle=(0, (5, 2.5)),
        label="Godard",
        zorder=4,
    )
    axis.plot(
        PHASE_OFFSETS_UI,
        ideal,
        color="black",
        linewidth=1.4,
        linestyle="-",
        label="理想鉴相特性",
        zorder=2,
    )

    axis.set_xlim(-0.5, 0.5)
    axis.set_ylim(-1.08, 1.08)
    axis.set_xticks([-0.5, -0.25, 0.0, 0.25, 0.5])
    axis.set_yticks([-1.0, -0.5, 0.0, 0.5, 1.0])
    axis.set_box_aspect(1.0)
    axis.set_xlabel("采样相位偏移 / UI", fontproperties=chinese_font)
    axis.set_ylabel("归一化鉴相误差", fontproperties=chinese_font)
    axis.grid(True, which="major", color="#D9D9D9", linewidth=0.5)
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)
    axis.legend(
        loc="lower right",
        frameon=True,
        framealpha=1.0,
        edgecolor="#808080",
        fancybox=False,
        prop=chinese_font,
    )

    figure.savefig(
        RESULT_DIR / "gardner_godard_s_curves.png",
        dpi=600,
        bbox_inches="tight",
        facecolor="white",
    )
    figure.savefig(
        RESULT_DIR / "gardner_godard_s_curves.pdf",
        bbox_inches="tight",
        facecolor="white",
    )
    plt.close(figure)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def save_results(gardner_raw: np.ndarray, godard_raw: np.ndarray) -> None:
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    gardner_normalized = normalize_curve(gardner_raw)
    godard_normalized_native = normalize_curve(godard_raw)
    # The project Godard implementation uses Im{conj(USB) * LSB}, whose error
    # polarity is opposite to the Gardner convention used here.  Retain the
    # native value in the CSV and reverse only the plotted polarity so the two
    # S-curves share the same positive-slope timing-error convention.
    godard_normalized_common_polarity = -godard_normalized_native

    with (RESULT_DIR / "gardner_godard_s_curves.csv").open(
        "w", newline="", encoding="utf-8-sig"
    ) as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "phase_offset_ui",
                "gardner_error_raw",
                "gardner_error_normalized",
                "godard_error_raw",
                "godard_error_normalized_native",
                "godard_error_normalized_common_polarity",
                "ideal_error_normalized",
            ]
        )
        writer.writerows(
            zip(
                PHASE_OFFSETS_UI,
                gardner_raw,
                gardner_normalized,
                godard_raw,
                godard_normalized_native,
                godard_normalized_common_polarity,
                2.0 * PHASE_OFFSETS_UI,
            )
        )

    parameters = {
        "random_seed": SEED,
        "modulation": "complex Gaussian modulation",
        "symbol_count": NUM_SYMBOLS,
        "pulse_shaping": "root-raised-cosine",
        "rrc_roll_off": RRC_ROLL_OFF,
        "rrc_span_symbols": RRC_SPAN_SYMBOLS,
        "high_rate_samples_per_symbol": HIGH_SPS,
        "receiver_samples_per_symbol": RECEIVER_SPS,
        "intermediate_frequency_cycles_per_symbol": IF_CYCLES_PER_SYMBOL,
        "phase_offset_ui_start": float(PHASE_OFFSETS_UI[0]),
        "phase_offset_ui_stop": float(PHASE_OFFSETS_UI[-1]),
        "phase_offset_point_count": int(PHASE_OFFSETS_UI.size),
        "gardner_implementation": "gardner_clearcode3promax.py",
        "gardner_fixed_point_register_bits": GardnerClearcodeOptions().reg_bit,
        "godard_implementation": "godard.py",
        "godard_fft_size": GODARD_FFT_SIZE,
        "godard_plot_polarity_factor": -1.0,
        "plot_polarity_convention": "positive detector slope at zero phase offset",
        "plot_quantity": "detector error divided by its maximum absolute value",
        "ideal_characteristic": "normalized_error = 2 * phase_offset_ui",
    }
    (RESULT_DIR / "test_parameters.json").write_text(
        json.dumps(parameters, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    copied_algorithms = {
        "gardner_clearcode3promax.py": sha256(
            SCRIPT_DIR / "gardner_clearcode3promax.py"
        ),
        "godard.py": sha256(SCRIPT_DIR / "godard.py"),
    }
    (RESULT_DIR / "algorithm_copy_sha256.json").write_text(
        json.dumps(copied_algorithms, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    plot_curves(gardner_normalized, godard_normalized_common_polarity)


def main() -> None:
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    waveform, group_delay = generate_waveform()
    gardner_raw = measure_gardner(waveform, group_delay)
    godard_raw = measure_godard(waveform, group_delay)
    save_results(gardner_raw, godard_raw)
    print(f"Results written to: {RESULT_DIR}")


if __name__ == "__main__":
    main()
