"""Existing 26-km receiver DSP applied to externally corrected 2-sps data."""

from __future__ import annotations

import gc
import json
from pathlib import Path
import sys
import time

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = SCRIPT_DIR.parent.parent
for folder in (SCRIPT_DIR, ROOT):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

import run_nco_lagrange_system_metrics as system
from gardner_clearcode3promax import (
    GardnerClearcodeOptions,
    fractional_delay_lagrange,
    gardner_clearcode3promax_shared_retime,
)
from godard_nco_lagrange import godard_nco_lagrange_shared_retime
from post_dsp_concat_fast import finish_receiver_after_timing_fast

CHANNELS = ("x", "y", "shot", "electronic")
DEFAULT_CACHE = ROOT / "final/cache/fiber_clock_system"


class _FrontendComplete(BaseException):
    pass


def load_frontend(cache_dir: str | Path) -> dict:
    """Load four streams with their original frame origin and TX context."""
    folder = Path(cache_dir)
    with np.load(folder / "context.npz") as stored:
        bundle = {name: stored[name].copy() for name in stored.files}
    bundle.update(
        {name: np.load(folder / f"{name}.npy", mmap_mode="r") for name in CHANNELS}
    )
    bundle["metadata"] = json.loads((folder / "metadata.json").read_text(encoding="utf-8"))
    return bundle


def prepare_frontend(file_id: int = 201, cache_dir: str | Path | None = None) -> dict:
    """Run the unchanged full front end once, stopping before its retimer.

    Unlike the short TED cache, these arrays retain Y, calibration noise and
    the exact received-frame origin. A cached invocation does no raw DSP.
    """
    folder = Path(cache_dir) if cache_dir is not None else DEFAULT_CACHE / f"sp{file_id}"
    if (folder / "metadata.json").exists():
        return load_frontend(folder)
    folder.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    shared = system.common.load_shared_data(102)
    receiver = system.load_variant("Godard")
    original = receiver.godard_nco_lagrange_shared_retime

    def capture_frontend(detector_signal, follower_signals=(), *args, **kwargs):
        streams = (detector_signal, *follower_signals)
        if len(streams) != len(CHANNELS):
            raise RuntimeError("Expected X, Y, total noise, electronic noise")
        count = min(len(values) for values in streams)
        for name, values in zip(CHANNELS, streams):
            np.save(folder / f"{name}.npy", np.asarray(values[:count]))
        np.savez(
            folder / "context.npz",
            symbols=shared["dsp_symbols"],
            training=shared["train_sequence"],
            alice_photon_number=float(shared["alice_photon_number"]),
        )
        metadata = {
            "source_file_id": int(file_id),
            "source_fiber_length_km": 26,
            "sample_rate_hz": 2.0 * system.common.SYMBOL_RATE,
            "symbol_rate_baud": system.common.SYMBOL_RATE,
            "samples_per_channel": int(count),
            "preparation_elapsed_s": time.perf_counter() - started,
            "frontend": "unchanged full receiver through pilot correction and 2-sps conversion",
            "frame_origin_preserved": True,
            "noise_calibration_id": 102,
        }
        (folder / "metadata.json").write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        raise _FrontendComplete()

    receiver.godard_nco_lagrange_shared_retime = capture_frontend
    try:
        row = system.run_one(receiver, "Godard", file_id, 0.0, 0.0, system.ITERATIONS, shared)
        raise RuntimeError(f"Receiver stopped before reaching timing input: {row}")
    except _FrontendComplete:
        pass
    finally:
        receiver.godard_nco_lagrange_shared_retime = original
        del shared, receiver
        gc.collect()
    return load_frontend(folder)


def _retime(streams: tuple[np.ndarray, ...], detector: str):
    options = GardnerClearcodeOptions(normalize_output=False)
    if detector == "Godard":
        return godard_nco_lagrange_shared_retime(
            streams[0], streams[1:], options=options, roll_off=system.common.ROLL_OFF
        )
    if detector == "Gardner":
        return gardner_clearcode3promax_shared_retime(streams[0], streams[1:], options=options)
    raise ValueError("detector must be 'Godard', 'Gardner' or None")


def estimate_fixed_phase(bundle: dict, max_samples: int = 300_000) -> dict:
    """Choose the common fractional sampling phase from the unmodified record.

    This setting is reused for every external-clock condition. It must not
    be estimated again on the distorted waveform, where tracking would hide
    an uncorrected sampling-frequency difference.
    """
    x = np.asarray(bundle["x"][:max_samples])
    _, trace = _retime((x,), "Godard")
    u = trace.u_unwrapped
    branch_reference = float(np.median(u[max(4, int(.05 * u.size)):max(5, int(.20 * u.size))]))
    branch = int(np.floor(branch_reference / 2.0))
    stable_u = float(np.median(u[int(.75 * u.size):]))
    # The existing streaming interpolator contributes one sample of delay;
    # its receiver removes two samples plus an integer-symbol branch.
    tau = stable_u - 1.0 - 2.0 * branch
    return {
        "fixed_phase_samples": tau,
        "reference_u_samples": stable_u,
        "reference_branch": branch,
        "reference_estimated_ppm": float(trace.estimated_sfo * 1e6),
        "reference_samples": int(x.size),
    }


def evaluate_2sps(
    bundle: dict,
    channels: dict[str, np.ndarray] | None = None,
    detector: str | None = "Godard",
    fixed_phase_samples: float | None = None,
) -> dict:
    """Run matching, symbol recovery and PE/SKR on four supplied 2-sps streams.

    A named detector enables existing PI/NCO timing recovery. ``detector=None``
    applies only the caller's fixed sampling phase, allowing external clock
    recovery to be assessed without a second frequency-tracking loop.
    """
    started = time.perf_counter()
    supplied = bundle if channels is None else channels
    count = min(len(supplied[name]) for name in CHANNELS)
    streams = tuple(np.asarray(supplied[name][:count], dtype=np.complex128) for name in CHANNELS)
    diagnostics = {"input_samples": count, "timing_detector": detector or "fixed phase"}
    if detector is None:
        if fixed_phase_samples is None:
            raise ValueError("External-clock evaluation requires a common fixed_phase_samples")
        corrected = tuple(fractional_delay_lagrange(stream, fixed_phase_samples) for stream in streams)
        diagnostics["fixed_phase_samples"] = float(fixed_phase_samples)
    else:
        corrected, trace = _retime(streams, detector)
        u = trace.u_unwrapped
        begin = max(4, int(.05 * u.size))
        end = max(begin + 1, int(.20 * u.size))
        # Under a frequency difference the unwrapped phase drifts across many
        # symbols. Infer its initial integer-symbol branch after removing the
        # drift estimated by this same retimer, not from the injected value.
        positions = np.arange(u.size, dtype=float) * 64.0
        initial_phase = u + float(trace.estimated_sfo) * positions
        alignment_reference = float(np.median(initial_phase[begin:end]))
        branch = int(np.floor(alignment_reference / 2.0))
        trim = 2 + 2 * branch
        if trim < 0:
            raise ValueError("Timing branch requires unavailable leading samples")
        corrected = tuple(stream[trim:] for stream in corrected)
        diagnostics.update(
            estimated_ppm=float(trace.estimated_sfo * 1e6),
            alignment_trim_samples=trim,
            drift_removed_alignment_reference_samples=alignment_reference,
        )
    # Discard incomplete FFT tails rather than invent measured tail samples.
    fftsize = 4096
    usable = min(len(stream) for stream in corrected) // fftsize * fftsize
    if usable < fftsize * 4:
        raise ValueError("Too few complete receiver FFT blocks")
    corrected = tuple(stream[:usable] for stream in corrected)
    receiver = system.load_variant("Godard")
    useful, _ = receiver.lineareq_QP_DualPol(
        1, np.vstack(corrected[:2]), fftsize, 2, 2.0 * system.common.SYMBOL_RATE,
        system.common.SYMBOL_RATE, system.common.ROLL_OFF, 0.0, 0.0,
        _freq_out=None, _tr_2nd_en=False, _fixed_tem_tao=0.0,
    )
    noise = [receiver.lineareq(
        0, stream, fftsize, 2, 2.0 * system.common.SYMBOL_RATE,
        system.common.SYMBOL_RATE, system.common.ROLL_OFF, 0.0,
    ) for stream in corrected[2:]]
    np.random.seed(20261119)
    post_diagnostics = {}
    output = finish_receiver_after_timing_fast(
        useful, noise[1], noise[0], bundle["symbols"], bundle["training"].copy(),
        system.common.DATA_NUM_SYMBOLS, system.common.TRAIN_NUM_SYMBOLS,
        {"delta_f": 0.0}, _stream_out=post_diagnostics,
    )
    photons = float(bundle["alice_photon_number"])
    snr, eta, vel, transmittance, xi = system.estimate_noshot_without_internal_skr(
        output[1][0], output[0][0], photons, output[2][0]
    )
    # Keep the raw excess-noise estimate. A negative point estimate is not
    # converted into a positive secret-key result by clipping it to zero.
    skr = np.nan
    skr_error = ""
    if np.isfinite(xi) and xi >= 0:
        try:
            _, skr = system.asymptotic_point_skr(
                alice_photon_number=photons, transmittance=transmittance,
                excess_noise_estimate=xi, eta=eta, vel=vel,
            )
        except (ArithmeticError, ValueError) as exc:
            skr_error = repr(exc)
    else:
        skr_error = "Negative or nonfinite excess-noise point estimate"
    return {
        **diagnostics, **post_diagnostics,
        "snr_db": float(snr), "eta": float(eta), "vel": float(vel),
        "transmittance": float(transmittance), "excess_noise_alice_snu": float(xi),
        "skr_bit_per_symbol": float(skr), "skr_error": skr_error,
        "parameter_estimate_physical": bool(
            np.isfinite(transmittance) and 0 < transmittance < 1
            and np.isfinite(xi) and xi >= 0 and np.isfinite(vel) and vel >= 0
        ),
        "skr_success": bool(np.isfinite(skr) and not skr_error),
        "valid_symbols": int(output[0].shape[1]),
        "matched_input_samples": int(usable),
        "elapsed_s": time.perf_counter() - started,
    }
