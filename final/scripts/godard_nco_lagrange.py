"""Godard TED with the project's PI/NCO and four-point Lagrange retimer.

This module is confined to ``final``.  It mirrors the sample-slip and shared
interpolation structure used by ``gardner_clearcode3promax_shared_retime``;
the only algorithmic substitution is the non-data-aided Godard timing-error
detector.  Input signals are complex baseband waveforms at 2 samples/symbol.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from gardner_clearcode3promax import (
    GardnerClearcodeOptions,
    _interpolate_windows,
    _sliding_windows,
)


@dataclass
class GodardNCOLagrangeResult:
    """Diagnostics returned by :func:`godard_nco_lagrange_shared_retime`."""

    u_all: np.ndarray
    u_unwrapped: np.ndarray
    timing_error_ui: np.ndarray
    loop_error: np.ndarray
    loop_output: np.ndarray
    correlation_magnitude: np.ndarray
    slip_direction: np.ndarray
    input_length: int
    output_length: int
    estimated_sfo: float

    @property
    def timing_error_samples(self) -> np.ndarray:
        """Timing error expressed in 2-sps sample units."""

        return 2.0 * self.timing_error_ui


def godard_spectral_correlation_2sps(
    spectrum: np.ndarray,
    *,
    roll_off: float = 0.3,
    sample_parity: int = 0,
) -> complex:
    """Return the Godard upper/lower spectral-band correlation at 2 sps."""

    values = np.asarray(spectrum, dtype=np.complex128).reshape(-1)
    fft_size = int(values.size)
    if fft_size < 16 or fft_size % 4:
        raise ValueError("Godard FFT size must be a multiple of four and >= 16")
    if not 0.0 < roll_off <= 1.0:
        raise ValueError("roll_off must be in (0, 1]")

    centre = fft_size // 4
    half_width = max(1, int(round(roll_off * fft_size / 4.0)))
    offsets = np.arange(-half_width, half_width + 1, dtype=int)
    upper = (centre + offsets) % fft_size
    lower = (-centre + offsets) % fft_size
    correlation = complex(np.mean(np.conj(values[upper]) * values[lower]))

    # A one-sample slip at 2 sps changes the correlation phase by pi.  Correct
    # that branch change before time averaging consecutive correlations.
    if int(sample_parity) % 2:
        correlation = -correlation
    return correlation


def godard_timing_error_2sps(
    spectrum: np.ndarray,
    *,
    roll_off: float = 0.3,
    sample_parity: int = 0,
) -> tuple[float, float]:
    """Return the Godard timing estimate in unit intervals (UI).

    For a 2-sps complex-baseband signal, the spectral components separated by
    one symbol rate are centred at +Rs/2 and -Rs/2.  A displacement of one UI
    changes the phase of their conjugate product by 2*pi; therefore dividing
    the correlation phase by 2*pi directly gives the timing error in UI.
    """

    correlation = godard_spectral_correlation_2sps(
        spectrum,
        roll_off=roll_off,
        sample_parity=sample_parity,
    )
    magnitude = float(np.abs(correlation))
    if not np.isfinite(magnitude) or magnitude <= np.finfo(float).tiny:
        return 0.0, 0.0

    timing_error_ui = float(np.angle(correlation) / (2.0 * np.pi))
    return timing_error_ui, magnitude


def godard_nco_lagrange_shared_retime(
    detector_signal_2sps: np.ndarray,
    follower_signals_2sps: tuple[np.ndarray, ...] | list[np.ndarray] = (),
    options: GardnerClearcodeOptions | None = None,
    *,
    roll_off: float = 0.3,
    godard_fft_size: int = 256,
    godard_average_frames: int = 32,
) -> tuple[tuple[np.ndarray, ...], GodardNCOLagrangeResult]:
    """Retiming driven by a Godard TED and shared PI/NCO/Lagrange path.

    The Godard detector reports timing error directly in UI.  No detector AGC
    or empirical scale factor is applied.  Consecutive complex spectral
    correlations are averaged before their phase is taken, following the
    32-frame timing-error averaging used by the project's original Godard TED.
    Gardner and Godard otherwise share the same PI, NCO, sample-slip and
    four-point Lagrange interpolation path.
    """

    opts = options or GardnerClearcodeOptions(normalize_output=False)
    opts.validate()
    if opts.filter_type != "lag":
        raise ValueError("This test requires the four-point Lagrange interpolator")
    if godard_fft_size < opts.npar or godard_fft_size % opts.npar:
        raise ValueError("godard_fft_size must be an integer multiple of npar")
    if int(godard_average_frames) < 1:
        raise ValueError("godard_average_frames must be positive")

    detector = np.asarray(detector_signal_2sps, dtype=np.complex128).reshape(-1)
    followers = tuple(
        np.asarray(signal, dtype=np.complex128).reshape(-1)
        for signal in follower_signals_2sps
    )
    if detector.size < opts.npar + 4:
        raise ValueError("detector signal is too short")
    if any(signal.size < detector.size for signal in followers):
        raise ValueError("each follower signal must cover the detector signal")

    n_clocks = detector.size // opts.npar
    consumed = n_clocks * opts.npar
    streams = (detector[:consumed],) + tuple(
        signal[:consumed] for signal in followers
    )

    previous_streams = [
        stream[opts.npar : opts.npar + 4].copy() for stream in streams
    ]
    output_chunks: list[list[np.ndarray]] = [[] for _ in streams]
    detector_fft_buffer = np.zeros(godard_fft_size, dtype=np.complex128)
    detector_buffer_filled = 0
    correlation_history = np.zeros(int(godard_average_frames), dtype=np.complex128)
    correlation_count = 0

    u = float(opts.u_start)
    integrator = 0.0
    cumulative_slip = 0

    u_all = np.zeros(n_clocks, dtype=float)
    u_unwrapped = np.zeros(n_clocks, dtype=float)
    timing_errors = np.zeros(n_clocks, dtype=float)
    loop_errors = np.zeros(n_clocks, dtype=float)
    loop_outputs = np.zeros(n_clocks, dtype=float)
    magnitudes = np.zeros(n_clocks, dtype=float)
    slip_direction = np.zeros(n_clocks, dtype=np.int8)

    for clock in range(n_clocks):
        u -= loop_outputs[clock - 1] if clock else 0.0
        delete_first = False
        delete_last = True
        if u < 0.0:
            u += 1.0
            cumulative_slip -= 1
            slip_direction[clock] = -1
            delete_last = False
        elif u > 1.0:
            u -= 1.0
            cumulative_slip += 1
            slip_direction[clock] = 1
            delete_first = True

        start = clock * opts.npar
        stop = start + opts.npar
        interpolated_streams: list[np.ndarray] = []
        for stream_index, stream in enumerate(streams):
            current = stream[start:stop]
            register = np.concatenate((previous_streams[stream_index], current))
            previous_streams[stream_index] = current[-4:].copy()
            interpolated = _interpolate_windows(
                _sliding_windows(register), u, "lag"
            )
            interpolated_streams.append(interpolated)
            output_start = 2 - int(delete_first) - int(delete_last)
            output_chunks[stream_index].append(
                interpolated[output_start : opts.npar + 1]
            )

        # Use a fixed npar-sample detector update, matching the PI/NCO update
        # period.  The longer rolling FFT provides the spectral resolution.
        detector_chunk = interpolated_streams[0][1 : opts.npar + 1]
        detector_fft_buffer = np.concatenate(
            (detector_fft_buffer[opts.npar :], detector_chunk)
        )
        detector_buffer_filled = min(
            godard_fft_size, detector_buffer_filled + detector_chunk.size
        )
        if detector_buffer_filled == godard_fft_size:
            spectrum = np.fft.fft(detector_fft_buffer) / np.sqrt(godard_fft_size)
            correlation = godard_spectral_correlation_2sps(
                spectrum,
                roll_off=roll_off,
                sample_parity=cumulative_slip,
            )
            correlation_history[:-1] = correlation_history[1:]
            correlation_history[-1] = correlation
            correlation_count = min(correlation_count + 1, correlation_history.size)
            averaged_correlation = np.mean(correlation_history[-correlation_count:])
            magnitude = float(np.abs(averaged_correlation))
            if np.isfinite(magnitude) and magnitude > np.finfo(float).tiny:
                timing_error = float(np.angle(averaged_correlation) / (2.0 * np.pi))
            else:
                timing_error, magnitude = 0.0, 0.0
        else:
            timing_error, magnitude = 0.0, 0.0

        loop_error = timing_error
        integrator += opts.ki * loop_error
        loop_output = opts.kp * loop_error + integrator

        u_all[clock] = u
        u_unwrapped[clock] = u + cumulative_slip
        timing_errors[clock] = timing_error
        loop_errors[clock] = loop_error
        loop_outputs[clock] = loop_output
        magnitudes[clock] = magnitude

    outputs = tuple(np.concatenate(chunks) for chunks in output_chunks)
    if n_clocks >= 8:
        positions = np.arange(n_clocks, dtype=float) * opts.npar
        fit_start = min(max(4, n_clocks // 10), n_clocks - 4)
        slope = float(
            np.polyfit(positions[fit_start:], u_unwrapped[fit_start:], 1)[0]
        )
        estimated_sfo = -slope
    else:
        estimated_sfo = np.nan

    result = GodardNCOLagrangeResult(
        u_all=u_all,
        u_unwrapped=u_unwrapped,
        timing_error_ui=timing_errors,
        loop_error=loop_errors,
        loop_output=loop_outputs,
        correlation_magnitude=magnitudes,
        slip_direction=slip_direction,
        input_length=int(consumed),
        output_length=int(outputs[0].size),
        estimated_sfo=estimated_sfo,
    )
    return outputs, result


__all__ = [
    "GodardNCOLagrangeResult",
    "godard_nco_lagrange_shared_retime",
    "godard_spectral_correlation_2sps",
    "godard_timing_error_2sps",
]
