"""Python port of ``gardner_clearcode3promax.m``.

The module deliberately contains three layers:

``gardner_clearcode3promax``
    A direct, continuous 2-samples/symbol port of the MATLAB fixed-point,
    parallel-interpolator, PI/NCO and sample-slip model.

``TR_gardner_clearcode3promax``
    A project adapter with the same block-level interface used by the existing
    :mod:`qosst_bob.dsp.gardner_vfll` receiver path.  It uses the MATLAB
    fixed-point TED and PI gains, but leaves final waveform compensation to the
    receiver so that Gaussian quantum amplitudes are never normalised as QPSK.

``gardner_clearcode3promax_shared_retime``
    A dynamic waveform compensator that keeps the MATLAB PI/NCO, four-point
    interpolation and insert/delete behaviour while applying one clock path
    to every synchronous signal and calibration stream without QPSK power
    normalisation.

The original MATLAB file and the existing Gardner implementations are not
modified by this module.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from scipy.interpolate import interp1d


FilterType = Literal["lag", "pwx"]


@dataclass(frozen=True)
class GardnerClearcodeOptions:
    """Options corresponding to the MATLAB ``opt`` structure."""

    reg_bit: int = 16
    npar: int = 64
    filter_type: FilterType = "lag"
    kp: float = 5.41e-2
    ki: float = 3.82e-6
    u_start: float = 0.5
    cal_delay: int = 0
    normalize_output: bool = True

    def validate(self) -> None:
        if self.reg_bit < 4:
            raise ValueError("reg_bit must be at least 4")
        if self.npar < 4 or self.npar % 2:
            raise ValueError("npar must be an even integer >= 4")
        if self.filter_type not in ("lag", "pwx"):
            raise ValueError("filter_type must be 'lag' or 'pwx'")
        if not 0.0 <= self.u_start <= 1.0:
            raise ValueError("u_start must be in [0, 1]")
        if self.cal_delay < 0:
            raise ValueError("cal_delay must be non-negative")


@dataclass
class GardnerClearcodeResult:
    """Diagnostic outputs matching the MATLAB ``result`` structure."""

    u_all: np.ndarray
    e_i: np.ndarray
    e_q: np.ndarray
    w_i: np.ndarray
    clk_marker: np.ndarray
    output_length: int


@dataclass
class GardnerSharedRetimingResult:
    """Diagnostics for MATLAB-style shared-clock waveform retiming.

    ``slip_direction`` uses ``-1`` for one deleted output sample and ``+1``
    for one inserted output sample.  ``u_unwrapped`` combines the fractional
    NCO phase with those integer slips, so its slope exposes sampling-frequency
    drift instead of hiding it at each modulo-one wrap.
    """

    u_all: np.ndarray
    u_unwrapped: np.ndarray
    error: np.ndarray
    w_i: np.ndarray
    clk_marker: np.ndarray
    slip_direction: np.ndarray
    input_length: int
    output_length: int
    detector_rms: float
    estimated_sfo: float


def _matlab_round(values: np.ndarray | float) -> np.ndarray:
    """Match MATLAB ``round``: half values are rounded away from zero."""

    array = np.asarray(values)
    return np.copysign(np.floor(np.abs(array) + 0.5), array)


def interpolator_lagrange(samples: np.ndarray, u: float) -> np.ndarray:
    """Four-point cubic Lagrange interpolator used by the MATLAB NCO.

    ``u=0`` returns ``samples[..., 2]`` and ``u=1`` returns
    ``samples[..., 1]``.  This reversed convention is the one implied by the
    MATLAB PWX polynomial and its decrementing ``ureg`` accumulator.
    """

    values = np.asarray(samples)
    if values.shape[-1] != 4:
        raise ValueError("interpolator_lagrange requires four samples")
    t = 2.0 - float(u)
    nodes = np.arange(4, dtype=float)
    weights = np.ones(4, dtype=float)
    for index in range(4):
        for other in range(4):
            if other != index:
                weights[index] *= (t - nodes[other]) / (nodes[index] - nodes[other])
    return np.sum(values * weights, axis=-1)


def interpolator_pwx(samples: np.ndarray, u: float) -> np.ndarray:
    """Four-point piecewise-parabolic polynomial from the MATLAB comment."""

    values = np.asarray(samples)
    if values.shape[-1] != 4:
        raise ValueError("interpolator_pwx requires four samples")
    z0, z1, z2, z3 = np.moveaxis(values, -1, 0)
    mu = float(u)
    return (
        0.5 * mu**2 * (z0 - z1 - z2 + z3)
        + 0.5 * mu * (-z0 + z1 - z2 - z3)
        + mu * z1
        + z2
    )


def _interpolate_windows(
    windows: np.ndarray,
    u: float,
    filter_type: FilterType,
) -> np.ndarray:
    if filter_type == "lag":
        return interpolator_lagrange(windows, u)
    return interpolator_pwx(windows, u)


def _sliding_windows(values: np.ndarray) -> np.ndarray:
    return np.lib.stride_tricks.sliding_window_view(values, 4)


def gardner_clearcode3promax(
    signal_2sps: np.ndarray,
    options: GardnerClearcodeOptions | None = None,
) -> tuple[np.ndarray, GardnerClearcodeResult]:
    """Run the direct MATLAB-style continuous 2-sps retimer.

    The input is intentionally an array rather than the MATLAB ``sig`` object.
    Only complete ``npar``-sample clock groups are processed.  Unlike MATLAB's
    preallocated output, the Python return is trimmed to the number of samples
    actually emitted after sample slips.
    """

    opts = options or GardnerClearcodeOptions()
    opts.validate()
    samples = np.asarray(signal_2sps, dtype=np.complex128).reshape(-1)
    if samples.size < opts.npar + 4:
        raise ValueError("signal is too short for npar plus the four-tap history")

    n_clocks = samples.size // opts.npar
    usable = samples[: n_clocks * opts.npar]
    reg_value = float(2 ** (opts.reg_bit - 2))
    reg_value_high = reg_value**2
    x_i = _matlab_round(reg_value * np.real(usable))
    x_q = _matlab_round(reg_value * np.imag(usable))

    u_reg = float(_matlab_round(opts.u_start * reg_value_high))
    k_i_reg = 0.0
    k_q_reg = 0.0
    flag_even_odd = True
    delayed_loop = [0.0] * (opts.cal_delay + 1)
    # Preserve the MATLAB model's first-clock register preload exactly:
    # regWithClk starts with x(1:Npar+4), then its first four entries are
    # replaced by regWithClk(Npar+1:Npar+4) before clock 1 is processed.
    previous_i = x_i[opts.npar : opts.npar + 4].copy()
    previous_q = x_q[opts.npar : opts.npar + 4].copy()

    output_i: list[np.ndarray] = []
    output_q: list[np.ndarray] = []
    e_i_log: list[np.ndarray] = []
    e_q_log: list[np.ndarray] = []
    u_all = np.zeros(n_clocks, dtype=float)
    w_all = np.zeros(n_clocks, dtype=float)
    clock_markers: list[int] = []

    for clock in range(n_clocks):
        applied_loop = delayed_loop.pop(0)
        u_reg = float(_matlab_round(u_reg - applied_loop))
        u_flag_1 = False
        u_flag_2 = True
        if u_reg < 0:
            clock_markers.append(clock + 1)
            flag_even_odd = not flag_even_odd
            u_reg += reg_value_high
            if opts.filter_type == "lag":
                u_flag_2 = False
            else:
                u_flag_1 = True
        elif u_reg > reg_value_high:
            clock_markers.append(clock + 1)
            flag_even_odd = not flag_even_odd
            u_reg -= reg_value_high
            if opts.filter_type == "lag":
                u_flag_1 = True
            else:
                u_flag_2 = False

        start = clock * opts.npar
        stop = start + opts.npar
        current_i = x_i[start:stop]
        current_q = x_q[start:stop]
        register_i = np.concatenate((previous_i, current_i))
        register_q = np.concatenate((previous_q, current_q))
        previous_i = current_i[-4:].copy()
        previous_q = current_q[-4:].copy()

        mu = u_reg / reg_value_high
        z_i = _matlab_round(
            _interpolate_windows(_sliding_windows(register_i), mu, opts.filter_type)
        )
        z_q = _matlab_round(
            _interpolate_windows(_sliding_windows(register_q), mu, opts.filter_type)
        )

        output_start = 2 - int(u_flag_1) - int(u_flag_2)
        output_i.append(z_i[output_start : opts.npar + 1])
        output_q.append(z_q[output_start : opts.npar + 1])
        u_all[clock] = mu

        e_i = (z_i[2 : opts.npar + 1] - z_i[: opts.npar - 1]) * z_i[
            1 : opts.npar
        ]
        e_q = (z_q[2 : opts.npar + 1] - z_q[: opts.npar - 1]) * z_q[
            1 : opts.npar
        ]
        selected = slice(0, None, 2) if flag_even_odd else slice(1, None, 2)
        selected_i = e_i[selected]
        selected_q = e_q[selected]
        e_i_log.append(selected_i / reg_value_high)
        e_q_log.append(selected_q / reg_value_high)
        mean_i = float(np.mean(selected_i)) if selected_i.size else 0.0
        mean_q = float(np.mean(selected_q)) if selected_q.size else 0.0

        k_i_reg += opts.ki * mean_i
        k_q_reg += opts.ki * mean_q
        w_i_reg = opts.kp * mean_i + k_i_reg
        w_q_reg = opts.kp * mean_q + k_q_reg
        loop_output = (w_i_reg + w_q_reg) / 2.0
        delayed_loop.append(loop_output)
        w_all[clock] = loop_output / reg_value_high

    out = np.concatenate(output_i) + 1j * np.concatenate(output_q)
    out = out / reg_value
    if opts.normalize_output and out.size:
        odd = out[0::2]
        even = out[1::2]
        odd_power = float(np.sqrt(np.mean(np.abs(odd) ** 2))) if odd.size else np.inf
        even_power = float(np.sqrt(np.mean(np.abs(even) ** 2))) if even.size else np.inf
        odd_metric = (
            float(np.mean(np.abs(np.abs(odd / odd_power) - 1.0)))
            if odd.size and odd_power > 0
            else np.inf
        )
        even_metric = (
            float(np.mean(np.abs(np.abs(even / even_power) - 1.0)))
            if even.size and even_power > 0
            else np.inf
        )
        chosen_power = even_power if odd_metric > even_metric else odd_power
        if np.isfinite(chosen_power) and chosen_power > 0:
            out = out / chosen_power * np.sqrt(2.0)

    result = GardnerClearcodeResult(
        u_all=u_all,
        e_i=np.concatenate(e_i_log) if e_i_log else np.empty(0),
        e_q=np.concatenate(e_q_log) if e_q_log else np.empty(0),
        w_i=w_all,
        clk_marker=np.asarray(clock_markers, dtype=int),
        output_length=int(out.size),
    )
    return out, result


def gardner_clearcode3promax_shared_retime(
    detector_signal_2sps: np.ndarray,
    follower_signals_2sps: tuple[np.ndarray, ...] | list[np.ndarray] = (),
    options: GardnerClearcodeOptions | None = None,
) -> tuple[tuple[np.ndarray, ...], GardnerSharedRetimingResult]:
    """Retiming one detector stream and synchronous follower streams.

    This is the project-safe form of the MATLAB compensation method:

    * the fixed-point Gardner TED, PI/NCO, modulo phase and insert/delete
      decisions follow ``gardner_clearcode3promax.m`` at 2 samples/symbol;
    * one detector stream produces the clock trajectory and every follower
      receives the exact same interpolation phase and sample-slip history;
    * waveform interpolation is floating point and there is no output-power
      normalisation, preserving CV-QKD amplitudes and dual-polarisation
      alignment.

    Only complete ``npar`` input groups are processed.  The returned streams
    therefore have identical lengths but may be shorter or longer than the
    consumed input because the MATLAB NCO deletes or inserts samples.
    """

    opts = options or GardnerClearcodeOptions(normalize_output=False)
    opts.validate()
    detector = np.asarray(detector_signal_2sps, dtype=np.complex128).reshape(-1)
    followers = tuple(
        np.asarray(signal, dtype=np.complex128).reshape(-1)
        for signal in follower_signals_2sps
    )
    if detector.size < opts.npar + 4:
        raise ValueError("detector signal is too short for MATLAB retiming")
    if any(signal.size < detector.size for signal in followers):
        raise ValueError("each follower signal must cover the detector signal")

    n_clocks = detector.size // opts.npar
    consumed = n_clocks * opts.npar
    streams = (detector[:consumed],) + tuple(
        signal[:consumed] for signal in followers
    )

    detector_rms = float(np.sqrt(np.mean(np.abs(streams[0]) ** 2)))
    if not np.isfinite(detector_rms) or detector_rms <= np.finfo(float).tiny:
        raise ValueError("detector signal has no finite RMS power")

    reg_value = float(2 ** (opts.reg_bit - 2))
    reg_value_high = reg_value**2
    detector_normalized = streams[0] / detector_rms
    x_i = _matlab_round(reg_value * np.real(detector_normalized))
    x_q = _matlab_round(reg_value * np.imag(detector_normalized))

    u_reg = float(_matlab_round(opts.u_start * reg_value_high))
    k_i_reg = 0.0
    k_q_reg = 0.0
    flag_even_odd = True
    delayed_loop = [0.0] * (opts.cal_delay + 1)
    previous_i = x_i[opts.npar : opts.npar + 4].copy()
    previous_q = x_q[opts.npar : opts.npar + 4].copy()
    previous_streams = [
        stream[opts.npar : opts.npar + 4].copy() for stream in streams
    ]

    output_chunks: list[list[np.ndarray]] = [[] for _ in streams]
    u_all = np.zeros(n_clocks, dtype=float)
    u_unwrapped = np.zeros(n_clocks, dtype=float)
    error_log = np.zeros(n_clocks, dtype=float)
    w_all = np.zeros(n_clocks, dtype=float)
    slip_direction = np.zeros(n_clocks, dtype=np.int8)
    clock_markers: list[int] = []
    cumulative_slip = 0

    for clock in range(n_clocks):
        applied_loop = delayed_loop.pop(0)
        u_reg = float(_matlab_round(u_reg - applied_loop))
        u_flag_1 = False
        u_flag_2 = True
        if u_reg < 0:
            clock_markers.append(clock + 1)
            flag_even_odd = not flag_even_odd
            u_reg += reg_value_high
            slip_direction[clock] = -1
            cumulative_slip -= 1
            if opts.filter_type == "lag":
                u_flag_2 = False
            else:
                u_flag_1 = True
        elif u_reg > reg_value_high:
            clock_markers.append(clock + 1)
            flag_even_odd = not flag_even_odd
            u_reg -= reg_value_high
            slip_direction[clock] = 1
            cumulative_slip += 1
            if opts.filter_type == "lag":
                u_flag_1 = True
            else:
                u_flag_2 = False

        start = clock * opts.npar
        stop = start + opts.npar
        current_i = x_i[start:stop]
        current_q = x_q[start:stop]
        register_i = np.concatenate((previous_i, current_i))
        register_q = np.concatenate((previous_q, current_q))
        previous_i = current_i[-4:].copy()
        previous_q = current_q[-4:].copy()

        mu = u_reg / reg_value_high
        z_i = _matlab_round(
            _interpolate_windows(
                _sliding_windows(register_i), mu, opts.filter_type
            )
        )
        z_q = _matlab_round(
            _interpolate_windows(
                _sliding_windows(register_q), mu, opts.filter_type
            )
        )
        output_start = 2 - int(u_flag_1) - int(u_flag_2)
        output_stop = opts.npar + 1

        for stream_index, stream in enumerate(streams):
            current = stream[start:stop]
            register = np.concatenate((previous_streams[stream_index], current))
            previous_streams[stream_index] = current[-4:].copy()
            interpolated = _interpolate_windows(
                _sliding_windows(register), mu, opts.filter_type
            )
            output_chunks[stream_index].append(
                interpolated[output_start:output_stop]
            )

        e_i = (z_i[2 : opts.npar + 1] - z_i[: opts.npar - 1]) * z_i[
            1 : opts.npar
        ]
        e_q = (z_q[2 : opts.npar + 1] - z_q[: opts.npar - 1]) * z_q[
            1 : opts.npar
        ]
        selected = slice(0, None, 2) if flag_even_odd else slice(1, None, 2)
        selected_i = e_i[selected]
        selected_q = e_q[selected]
        mean_i = float(np.mean(selected_i)) if selected_i.size else 0.0
        mean_q = float(np.mean(selected_q)) if selected_q.size else 0.0
        mean_error = (mean_i + mean_q) / (2.0 * reg_value_high)

        k_i_reg += opts.ki * mean_i
        k_q_reg += opts.ki * mean_q
        w_i_reg = opts.kp * mean_i + k_i_reg
        w_q_reg = opts.kp * mean_q + k_q_reg
        loop_output = (w_i_reg + w_q_reg) / 2.0
        delayed_loop.append(loop_output)

        u_all[clock] = mu
        u_unwrapped[clock] = mu + cumulative_slip
        error_log[clock] = mean_error
        w_all[clock] = loop_output / reg_value_high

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

    result = GardnerSharedRetimingResult(
        u_all=u_all,
        u_unwrapped=u_unwrapped,
        error=error_log,
        w_i=w_all,
        clk_marker=np.asarray(clock_markers, dtype=int),
        slip_direction=slip_direction,
        input_length=int(consumed),
        output_length=int(outputs[0].size),
        detector_rms=detector_rms,
        estimated_sfo=estimated_sfo,
    )
    return outputs, result


def fractional_delay_clearcode(
    signal: np.ndarray,
    tau: float,
    filter_type: FilterType = "lag",
) -> np.ndarray:
    """Apply the MATLAB four-point interpolator as a fractional delay.

    ``tau > 0`` delays the signal, matching ``gardner.frac_delay``.  A local
    four-sample window is selected for every output; this is not SciPy's global
    cubic spline.  Edge source positions are clipped because receiver training
    blocks are processed independently.
    """

    values = np.asarray(signal)
    if values.size < 4:
        return values.copy()
    if filter_type not in ("lag", "pwx"):
        raise ValueError("filter_type must be 'lag' or 'pwx'")
    source = np.clip(
        np.arange(values.size, dtype=float) - float(tau),
        0.0,
        float(values.size - 1),
    )
    base = np.floor(source).astype(int) - 1
    base = np.clip(base, 0, values.size - 4)
    local = source - base
    indices = base[:, None] + np.arange(4)
    windows = values[indices]
    if filter_type == "pwx":
        mu = 2.0 - local
        z0, z1, z2, z3 = np.moveaxis(windows, -1, 0)
        return (
            0.5 * mu**2 * (z0 - z1 - z2 + z3)
            + 0.5 * mu * (-z0 + z1 - z2 - z3)
            + mu * z1
            + z2
        )

    nodes = np.arange(4, dtype=float)
    weights = np.ones((values.size, 4), dtype=float)
    for index in range(4):
        for other in range(4):
            if other != index:
                weights[:, index] *= (
                    (local - nodes[other]) / (nodes[index] - nodes[other])
                )
    return np.sum(windows * weights, axis=1)


def fractional_delay_lagrange(signal: np.ndarray, tau: float) -> np.ndarray:
    return fractional_delay_clearcode(signal, tau, "lag")


def fractional_delay_pwx(signal: np.ndarray, tau: float) -> np.ndarray:
    return fractional_delay_clearcode(signal, tau, "pwx")


class TR_gardner_clearcode3promax:
    """Block adapter for the existing QPSK-training Gardner location.

    The detector is the fixed-point I/Q detector from the MATLAB code.  Its PI
    output is converted from 2-sps units back to raw ADC-sample units so the
    receiver can use the same feedback and final Farrow compensation path as
    the existing Gardner implementation.
    """

    def __init__(
        self,
        sps: int,
        train_num_symbols: int,
        data_num_symbols: int,
        *,
        options: GardnerClearcodeOptions | None = None,
    ) -> None:
        if sps < 1:
            raise ValueError("sps must be at least 1")
        self.sps = int(sps)
        self.train_num_symbols = int(train_num_symbols)
        self.data_num_symbols = int(data_num_symbols)
        self.block_symbols = self.train_num_symbols + self.data_num_symbols
        self.options = options or GardnerClearcodeOptions(normalize_output=False)
        self.options.validate()

        self.kp = float(self.options.kp)
        self.ki = float(self.options.ki)
        self.integrator = 0.0
        self.tr_phi_acc = np.zeros(1, dtype=float)
        self.tr_tao = np.zeros(1, dtype=float)
        self.ted_lck_ind = np.zeros(1, dtype=int)
        self.ted_lck_ind_latch = np.zeros(1, dtype=int)
        self.ted_guard_symbols = 2
        self.error_history: list[float] = []
        self.lock_window_blocks = 64
        self.lock_error_threshold = 0.035
        self.unlock_error_threshold = 0.12

        self.tr_2nd_en = 1
        self.freq_loop_en = 1
        self.freq_loop_acc0 = 0.0
        self.delta_freq = 0.0
        self.freq_block_stride_samples = float(self.block_symbols * self.sps)
        self.freq_update_interval = 256
        self.freq_block_positions: list[float] = []
        self.freq_phase_samples: list[float] = []
        self.freq_fit_points = 0
        self.freq_fit_rms_samples = np.nan

    def separate_train_quantum(self, data: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        block_len = self.block_symbols * self.sps
        train_len = self.train_num_symbols * self.sps
        n_blocks = len(data) // block_len
        blocks = np.asarray(data[: n_blocks * block_len]).reshape(n_blocks, block_len)
        return blocks[:, :train_len].ravel(), blocks[:, train_len:].ravel()

    def resample_to_2sps(self, signal: np.ndarray) -> np.ndarray:
        values = np.asarray(signal)
        n_symbols = len(values) // self.sps
        values = values[: n_symbols * self.sps]
        if n_symbols == 0:
            return np.empty(0, dtype=values.dtype)
        positions = np.arange(n_symbols * 2, dtype=float) * (self.sps / 2.0)
        if self.sps % 2 == 0:
            return values[positions.astype(int)]
        interpolation_kind = "cubic" if len(values) >= 4 else "linear"
        return interp1d(
            np.arange(len(values), dtype=float),
            values,
            kind=interpolation_kind,
            bounds_error=False,
            fill_value="extrapolate",
        )(positions)

    def gardner_estimate(self, signal_2sps: np.ndarray) -> float:
        values = np.asarray(signal_2sps, dtype=np.complex128)
        mid = values[1::2]
        early = values[0::2]
        late = values[2::2]
        count = min(len(mid), len(late))
        if count <= 2 * self.ted_guard_symbols:
            return 0.0
        mid = mid[:count]
        early = early[:count]
        late = late[:count]
        guard = self.ted_guard_symbols
        mid = mid[guard:-guard]
        early = early[guard:-guard]
        late = late[guard:-guard]

        rms = float(np.sqrt(np.mean(np.abs(np.concatenate((early, mid, late))) ** 2)))
        if not np.isfinite(rms) or rms <= np.finfo(float).tiny:
            return 0.0
        reg_value = float(2 ** (self.options.reg_bit - 2))
        reg_value_high = reg_value**2
        scale = reg_value / rms
        early_i = _matlab_round(np.real(early) * scale)
        early_q = _matlab_round(np.imag(early) * scale)
        mid_i = _matlab_round(np.real(mid) * scale)
        mid_q = _matlab_round(np.imag(mid) * scale)
        late_i = _matlab_round(np.real(late) * scale)
        late_q = _matlab_round(np.imag(late) * scale)
        e_i = (late_i - early_i) * mid_i
        e_q = (late_q - early_q) * mid_q
        return float((np.mean(e_i) + np.mean(e_q)) / (2.0 * reg_value_high))

    def _update_lock(self, error: float) -> None:
        self.error_history.append(abs(float(error)))
        if len(self.error_history) < self.lock_window_blocks:
            return
        window = np.asarray(self.error_history[-self.lock_window_blocks :])
        metric = float(np.sqrt(np.mean(window**2)))
        if self.ted_lck_ind_latch == 0 and metric <= self.lock_error_threshold:
            self.ted_lck_ind[...] = 1
            self.ted_lck_ind_latch[...] = 1
        elif self.ted_lck_ind_latch == 1 and metric >= self.unlock_error_threshold:
            self.ted_lck_ind[...] = 0
            self.ted_lck_ind_latch[...] = 0

    def _update_frequency_estimate(self) -> float:
        if len(self.freq_phase_samples) < 64:
            return self.freq_loop_acc0
        x = np.asarray(self.freq_block_positions, dtype=float)
        y = np.asarray(self.freq_phase_samples, dtype=float)
        discard = min(max(32, len(x) // 10), len(x) - 32)
        x = x[discard:]
        y = y[discard:]
        x_centered = x - np.mean(x)
        denominator = float(np.dot(x_centered, x_centered))
        if denominator <= np.finfo(float).tiny:
            return self.freq_loop_acc0
        slope = float(np.dot(x_centered, y - np.mean(y)) / denominator)
        for _ in range(2):
            intercept = float(np.mean(y) - slope * np.mean(x))
            residual = y - (intercept + slope * x)
            median = float(np.median(residual))
            mad = float(np.median(np.abs(residual - median)))
            if mad <= np.finfo(float).eps:
                break
            keep = np.abs(residual - median) <= 6.0 * 1.4826 * mad
            if np.count_nonzero(keep) < 32:
                break
            x = x[keep]
            y = y[keep]
            x_centered = x - np.mean(x)
            slope = float(
                np.dot(x_centered, y - np.mean(y))
                / np.dot(x_centered, x_centered)
            )
        intercept = float(np.mean(y) - slope * np.mean(x))
        residual = y - (intercept + slope * x)
        self.freq_fit_rms_samples = float(np.sqrt(np.mean(residual**2)))
        self.freq_fit_points = int(len(x))
        self.delta_freq = -slope
        self.freq_loop_acc0 = self.delta_freq
        return self.freq_loop_acc0

    def freq_loop_filter(self, tr_tao: float, block_index: int, valid: int) -> float:
        if self.tr_2nd_en != 1 or self.freq_loop_en != 1 or valid != 1:
            return self.freq_loop_acc0
        self.freq_block_positions.append(float(block_index) * self.freq_block_stride_samples)
        self.freq_phase_samples.append(float(tr_tao))
        if len(self.freq_phase_samples) % self.freq_update_interval == 0:
            self._update_frequency_estimate()
        return self.freq_loop_acc0

    def finalize_frequency_estimate(self) -> float:
        return self._update_frequency_estimate()

    def run(
        self,
        data_block: np.ndarray,
        block_index: int | None = None,
    ) -> tuple[np.ndarray, float]:
        error = self.gardner_estimate(self.resample_to_2sps(data_block))
        self.integrator += self.ki * error
        loop_output_2sps = self.kp * error + self.integrator
        loop_output_samples = loop_output_2sps * (self.sps / 2.0)
        self.tr_phi_acc += loop_output_samples
        self.tr_tao[...] = self.tr_phi_acc
        self._update_lock(error)
        if block_index is not None:
            self.freq_loop_filter(
                float(self.tr_phi_acc.item()),
                int(block_index),
                int(self.ted_lck_ind_latch.item()),
            )
        return self.tr_phi_acc.copy(), error


__all__ = [
    "GardnerClearcodeOptions",
    "GardnerClearcodeResult",
    "GardnerSharedRetimingResult",
    "TR_gardner_clearcode3promax",
    "fractional_delay_clearcode",
    "fractional_delay_lagrange",
    "fractional_delay_pwx",
    "gardner_clearcode3promax",
    "gardner_clearcode3promax_shared_retime",
    "interpolator_lagrange",
    "interpolator_pwx",
]
