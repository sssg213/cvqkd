"""Time recovery only. No access to injected phase, rate or transmitted symbols."""
from __future__ import annotations

import contextlib
import importlib
import io
import os
from pathlib import Path
import sys

import numpy as np
from scipy import signal
from scipy.ndimage import map_coordinates

from link import (FFT_ADC, HALF, BLOCK, TRAIN, NS, SPS, RS, FS, DATA_IF, AUX_IF, PILOT1, PILOT2,
                  PULSE, ROLL, oscillator, private_file)

ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = ROOT / "final" / "scripts"
sys.path[:0] = [str(SCRIPTS), str(ROOT)]
os.environ["MPLBACKEND"] = "Agg"
import timing_profile as batch
from streaming_spline_resampler import StreamingSplineResampler

FFT = 1280
HOP = FFT // 2
if batch.MODE2_GAIN != 5.0 or {k:(v[0], v[2]) for k,v in batch.ALGORITHMS.items()} != {
        "gardner": ("gardner_same_loop_fft_spline", 4.5),
        "godard": ("godard_streaming_fft_spline", 1.)}:
    raise RuntimeError("The selected November 6 batch profile changed. Check the parameters.")


def profile(algorithm):
    # Private instance: never monkey-patch a class in the project's imported modules.
    name, _, gain = batch.ALGORITHMS[algorithm]
    module = private_file(SCRIPTS / (name + ".py"))
    class Scan(module.TR_godard_streaming):
        def __init__(self, fftsize, sps, tracking_update_blocks=1, mode2_gain_scale=1.):
            super().__init__(fftsize, sps, tracking_update_blocks, mode2_gain_scale)
            self.imag_kp *= gain
            self.imag_ki *= gain
            self._original_phase_kp = self.phi_kp_w, self.phi_kp_n
            if algorithm == "gardner":
                self.phi_kp_w *= 4.
                self.phi_kp_n *= 4.
    module.TR_godard_streaming = Scan
    return module


def gate(guard):
    # Aligned to the nominal symbol centers, with no timing or ppm truth.
    # Exclude the entire training slot (sample positions 0..99), plus both margins.
    ui = np.arange(NS)/SPS
    d = np.minimum(ui - TRAIN, BLOCK - ui) - guard
    w = np.sin(np.pi/2 * np.clip(d/4, 0., 1.))**2
    assert not np.any(w[:TRAIN*SPS])
    return w


def pilot_series(x, f):
    """One complex narrowband measurement per 110 UI, on the original ADC time axis."""
    n = np.arange(NS)
    w = np.hanning(NS)
    mixer = w * np.exp(-2j * np.pi * f/FS * n) * (2 / w.sum())
    groups = len(x)//NS
    out = np.empty(groups, complex)
    for i in range(0, groups, 128):
        part = x[i*NS:min(i+128, groups)*NS].reshape(-1, NS)
        out[i:i+len(part)] = part @ mixer
    return out * np.exp(-2j*np.pi*(f*NS % FS)/FS * np.arange(groups))


def filter_chunks(x, h):
    """Centered finite convolution, retaining true neighbours across all chunk edges."""
    radius = len(h)//2
    if len(h) % 2 != 1:
        raise ValueError("Use odd filters")
    out = np.empty(len(x), complex)
    for i in range(0, len(x), NS*128):
        stop = min(i + NS*128, len(x))
        lo, hi = max(0, i-radius), min(len(x), stop+radius)
        out[i:stop] = signal.oaconvolve(x[lo:hi], h, mode="same")[i-lo:stop-lo]
    return out


def select_data_band(x):
    taps = signal.firwin(501, (1+ROLL)*RS/2, fs=FS)
    h = 2*taps*oscillator(DATA_IF, -(len(taps)//2), len(taps))
    return filter_chunks(x, h)


def frontend(x, gaussian_only, guard):
    """Identical IF selection and phase reference, with the optional early QPSK exclusion."""
    if len(x) % NS:
        raise ValueError("An incomplete group cannot be demultiplexed")
    if gaussian_only:
        w = gate(guard)
        x = (x.reshape(-1, NS) * w).ravel()
    # No use of pilot separation or transmitted values in the TDM timing branch.
    p = pilot_series(x, PILOT1)
    phase = np.unwrap(np.angle(p))
    y = select_data_band(x)
    for start in range(0, len(y), NS*128):
        end = min(start + NS*128, len(y))
        t = (np.arange(start, end) - (NS-1)/2) / NS
        y[start:end] *= np.exp(-1j*np.interp(t, np.arange(len(p)), phase))
    if gaussian_only:
        y.reshape(-1, NS)[:] *= w
    if not np.isfinite(y).all() or not np.any(y):
        raise ValueError("Bad signal after subband separation")
    y.flags.writeable = False
    return y


class Input:
    """One independent IF port. The scan and the joint receiver reuse the same spline."""

    def __init__(self, x):
        self.samples = x[np.newaxis, :]
        self.spline = StreamingSplineResampler(self.samples, block_size=HOP, lookahead_blocks=2.)

    def read(self, indices):
        return self.spline.sample(indices)[0]


def estimate_frequency(port, algorithm):
    """Loop 1. Capture prefix, replay and track to the end, never limit by the Rx FFT."""
    loop = profile(algorithm)
    with contextlib.redirect_stdout(io.StringIO()):
        scratch, info = loop.retime_godard_streaming(
            port.samples, fft_size=FFT, sps=SPS, tracking_update_blocks=1,
            max_blocks=None, keep_positions=False, acquisition_replay=True,
            mode2_gain_scale=batch.MODE2_GAIN, resampler=port.spline)
        del scratch
    eps = float(info["delta_f"])
    scan, probe = info["trace"], info["acquisition_probe_trace"]
    if not np.isfinite(eps) or abs(eps) >= .01:
        raise ValueError("Invalid held frequency")
    if scan.empty or probe.empty or not bool(probe.imag_locked.iloc[-1]):
        raise RuntimeError("Incomplete mode-1 acquisition")
    mode2 = scan.frequency_mode.to_numpy() == 2
    if not mode2.any() or not np.isclose(eps*1e6, scan.estimated_frequency_ppm.iloc[-1],
                                        rtol=0, atol=1e-10):
        raise RuntimeError("Expected final frequency from mode 2")
    # Convert the loop's internal convention to the injected ADC convention.
    ppm = 1e6*np.expm1(-np.log1p(-scan.estimated_frequency_ppm.to_numpy()*1e-6))
    tail = ppm[-8000:]
    valid = mode2 & scan.frequency_update_valid.to_numpy(dtype=bool)
    result = dict(step=1/(1-eps), native_delta_ppm=eps*1e6, probe_blocks=len(probe),
                  scan_blocks=len(scan), mode2_updates=int(valid.sum()),
                  tail_blocks=len(tail), tail_updates=int(valid[-len(tail):].sum()),
                  tail_std_ppm=float(np.std(tail)), tail_drift_ppm=float(tail[-1]-tail[0]),
                  tail_span_ppm=float(np.ptp(tail)), half_frame_ppm=float(ppm[len(ppm)//2-1]),
                  three_quarter_ppm=float(ppm[3*len(ppm)//4-1]),
                  scan_locked_fraction=float(scan.phase_locked.tail(max(1,len(scan)//5)).mean()),
                  clipped_updates=int(info["frequency_clip_count"]))
    diag = dict(probe_native_ppm=probe.estimated_frequency_ppm.to_numpy(),
                scan_ppm=ppm, scan_mode=scan.frequency_mode.to_numpy(),
                scan_lock=scan.phase_locked.to_numpy(), scan_update=valid)
    return result, diag


def first_order(algorithm):
    # Construct the original unscaled class, not the private acquisition subclass.
    module = importlib.import_module(batch.ALGORITHMS[algorithm][0])
    detector = module.TR_godard_streaming(FFT_ADC, SPS)
    detector.tr_2nd_en = 0
    detector.freq_loop_en = 0
    detector.imag_2nd_lck = 1
    detector.imag_2nd_lck_latch = 1
    detector.phi_loop_en = 1
    return detector


RX_HOP = FFT_ADC//2
OUT_DELAY = HALF//2


def process(grid, ports, step, *, algorithm=None, timing=None, fixed_ui=0.):
    """Loop 2. Hold the frequency, phase-correct, SRRC-match and decimate on ONE FFT.

    ports[0:2] carry unmasked X and Y. Only the detector can see a third masked
    X input. A fixed phase selects the Chin / known-clock path. Noise uses zero
    phase and the same final rate with the same analysis filter.
    """
    if not np.isfinite(step) or abs(step-1) >= .01 or not np.isfinite(fixed_ui):
        raise ValueError("Invalid fixed clock")
    if algorithm is None and timing is not None:
        raise ValueError("Unexpected extra discriminator input")
    sources = list(ports)
    if len(sources) != 2:
        raise ValueError("Both RF ports are required")
    if timing is not None:
        sources.append(timing)
    length = min(p.samples.shape[1] for p in sources)
    # Only complete blocks. No extrapolation outside the spline and no hidden padding.
    count = min(length, int(np.floor((length-1)/step))+1)//RX_HOP
    if count < 2:
        raise ValueError("No complete receiver blocks")
    detector = first_order(algorithm) if algorithm else None
    window = np.zeros((len(sources), FFT_ADC), complex)
    omega = 2*np.pi*np.fft.fftfreq(FFT_ADC)
    phases = np.empty(count)
    outputs = np.empty((2, count*HALF), complex)
    tau = fixed_ui*SPS if detector is None else 0.
    lock = np.zeros(count, bool)
    next_tau = np.empty(count)
    offsets = np.arange(RX_HOP, dtype=float)
    with contextlib.redirect_stdout(io.StringIO()):
        for b in range(count):
            # Absolute positions deliberately restart at 0 after the scan.
            position = (b*RX_HOP + offsets)*step
            window[:, :RX_HOP] = window[:, RX_HOP:]
            for i, port in enumerate(sources):
                window[i, RX_HOP:] = port.read(position)
            spec = np.fft.fft(window, axis=1, norm="ortho")
            phases[b] = tau/SPS
            spec *= np.exp(1j*omega*tau)
            if detector is not None:
                nxt, _, _, _ = detector.run(spec[2 if timing is not None else 0], 0, 0)
                tau = float(np.asarray(nxt).item())
                lock[b] = bool(np.asarray(detector.ted_lck_ind_latch).item())
            next_tau[b] = tau
            # Reuse the compensated spectra, never reconstruct payload from the trace.
            outputs[:, b*HALF:(b+1)*HALF] = grid.receive(spec[:2])
    if not np.isfinite(outputs).all() or not np.isfinite(next_tau).all():
        raise RuntimeError("Non-finite receiver output")
    stats = dict(rx_blocks=count, rx_step=step, rx_valid_symbols=count*HALF-OUT_DELAY)
    diag = {}
    if detector is not None:
        if (detector.tr_2nd_en or detector.freq_loop_en or detector.frequency_commit_count
                or phases[0] != 0 or not np.allclose(phases[1:]*SPS, next_tau[:-1],
                                                      rtol=0, atol=1e-10)):
            raise RuntimeError("Phase-only feedback or one-block delay violated")
        stats.update(replay_locked_fraction=float(lock[-max(1,count//5):].mean()),
                     phase_loop_frequency_updates=int(detector.frequency_commit_count))
        diag.update(phase_lock=lock, next_phase_adc=next_tau)
    # First valid half comes from symbol -64..63. Keep symbol 0, discard the negative part.
    return outputs[:, OUT_DELAY:], phases, stats, diag


def pilot_ratio(x):
    a, b = pilot_series(x, PILOT1), pilot_series(x, PILOT2)
    # Differential pilot phase cancels the common laser phase. The slope refines
    # the frequency separation without rounding to the nearest short FFT bin.
    cross = b * a.conj()
    if len(cross) < 3 or np.min(np.abs(cross)) == 0:
        raise ValueError("No usable pilot pair")
    theta = np.unwrap(np.angle(cross))
    t = (np.arange(len(theta)) - (len(theta)-1)/2) * (NS/FS)
    hz = np.dot(t, theta-theta.mean()) / (2*np.pi*np.dot(t,t))
    ratio = 1 + hz/(PILOT2-PILOT1)
    residual = theta - theta.mean() - 2*np.pi*t*hz
    return ratio, float(np.std(residual)), theta


def chin(x, n_symbols=0, grid=1000):
    """Adapted Chin timing only: pilot spacing + auxiliary QPSK maximum power."""
    ratio, rms, theta = pilot_ratio(x)
    if abs(ratio-1) > .001:
        raise RuntimeError("Unreliable two-pilot estimate")
    step = 1/ratio
    usable = min(len(x)//SPS, int((len(x)-1)/step)//SPS) - 128
    count = int(n_symbols) if n_symbols else usable
    if not 0 < count <= usable:
        raise ValueError("Not enough QPSK symbols")
    # Band-select and match the parallel stream, not the Gaussian data or TDM pilot.
    # Magnitude does not require absolute carrier phase. A coarse frame origin is shared.
    h = 2*PULSE*oscillator(AUX_IF, -(len(PULSE)//2), len(PULSE))
    end = min(len(x), int((64+count)*SPS*step) + len(h))
    q = filter_chunks(x[:end], h)
    energy = np.zeros(SPS)
    for i in range(0, len(q), NS*128):
        n = min(NS*128, len(q)-i)
        q[i:i+n] *= oscillator(-AUX_IF, i, n)
    for i in range(64, 64+count, 8192):
        stop = min(i+8192, 64+count)
        idx = np.arange(i*SPS, stop*SPS)*step
        lo = max(int(idx[0])-32, 0)
        hi = min(int(idx[-1])+34, len(q))
        z = map_coordinates(q[lo:hi], [idx-lo], order=3, mode="nearest")
        energy += (np.abs(z.reshape(-1,SPS))**2).sum(axis=0)
    energy /= count
    # Report the native ADC-grid optimum too. A denser periodic interpolation of
    # the power criterion avoids imposing a 0.1 UI phase resolution on one method.
    coarse = (np.argmax(energy)/SPS + .5) % 1 - .5
    phase = (np.argmax(signal.resample(energy, grid))/grid + .5) % 1 - .5
    stats = dict(step=step, pilot_resid_rad=rms, spacing_hz=ratio*(PILOT2-PILOT1),
                 chin_power_symbols=count, chin_grid10_ui=float(coarse),
                 chin_peak_contrast=float(np.ptp(energy)/np.mean(energy)))
    return stats, float(phase), dict(pilot_phase=theta, phase_power=energy)
