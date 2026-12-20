"""Independent, 2-sps, common-clock test bench for the 26 km records."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import sys
import numpy as np
from scipy.ndimage import map_coordinates

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0] = [str(HERE.parent), str(ROOT)]
from gardner_clearcode3promax import TR_gardner_clearcode3promax, GardnerClearcodeOptions
from godard_nco_lagrange import godard_spectral_correlation_2sps

B = 256
S = 2 * B
UI_PS = 2000.
RO = .30
TAU = 2 * np.pi


def get_group(i):
    if 101 <= i <= 120:
        return "sp1_native_sfo"
    if 201 <= i <= 220:
        return "sp2_zero_sfo"
    raise ValueError(f"Unknown record sp{i}")


@dataclass(frozen=True)
class Offset:
    phase: float = 0.        # UI, at the specified anchor
    ppm: float = 0.          # positive -> samples are read later as time increases
    step: float = 0.         # first/second half = ppm -/+ step
    centered: bool = False

    def at(self, t, n_symbols):
        mid = (n_symbols - 1) / 2
        dt = t - mid
        ramp = self.ppm * (dt if self.centered else t)
        return self.phase + 1e-6 * (ramp + self.step * (np.abs(dt) - mid))

    def nonzero(self):
        return bool(self.phase or self.ppm or self.step)

    def inject(self, raw, group):
        """Invert t_rx=t+delay(t). Use independent Kaiser-sinc interpolation."""
        if not self.nonzero():
            return raw
        if group not in ("sp2_zero_sfo", "simulation"):
            raise ValueError("Artificial timing errors are forbidden for sp1")
        n = len(raw)
        mid = (n // 2 - 1) / 2
        k = 2 * (mid + self.at(mid, n // 2))
        left, right = 1 + (self.ppm - self.step)*1e-6, 1 + (self.ppm + self.step)*1e-6
        if min(left, right) <= 0:
            raise ValueError("Non-monotone clock")
        out = np.empty(n, dtype=complex)
        h = sinc_lut()
        # Assemble short sliding views. The end guard is discarded by the receiver.
        win = np.lib.stride_tricks.sliding_window_view(np.pad(raw, 16, mode='edge'), 33)
        for i in range(0, n, 32768):
            j = np.arange(i, min(i+32768, n))
            pos = (j - k) / np.where(j < k, left, right) + 2*mid
            pos = pos.clip(0, n-1)
            m = np.rint(pos).astype(int)
            f = np.rint((pos - m)*16384).astype(int) + 8192
            out[j] = np.einsum("ij,ij->i", win[m], h[f])
        return out


def sinc_lut():
    if not hasattr(sinc_lut, "table"):
        grid = np.arange(-8192, 8193)/16384
        h = np.sinc(grid[:, None] - np.arange(-16,17)) * np.kaiser(33, 9)
        sinc_lut.table = h / h.sum(axis=1, keepdims=True)
    return sinc_lut.table


def gaussian(blocks, snr_db, seed):
    """Complex Gaussian symbols, RRC at 2 sps. SNR is pre-TED sample power ratio."""
    rng = np.random.default_rng(seed)
    t = np.arange(-24, 25) / 2
    r = RO
    nz = t != 0
    h = np.empty(t.size)
    h[~nz] = 1 + r*(4/np.pi - 1)
    u = t[nz]
    h[nz] = (np.sin(np.pi*u*(1-r)) + 4*r*u*np.cos(np.pi*u*(1+r))) / (
        np.pi*u*(1-(4*r*u)**2))
    n = blocks*S
    def z(length):
        return (rng.normal(size=length)+1j*rng.normal(size=length))/np.sqrt(2)
    a = np.zeros(n+96, complex)
    a[::2] = z(len(a)//2)
    x = np.convolve(a, h / np.linalg.norm(h), "same")[48:-48]
    return x + z(n)*np.sqrt(np.mean(abs(x)**2)*10**(-snr_db/10))


def window(mode, width):
    if mode == "full":
        return 0, B
    if width % 2 or not 32 <= width <= 208:
        raise ValueError("Even window width in [32,208] required")
    if mode == "mixed":
        return 0, width
    if mode == "data":
        return (B+32-width)//2, width
    if mode == "gaussian":
        return (B-width)//2, width
    raise ValueError(mode)


def godard(z):
    return godard_spectral_correlation_2sps(np.fft.fft(z)/np.sqrt(z.size), roll_off=RO)


def phase_probe(x, groupsize=64):
    """Independent open-loop trace on the inner 128 data symbols, no feedback."""
    frames = x.reshape(-1, S)[:, 160:416]
    groupsize = min(groupsize, max(1, len(frames)//4))
    c = np.asarray([godard(f) for f in frames])
    count = len(c)//groupsize
    avg = c[:count*groupsize].reshape(count, groupsize).mean(axis=1)
    ts = (np.arange(count)*groupsize + (groupsize-1)/2)*B + 143.5
    p = np.unwrap(np.angle(avg))/TAU
    slope, intercept = np.polyfit(ts, p, 1)
    return float(np.angle(c.mean())/TAU), float(slope*1e6), float(intercept)


def lagrange(x, pos):
    """Absolute NCO read phase. The integer index handles advancing/retarding."""
    i = np.floor(pos).astype(np.int64)
    f = pos-i
    m = i.clip(1, len(x)-3)
    v = (-f*(f-1)*(f-2)*x[m-1]/6 + (f+1)*(f-1)*(f-2)*x[m]/2
         - (f+1)*f*(f-2)*x[m+1]/2 + (f+1)*f*(f-1)*x[m+2]/6)
    edge = i != m
    if np.any(edge):
        v[edge] = x[i[edge].clip(0, len(x)-1)]
    return v


def fft_read(x, start, phase, count):
    """Overlap-save fractional shift with a 128-sample two-sided guard."""
    delay = 2*phase
    origin = int(np.floor(delay))
    n = count + 256
    ix = np.arange(n) + (start + origin - 128)
    seg = x[ix.clip(0, len(x)-1)]
    y = np.fft.ifft(np.fft.fft(seg)*np.exp(1j*TAU*np.fft.fftfreq(n)*(delay-origin)))
    return y[128:128+count]


@dataclass
class Trace:
    read: np.ndarray           # absolute lag in UI at each block start
    rate: np.ndarray           # local advance (extra UI per symbol)
    ted: np.ndarray
    estimate: float            # frequency-estimator output in ppm
    scan: np.ndarray | None = None
    fft_phase: np.ndarray | None = None
    oracle: Offset | None = None


def loop(x, detector, mode, width, kp, ki, average, base=0., fft=False):
    """Feedback uses only X. The time between windows stays exactly 256 UI."""
    start, w = window(mode, width)
    blocks = len(x)//S
    if detector not in ("Gardner", "Godard"):
        raise ValueError(detector)
    gd = TR_gardner_clearcode3promax(2, w, 0, options=GardnerClearcodeOptions(normalize_output=False))
    history = np.zeros(average, complex)
    read, rate, err = np.empty((3, blocks))
    phase = vel = 0.
    offs = 2*start + np.arange(2*w)
    for k in range(blocks):
        read[k] = base*k*B + phase
        rate[k] = base + vel/B
        if fft:
            # Use the same padded block as the output path, then gate the TED.
            z = fft_read(x, k*S, phase, S)[2*start:2*(start+w)]
        else:
            z = lagrange(x, k*S + 2*read[k] + (1+rate[k])*offs)
        if detector == "Gardner":
            history[k % average] = -gd.gardner_estimate(z)
        else:
            history[k % average] = godard(z)
        avg = history.sum()/min(average, k+1)
        e = avg.real if detector == "Gardner" else np.angle(avg)/TAU
        err[k] = e
        vel += ki*e
        phase += vel + kp*e
        if not np.isfinite(phase) or abs(vel) + abs(kp*e) >= .49:
            raise ValueError("Invalid or non-monotone NCO trajectory")
    return Trace(read, rate, err, float(np.mean(rate[blocks//2:])*1e6))


def spline_rate(x, eps):
    if eps == 0:
        return x
    pos = np.arange(len(x))*(1+eps)
    return map_coordinates(np.asarray(x), pos[None, :], order=3, mode="nearest")


def slope_ppm(p):
    return float(np.polyfit(np.arange(len(p))*B, p, 1)[0]*1e6)


def recover(x, method, detector, mode, width, args):
    """No injected values, reference phase, truth labels or Alice symbols here."""
    pars = (detector, mode, width, args.kp)
    if method == "joint":
        return loop(x, *pars, args.ki, args.average)
    if method == "phase_only":
        # P-only control uses the same NCO readout and does not estimate rate.
        return loop(x, *pars, 0., args.average)
    if method not in ("staged_slope", "staged_second"):
        raise ValueError(method)
    fft = args.staged_path == "fft"
    scan = loop(x, *pars, args.ki if method == "staged_second" else 0.,
                args.average)
    eps = (scan.estimate if method == "staged_second" else
           slope_ppm(scan.read[len(scan.read)//4:])) * 1e-6
    # A completely fresh first-order phase loop is run on a second pass.
    if fft:
        tr = loop(spline_rate(x, eps), *pars, 0., args.average, fft=True)
        tr.fft_phase = tr.read.copy()
        tr.read = tr.read*(1+eps) + eps*B*np.arange(len(tr.read))
        tr.rate.fill(eps)
    else:
        # Compose constant rate + residual phase in a single interpolation.
        tr = loop(x, *pars, 0., args.average, base=eps)
    tr.estimate = float(eps*1e6)
    tr.scan = scan.read
    return tr


def baseline(method, x, fixed, offset):
    n = len(x)//S
    t = np.arange(n)*B
    if method == "fixed":
        return Trace(np.full(n, fixed), np.zeros(n), np.zeros(n), 0.)
    if method == "variance":
        # First 64 blocks only. Choose between the two available sampling phases.
        v = np.var(x[:64*S].reshape(-1, 2), axis=0)
        return Trace(np.full(n, .5*np.argmax(v)), np.zeros(n), np.zeros(n), 0.)
    if method == "known":
        return Trace(fixed + offset.at(t+fixed, n*B), np.zeros(n), np.zeros(n),
                     offset.ppm, oracle=offset)
    raise ValueError(method)


def apply_trace(x, tr):
    if tr.fft_phase is not None:
        base = spline_rate(x, tr.estimate*1e-6)
        out = np.empty(len(x), complex)
        for k, v in enumerate(tr.fft_phase):
            out[k*S:(k+1)*S] = fft_read(base, k*S, v, S)
        return out
    out = np.empty(len(x), complex)
    for a in range(0, len(x), 262144):
        j = np.arange(a, min(a+262144, len(x)))
        b = j//S
        if tr.oracle:
            offset = tr.oracle
            # Reconstruct fixed baseline from the original first sample.
            fixed = (tr.read[0] - offset.at(0., len(x)//2))/(1+(offset.ppm-offset.step)*1e-6)
            q = j/2 + fixed
            pos = 2*(q + offset.at(q, len(x)//2))
        else:
            pos = j + 2*tr.read[b] + tr.rate[b]*(j % S)
        out[j] = lagrange(x, pos)
    return out


def describe(tr, group, offset, fixed, args):
    p = tr.read
    n = len(p)
    t = np.arange(n)*B
    tail = slice(n//2, None)
    line = np.polyval(np.polyfit(t[tail], p[tail], 1), t[tail])
    jitter = float(np.std(p[tail]-line, ddof=1))
    r = dict(estimated_ppm=tr.estimate, applied_slope_ppm=slope_ppm(p[tail]),
             trajectory_jitter_ui=jitter, trajectory_jitter_ps=jitter*UI_PS,
             nco_crossings=int(np.abs(np.diff(np.floor(p*2))).sum()),
             end_read_ui=float(p[-1]), ted_tail_std=float(np.std(tr.ted[tail], ddof=1)))
    if group == "sp1_native_sfo":
        return r
    truth = fixed + offset.at(t+fixed, n*B)
    residual = truth - p
    branch = np.rint(residual).astype(int)
    good = abs(residual) <= args.tol
    runs = np.convolve(good.astype(int), np.ones(args.hold, int), 'valid')
    hits = np.flatnonzero(runs == args.hold)
    captured = bool(len(hits)) and float(np.mean(good[tail])) >= .95
    settled = float(hits[0]*B) if captured else np.nan
    r.update(reference=("synthetic" if group == "simulation" else "sp2_calibrated"),
             truth_mean_ppm=offset.ppm,
             frequency_error_ppm=(tr.estimate-offset.ppm if not offset.step else np.nan),
             residual_ppm=slope_ppm(residual[tail]),
             residual_ui_rms=float(np.sqrt(np.mean(residual[tail]**2))),
             residual_ui_mean=float(np.mean(residual[tail])),
             residual_ui_p95=float(np.percentile(abs(residual[tail]), 95)),
             capture_symbols=settled, capture_us=settled*.002,
             tail_in_band=float(np.mean(good[tail])),
             captured=int(captured),
             tail_branch=int(np.rint(np.median(residual[tail]))),
             branch_changes=int(np.sum(abs(np.diff(branch[tail])))))
    if offset.step:
        r.update(pre_step_ppm=slope_ppm(p[n//4:n//2]),
                 post_step_ppm=slope_ppm(p[3*n//4:]),
                 step_peak_error_ui=float(np.max(abs(residual[tail]))))
    return r
