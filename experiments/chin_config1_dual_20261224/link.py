"""Paired X/Y frames, platform optical devices and clocked acquisition for the 0914 test."""
from __future__ import annotations

import importlib.util
import random
from pathlib import Path

import numpy as np
from scipy import signal
from scipy.ndimage import map_coordinates

RS, FS, SPS = 500_000_000, 5_000_000_000, 10
GROUPS, TRAIN, DATA, ROLL = 32768, 10, 100, 0.50
BLOCK = TRAIN + DATA
NUI = BLOCK * GROUPS
FFT_SYM, DESIGN_SPS = 256, 4
FFT_ADC = FFT_SYM * SPS
HALF = FFT_SYM // 2
ZC_LEN, ZC_ROOT, ZC_REPEAT, ZC_IF = 3989, 5, 50, 1_700_000_000
LEADING, GAP, TRAILING = 100000, 400000, 100000
PREFIX = LEADING + ZC_LEN * ZC_REPEAT + GAP
NOISE_SAMPLES = 5_000_000
PAD_SAMPLES = 4096
if NUI % HALF or FS != RS * SPS:
    raise ValueError("Check the 0914 frame/hop alignment")
NS = BLOCK * SPS
DATA_IF, AUX_IF, PILOT1, PILOT2 = 1_000_000_000, 1_900_000_000, 300_000_000, 1_450_000_000
CHUNK, SPAN = 256, 16   # optical chunks in FFT hops, Chin analysis RRC half-width in UI
ADC_GD = 149.5   # 300-tap linear-phase FIR in RxDevice.run
P_G = 2 * 4 / SPS  # E|a|^2 / SPS, unit-energy RRC
PILOT_POWER = 40.0  # platform sqrt(10 * 4) amplitude


def private_file(file):
    """Run a definitions-only module in a private namespace, without editing the search path."""
    spec = importlib.util.spec_from_file_location("_timing_" + file.stem, file)
    if spec is None or spec.loader is None:
        raise ImportError(str(file))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def check_spectrum():
    half = RS * (1 + ROLL) / 2
    bands = sorted([(f - half, f + half) for f in (DATA_IF, AUX_IF)]
                   + [(p, p) for p in (PILOT1, PILOT2)])
    if not (bands[0][0] > 0 and bands[-1][1] < FS / 2 and
            all(a[1] < b[0] for a, b in zip(bands, bands[1:]))):
        raise ValueError("Overlapping or aliased RF bands")
    return bands


def powers(layout, budget):
    """Same TDM training & payload on all arms. Powers in digital units before optics."""
    if layout not in ("tdm", "pilots", "chin") or budget not in ("native", "matched"):
        raise ValueError((layout, budget))
    aux = 10 ** .7 if layout == "chin" else 0.
    if layout == "tdm":
        tones = (PILOT_POWER,)
    elif budget == "native":
        tones = (PILOT_POWER, PILOT_POWER)
    else:
        # Keep pilot 1 unchanged between the dual-tone control and the Chin arm.
        # Pay for QPSK from pilot 2 on the latter arm. TDM is never attenuated.
        tones = (PILOT_POWER/2, PILOT_POWER/2 - P_G*aux)
    if min(tones) <= 0:
        raise ValueError("No pilot power left")
    tdm_avg = 100. * TRAIN / BLOCK
    ratio = (BLOCK-TRAIN) / BLOCK + tdm_avg + aux + sum(tones)/P_G
    if budget == "matched" and not np.isclose(P_G*aux + sum(tones), PILOT_POWER):
        raise ValueError("Inconsistent auxiliary power budget")
    return dict(tdm_db=20., tdm_avg_over_g=tdm_avg, fdm_avg_over_g=aux,
                pilot_powers=tones, total_over_g=ratio,
                launch_dbm=float(10 * np.log10(1.2821e-19 * RS * 2 * ratio * 1e3)))


def oscillator(freq, start, size):
    # All planned IFs are multiples of 50 MHz. Use an absolute-index, 100-sample table.
    if freq % 50_000_000:
        raise ValueError("Change the oscillator table for a non-grid IF")
    table = np.exp(2j * np.pi * freq / FS * np.arange(100))
    return np.tile(table, size // 100 + 2)[start % 100:start % 100 + size]


def rrc():
    t = np.arange(-SPAN * SPS, SPAN * SPS + 1, dtype=float) / SPS
    a = ROLL
    u = np.pi * t
    with np.errstate(invalid="ignore", divide="ignore"):
        taps = (np.sin((1-a)*u) + 4*a*t*np.cos((1+a)*u)) / (u*(1-(4*a*t)**2))
    taps[t == 0] = 1 - a + 4*a / np.pi
    taps[np.isclose(abs(4*a*t), 1)] = a / np.sqrt(2) * (
        (1 + 2/np.pi) * np.sin(np.pi/(4*a)) + (1 - 2/np.pi) * np.cos(np.pi/(4*a)))
    return taps / np.linalg.norm(taps)


PULSE = rrc()


def frame(seed):
    """Generate each common reference just once. Include the original final training word."""
    out = np.empty((2, NUI + TRAIN), complex)
    for pol in (0, 1):
        g, q = [np.random.default_rng([seed, pol, domain]) for domain in (19, 23)]
        data = 2 * g.standard_normal((GROUPS, DATA, 2)).clip(-3, 3)
        bits = 2*q.integers(0, 2, (GROUPS+1, TRAIN, 2))-1
        train = 20 * (bits[..., 0] + 1j*bits[..., 1])
        main = out[pol, :NUI].reshape(GROUPS, BLOCK)
        main[:, :TRAIN] = train[:-1]
        main[:, TRAIN:] = data[..., 0] + 1j*data[..., 1]
        out[pol, NUI:] = train[-1]
    out.flags.writeable = False
    return out


def auxiliary(seed, power):
    """A separate RNG stream never advances a payload, optical or noise stream."""
    out = np.empty((2, NUI + TRAIN), complex)
    for pol in (0, 1):
        rng = np.random.default_rng([seed, pol, 41])
        b = 2 * rng.integers(0, 2, (NUI + TRAIN, 2), dtype=np.int8) - 1
        out[pol] = 2*np.sqrt(power["fdm_avg_over_g"])*(b[:, 0] + 1j*b[:, 1])
    return out


class PulseGrid:
    """Common signed FFT bins for 0914 SRRC synthesis and analysis, retaining DC once."""

    def __init__(self, platform):
        filters = private_file(platform / "qosst_core/comm/filters_FFT.py")
        n = FFT_SYM * DESIGN_SPS
        raw = np.asarray(filters.FilterSRRC(n, DESIGN_SPS, ROLL).H)
        if n % 2 or raw.shape != (n,) or not np.isrealobj(raw) or not np.isfinite(raw).all():
            raise ValueError(f"Expected a real, finite {n}-point SRRC response, got {raw.shape}")
        # 0914 stores the negative half as H[:1:-1] (Nyquist repeated,
        # bin 1 omitted). This receiver addresses ordinary signed FFT bins.
        # Rebuild the even response from DC..Nyquist for BOTH Tx and Rx.
        pos = raw[:n//2+1]
        signed = (np.arange(n) + n//2) % n - n//2
        h = pos[np.abs(signed)]
        live = np.flatnonzero(np.abs(h) > 1e-8)
        self.offset = signed[live]
        self.h = h[live]
        self.base = self.offset % FFT_ADC
        self.fold = self.offset % FFT_SYM
        self.band = (self.offset + DATA_IF * FFT_ADC // FS) % FFT_ADC
        if DATA_IF * FFT_ADC % FS or len(np.unique(self.band)) != len(self.h):
            raise ValueError("Unexpected data IF or SRRC indexing")
        # Raised-cosine aliases of the two root filters add to one.
        gain = np.bincount(self.fold, weights=self.h**2, minlength=FFT_SYM)
        self.max_fold_error = float(np.max(np.abs(gain - 1.)))
        if not np.allclose(gain, 1., atol=1e-10, rtol=0):
            worst = int(np.argmax(np.abs(gain - 1.)))
            raise ValueError(f"Tx/Rx SRRC folded gain at bin {worst} is {gain[worst]:.14g}, "
                             f"expected 1 +/- 1e-10 (N={n}, rolloff={ROLL})")
        self.upper = self.offset >= 0
        self.lower = ~self.upper

    def transmit(self, symbols, first, count):
        # A centered, 50%-overlap implementation of the 256 -> 2560 FFT chain.
        # Zero extension is internal. The last training word is flushed explicitly.
        starts = first + np.arange(count)*HALF - HALF//2
        idx = starts[:, None] + np.arange(FFT_SYM)
        valid = (idx >= 0) & (idx < symbols.shape[1])
        x = symbols[:, np.clip(idx, 0, symbols.shape[1]-1)] * valid
        spec = np.fft.fft(x, axis=-1, norm="ortho")
        wide = np.zeros((2, count, FFT_ADC), complex)
        wide[:, :, self.base] = spec[:, :, self.fold]*self.h
        y = np.fft.ifft(wide, axis=-1, norm="ortho")
        return y[:, :, FFT_ADC//4:3*FFT_ADC//4].reshape(2, -1)

    def receive(self, spectrum):
        # Spectrum already carries the applied fractional delay. Fold both sidebands.
        q = spectrum[:, self.band]*self.h
        folded = np.zeros((len(spectrum), FFT_SYM), complex)
        for side in (self.upper, self.lower):
            folded[:, self.fold[side]] += q[:, side]
        # 1 GHz gives an integer number of cycles over each 128-UI hop.
        y = np.fft.ifft(folded, axis=1, norm="ortho")
        return y[:, FFT_SYM//4:3*FFT_SYM//4]


def tx_chunks(platform, grid, shared, seed, power):
    if shared.shape != (2, NUI + TRAIN):
        raise ValueError("Unexpected dual-polarization frame")
    zc = private_file(platform / "qosst_core/comm/zc.py")
    word = np.repeat(zc.zcsequence(ZC_ROOT, ZC_LEN), ZC_REPEAT)
    header = np.pad(word*oscillator(ZC_IF, 0, len(word)), (LEADING, GAP))
    yield np.stack((header, header))
    aux = auxiliary(seed, power) if power["fdm_avg_over_g"] else None
    for first in range(0, NUI, CHUNK * HALF):
        ui = min(CHUNK * HALF, NUI - first)
        last = first + ui == NUI
        if last:
            ui += TRAIN
        count = (ui + HALF - 1)//HALF
        n = ui*SPS
        start = first*SPS
        xy = grid.transmit(shared, first, count)[:, :n] * oscillator(DATA_IF, start, n)
        for f, p in zip((PILOT1, PILOT2), power["pilot_powers"]):
            xy += np.sqrt(p) * oscillator(f, start, n)
        if aux is not None:
            xy += grid.transmit(aux, first, count)[:, :n] * oscillator(AUX_IF, start, n)
        yield np.pad(xy, ((0, 0), (0, TRAILING))) if last else xy


def capture(platform, grid, shared, seed, layout, budget, km):
    """Use platform hardware and fiber. Keep the same two real RF ports as exampleDSP_DPIQ_0914."""
    par = private_file(platform / "definePara.py")
    opt = private_file(platform / "optical.py")
    fiber = private_file(platform / "fiber.py")
    sps, ch, mode = par.Sps(), par.Ch_setting(), par.SysMod_setting()
    if (sps.fbaud, sps.fsDigitalADC, sps.fsDigitalDAC, sps.spsRatioD2A) != (RS, FS, FS, 1):
        raise ValueError("Unexpected optical platform rates")
    if ch.D or ch.DGD or ch.PMD or ch.iSOP or ch.rSOP or ch.PDL or ch.trDeltaFreq:
        raise ValueError("Chunked timing experiment requires a memoryless fiber, fixed unmixed polarizations and no ADC servo")
    power = powers(layout, budget)
    ch.launch_pwr[:] = power["launch_dbm"]
    ch.fiberLen = km
    ch.attenuation = .2
    ch.oCD = ch.D * km
    # Only this private instance of optical.py sees the continuous four-channel FIR state.
    # The stock code processes the entire array in one call, which can exhaust RAM.
    states, calls = [None]*4, 0
    def continuous_fir(b, a, x):
        nonlocal calls
        k = calls % 4
        calls += 1
        if len(b) != 300 or not np.allclose(b, b[::-1]):
            raise RuntimeError("Recheck platform ADC delay")
        if states[k] is None:
            states[k] = np.zeros(len(b) - 1)
        y, states[k] = signal.lfilter(b, a, x, zi=states[k])
        return y
    opt.lfilter = continuous_fir
    np.random.seed(seed)
    random.seed(seed)
    tx = opt.TxDevice(sps, ch, mode)
    span = fiber.LumpLink(sps, ch, Po=3)
    rx = opt.RxDevice(sps, ch, mode)
    adc = opt.ADCarray(ch, sps, clkPpm=0, nBits=12, fracBits=5, ENOB=10, ch_mode=None)
    analog = np.empty((2, NUI*SPS + 2*PAD_SAMPLES), float)
    pos = written = 0
    for xy in tx_chunks(platform, grid, shared, seed, power):
        before = calls
        # The platform normalizes launch power separately on every TxDevice.run.
        # Scale per chunk using its actual I power, including header and tail padding.
        # This preserves the nominal signal level when the auxiliary budget changes.
        ch.launch_pwr[:] = 10*np.log10(1.2821e-19*RS*2e3*np.mean(xy.real**2, axis=1)/(4/SPS))
        y = rx.run(span.run(tx.run(xy)), mode="Signal")
        if calls != before+4 or y.shape[1] != xy.shape[1]:
            raise RuntimeError("Unexpected receiver FIR or sampling ratio")
        lo = max(pos, PREFIX - PAD_SAMPLES)
        hi = min(pos + xy.shape[1], PREFIX + NUI*SPS + PAD_SAMPLES)
        if hi > lo:
            analog[:, written:written+hi-lo] = y[[0, 2], lo-pos:hi-pos]
            written += hi-lo
        pos += xy.shape[1]
    if pos != PREFIX + (NUI+TRAIN)*SPS + TRAILING or written != analog.shape[1]:
        raise RuntimeError("Frame length mismatch")
    if not np.isfinite(analog).all() or np.any(analog.std(axis=1) <= 0):
        raise ValueError("Invalid dual-polarization optical signal")
    return analog, adc


def _adc_port(analog, adc, seed, ppm, phase):
    """Clock at Fs*(1+ppm/1e6). Positive phase means a later symbol center.
    Use physical guard samples on *both* sides. Stock process() cannot accept
    negative ppm with its fixed input/output lengths. Retain ADCarray.quanSig.
    """
    np.random.seed(seed ^ 131071)
    count = len(analog) - 2*PAD_SAMPLES
    step = 1/(1 + ppm*1e-6)
    zero = PAD_SAMPLES + ADC_GD - phase*SPS
    if zero < 64 or zero + (count-1)*step >= len(analog)-64:
        raise ValueError("Insufficient physical ADC guards")
    # 4x intermediate sampling avoids the strong high-IF droop of cubic interpolation
    # on a barely oversampled real waveform. This sampler is independent of the receiver.
    kernel = signal.firwin(257, 1/4, window=("kaiser", 9.0))
    result = np.empty(count)
    for off in range(0, count, 131072):
        stop = min(off + 131072, count)
        t = zero + step*np.arange(off, stop)
        left, right = int(t[0])-48, int(t[-1])+50
        z = signal.resample_poly(analog[left:right], 4, 1, window=kernel)
        y = map_coordinates(z, [(t-left)*4], order=3, mode="nearest")
        result[off:stop] = adc.quanSig(y) if adc is not None else y
    return result


def sample_adc(analog, adc, seed, ppm, phase):
    out = np.empty((2, analog.shape[1]-2*PAD_SAMPLES))
    for pol, salt in enumerate((0, 0x12d7301)):
        out[pol] = _adc_port(analog[pol], adc, seed ^ salt, ppm, phase)
    out.flags.writeable = False
    return out
