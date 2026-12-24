"""0914 ENU/SENU, held-rate calibration and common dual-polarization evaluation."""
from __future__ import annotations

import hashlib
import random
import numpy as np

import link
import recovery as rec
from link import BLOCK, DATA, GROUPS, TRAIN, NUI, SPS, PAD_SAMPLES, NOISE_SAMPLES

PHOTONS = 2.
FIRST, STOP = GROUPS//2, GROUPS-4
# A common calibration length, including 4000 leading symbols skipped by DefaultEstimator.
CAL_UI = (NOISE_SAMPLES//rec.RX_HOP-2)*link.HALF
SKIP = 4000


def noise_records(platform, seed):
    """Independent calibration captures on both ports, paired across layouts and methods."""
    par = link.private_file(platform / "definePara.py")
    opt = link.private_file(platform / "optical.py")
    size = NOISE_SAMPLES + 2*PAD_SAMPLES
    out = {}
    for mode, salt in (("ENU", 0x18274), ("SENU", 0x2b135)):
        np.random.seed(seed ^ salt)
        random.seed(seed ^ salt)
        sps, ch, setting = par.Sps(), par.Ch_setting(), par.SysMod_setting()
        setting.runMode = mode
        rx = opt.RxDevice(sps, ch, setting)
        adc = opt.ADCarray(ch, sps, clkPpm=0, nBits=12, fracBits=5, ENOB=10, ch_mode=None)
        buf = np.empty((2, size))
        for i in range(0, size, 250000):
            n = min(250000, size-i)
            # Discard a settling interval longer than the platform's 300-tap FIR.
            dark = np.zeros((2, n+1024), complex)
            with np.errstate(divide="ignore", invalid="ignore"):
                z = rx.run(dark, mode=mode)
            buf[:, i:i+n] = z[[0, 2], 1024:]
        if not np.isfinite(buf).all() or np.any(buf.std(axis=1) <= 0):
            raise RuntimeError(f"Invalid {mode} record")
        buf.flags.writeable = False
        out[mode] = (buf, adc, seed ^ salt ^ 0x713453)
    return out


def calibration(records, ppm, phase):
    """Only the simulated ADC sees the injected errors. No clock loop runs on noise."""
    ports, fingerprints = {}, {}
    for name, (analog, adc, key) in records.items():
        raw = link.sample_adc(analog, adc, key, ppm, phase)
        if raw.shape != (2, NOISE_SAMPLES):
            raise RuntimeError("Incomplete ADC calibration")
        fingerprints[name + "_sha256"] = hashlib.sha256(raw).hexdigest()
        ports[name] = tuple(rec.Input(rec.select_data_band(x)) for x in raw)
    return ports, fingerprints


def filter_noise(grid, ports, step):
    """Apply the final signal estimate to each noise pair, as in noise_final_ppm.py."""
    stats, noise = {}, {}
    for mode in ("ENU", "SENU"):
        z, _, audit, _ = rec.process(grid, ports[mode], step)
        if audit["rx_step"] != step or z.shape[1] < CAL_UI:
            raise RuntimeError(f"Inconsistent {mode} frequency or overlap length")
        stats[mode.lower()+"_step"] = audit["rx_step"]
        noise[mode] = z[:, :CAL_UI]
    stats.update(noise_ppm=(step-1)*1e6, noise_scored_symbols=CAL_UI-SKIP)
    return noise, stats


def correct_pol(z, training):
    """Unit-modulus average of training phase errors bracketing each Gaussian group."""
    # Explicitly take one extra training word, so no window can drift with group index.
    if z.size < STOP*BLOCK + TRAIN:
        raise ValueError("Too few recovered symbols to compare the same Gaussian groups")
    rows = z[FIRST*BLOCK:STOP*BLOCK].reshape(-1, BLOCK)
    q = np.concatenate((rows[:, :TRAIN], z[None, STOP*BLOCK:STOP*BLOCK+TRAIN]))
    if q.shape != training.shape or rows.shape != (STOP-FIRST, BLOCK):
        raise RuntimeError("Misaligned received training")
    # Vectorized 0914 pilots.correct_noise_data with exact flanking QPSK boundaries.
    unit = np.exp(1j*(np.angle(training)-np.angle(q)))
    mean = unit.mean(axis=1)
    w = mean[:-1]+mean[1:]
    if np.any(abs(w) < 1e-14):
        raise RuntimeError("Degenerate QPSK reference")
    return (rows[:, TRAIN:] * (w/np.abs(w))[:, None]).ravel()


def estimate_pol(platform_estimate, alice, bob, enu, senu):
    # Match the platform's interleaved I/Q variance and its 4000-symbol warm-up.
    v_en = float(np.var(np.ascontiguousarray(enu[SKIP:]).view(np.float64)))
    v_total = float(np.var(np.ascontiguousarray(senu[SKIP:]).view(np.float64)))
    shot = v_total - v_en
    if alice.size != bob.size or alice.size != (STOP-FIRST)*DATA:
        raise ValueError("Incorrect Gaussian sample count")
    if not np.isfinite(shot) or shot <= 0:
        raise ValueError("Non-positive SNU calibration")
    snr, eta, vel, trans, xi, skr = map(float, platform_estimate(
        alice, bob, PHOTONS, enu, senu))
    if not np.isfinite([snr, eta, vel, trans, xi]).all() or not np.isclose(
            vel, v_en/shot, rtol=1e-9, atol=1e-12):
        raise ValueError("Invalid PE output or inconsistent electronic-noise calibration")
    usable = bool(0 < trans < 1 and xi > 0 and np.isfinite(skr))
    return dict(snr_db=snr, eta=eta, vel_snu=vel, transmission=trans,
                effective_transmission=eta*trans, excess_alice_snu=xi,
                excess_bob_snu=0.5*eta*trans*xi, shot_variance=shot,
                electronic_variance=v_en, total_variance=v_total,
                skr_eligible=usable, skr_bit_per_gaussian=skr if usable else None)


def evaluate(platform_estimate, symbols, shared, noise):
    """The reference Gaussian sequence is visible only here, after recovery."""
    result = dict(gaussian_symbols_per_pol=(STOP-FIRST)*DATA)
    for i, pol in enumerate(("X", "Y")):
        ref = shared[i, :NUI].reshape(GROUPS, BLOCK)
        bob = correct_pol(symbols[i], ref[FIRST:STOP+1, :TRAIN])
        alice = ref[FIRST:STOP, TRAIN:].ravel()
        metrics = estimate_pol(platform_estimate, alice, bob, noise["ENU"][i], noise["SENU"][i])
        result.update({pol+"_"+k: v for k, v in metrics.items()})
    return result
