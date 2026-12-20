"""Read-only input selection and paired full-receiver measurements.

Receiver DSP follows final/scripts/fiber_clock_system_adapter.py, evaluate_2sps.
The timing stage is supplied by timing_engine. Apply the same trajectory to X,
Y, total noise and electronic noise. Keep PE and SKR failures distinguishable.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
import numpy as np
from timing_engine import B, S, ROOT, RO, gaussian, get_group


def load_record(record, blocks, use_full, snr, seed, frontend_version):
    n = S*blocks
    if record == 0:
        return {"x": gaussian(blocks, snr, seed), "source": "complex_Gaussian_RRC_AWGN"}
    get_group(record)
    cache = ROOT / "final/cache"
    short = cache / f"sp{record//100}_baseband_2sps/sp{record}_10000000_1200000.npy"
    if not use_full and n <= 1200000 and short.is_file():
        x = np.load(short, mmap_mode="r", allow_pickle=False)
        if x.ndim != 1 or len(x) < n:
            raise ValueError(f"Bad short cache {short}")
        return {"x": x[:n], "source": str(short.relative_to(ROOT))}
    import fiber_clock_system_adapter as adapter
    old = cache / f"fiber_clock_system/sp{record}"
    new = cache / "timing_1219" / f"sp{record}_10240x512_cal102_{frontend_version}"
    if (old/"metadata.json").exists():
        folder = old
        bundle = adapter.load_frontend(old)
    else:
        folder = new
        # The adapter restores the temporary receiver hook in its own finally block.
        bundle = adapter.prepare_frontend(record, cache_dir=new)
    meta = bundle["metadata"]
    if (int(meta["source_file_id"]) != record or int(meta["noise_calibration_id"]) != 102
            or not meta["frame_origin_preserved"] or int(meta["sample_rate_hz"]) != 10**9
            or int(meta["symbol_rate_baud"]) != 500000000):
        raise ValueError(f"Incompatible cache metadata in {folder}")
    if (adapter.system.common.ROLL_OFF != RO or adapter.system.common.DATA_NUM_SYMBOLS != 224
            or adapter.system.common.TRAIN_NUM_SYMBOLS != 32):
        raise ValueError("Actual receiver configuration differs from 224+32, roll-off 0.30")
    for key in adapter.CHANNELS:
        if bundle[key].ndim != 1 or len(bundle[key]) < n:
            raise ValueError(f"Requested {n} samples, got {len(bundle[key])} on {key}")
        bundle[key] = bundle[key][:n]
    bundle["source"] = str(folder.relative_to(ROOT))
    return bundle


def alignment(alice, bob):
    """Diagnostic only. No phase, delay, or branch is selected from these data."""
    a, b = alice[:250000], bob[:250000]
    vals = []
    for lag in range(-3, 4):
        start = max(0, -lag)
        end = len(a)-max(0, lag)
        u, v = a[start:end], b[start+lag:end+lag]
        vals.append(abs(np.vdot(u, v)) / max(1e-30, np.linalg.norm(u)*np.linalg.norm(v)))
    return dict(symbol_lag_peak=int(np.argmax(vals)-3), correlation_zero=float(vals[3]),
                correlation_peak=float(max(vals)))


def evaluate(bundle, corrected, row):
    import fiber_clock_system_adapter as adapter
    system = adapter.system
    row["stage"] = "receiver"
    fftsize = 4096
    if len(corrected) != 4 or any(len(x) != row["blocks"]*S for x in corrected):
        raise ValueError("Need equal-length X, Y, total and electronic noise")
    if len(corrected[0]) % fftsize:
        raise ValueError("Incomplete receiver FFT")
    receiver = system.load_variant("Godard")  # backend only, internal timing bypassed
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
    post = {}
    output = adapter.finish_receiver_after_timing_fast(
        useful, noise[1], noise[0], bundle["symbols"], bundle["training"].copy(),
        system.common.DATA_NUM_SYMBOLS, system.common.TRAIN_NUM_SYMBOLS,
        {"delta_f": 0.0}, _stream_out=post,
    )
    # Keep the original frame origin through MIMO/PSCR, then exclude the same
    # acquisition and edge intervals. The backend has already cropped each block.
    nframes = int(post["receiver_valid_frames"])-1
    bob, alice = output[0][0], output[1][0]
    if len(alice) != len(bob) or nframes <= 16 or len(alice) % nframes:
        raise ValueError(f"Unexpected PE layout: {len(alice)} symbols / {nframes} blocks")
    keep_per_block = len(alice)//nframes
    guard = 8 * keep_per_block
    alice, bob = alice[guard:-guard], bob[guard:-guard]
    if not len(alice) or not np.all(np.isfinite(bob)):
        raise ValueError("Empty or non-finite received symbols")
    row.update(dsp_success=True, valid_symbols=len(alice), receiver_frames=nframes,
               retention=len(alice)/(224*row["blocks"]),
               alice_signature=hashlib.sha256(np.ascontiguousarray(alice).tobytes()).hexdigest()[:16],
               **alignment(alice, bob))
    row["stage"] = "pe"
    photons = float(bundle["alice_photon_number"])
    snr, eta, vel, trans, xi = system.estimate_noshot_without_internal_skr(
        alice, bob, photons, output[2][0])
    if not np.isfinite([snr, eta, vel, trans, xi]).all() or vel < 0 or not 0 < trans < 1:
        raise ValueError(f"Unusable PE: SNR={snr}, T={trans}, xi={xi}, vel={vel}")
    row.update(pe_success=True, snr_db=snr, eta=eta, vel=vel,
               transmittance=trans, excess_noise_snu=xi, xi_negative=bool(xi < 0),
               xi_used_snu=max(0., xi), photons=photons, beta=.96)
    row["stage"] = "skr"
    row["skr_bit_per_symbol"] = 0.
    used, k = system.asymptotic_point_skr(
        alice_photon_number=photons, transmittance=trans,
        excess_noise_estimate=xi, eta=eta, vel=vel, beta=.96)
    if not np.isreal(k) or not np.isfinite(k):
        raise ArithmeticError("Non-real or nonfinite asymptotic SKR")
    row.update(skr_success=True, skr_bit_per_symbol=float(k), xi_used_snu=float(used))
