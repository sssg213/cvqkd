"""sp101 only: fixed Godard timing output, two noise-processing choices.

No original source is changed. The existing streaming Godard core is used.
Save intermediate symbols so post-timing DSP can be repeated without rerunning
the frontend or clock recovery. Negative estimates are retained and labelled.
"""
from __future__ import annotations
import argparse
import contextlib
import hashlib
import json
from pathlib import Path
import sys
import time
import numpy as np
import pandas as pd
from scipy.io import loadmat, whosmat

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = SCRIPT_DIR.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(SCRIPT_DIR))
import run_godard_streaming_fft_spline_sync as cfg
from rxdsp_variants import rxdsp_overlapFFT_godard_ppm_noise_compare as rx
from qosst_bob.parameters_estimation.base import DefaultEstimator

RESULT_DIR = ROOT / "final/results/sp101_ppm_noise_comparison"
CACHE_DIR = ROOT / "final/cache/sp101_ppm_noise_comparison"


def mat_vector(name, limit):
    """Read this experiment's validated uncompressed, single-vector MAT v5."""
    path = ROOT / "26" / name
    variables = whosmat(path)
    if len(variables) != 1 or variables[0][2] != "double":
        raise ValueError(f"Unexpected MAT layout: {path}")
    _, shape, _ = variables[0]
    count = int(np.prod(shape))
    offset = path.stat().st_size - count * 8
    with path.open("rb") as stream:
        header = stream.read(offset)
    if (offset != 200 or header[126:128] != b"IM"
            or np.frombuffer(header[-8:], dtype="<u4").tolist() != [9, count*8]):
        raise ValueError(f"Unsupported MAT payload: {path}")
    return np.memmap(path, dtype="<f8", mode="r", offset=offset,
                     shape=(count,))[:limit]


def photon_number(symbols):
    cache = CACHE_DIR / "tx_power.json"
    if cache.exists():
        return json.loads(cache.read_text(encoding="utf-8"))["alice_photon_number"]
    power = 0.0
    length = None
    for name in ("I_Xdata.txt", "I_Ydata.txt"):
        print("STAGE TX power", name, flush=True)
        values = np.loadtxt(ROOT / "26" / name)
        if length is not None and len(values) != length:
            raise ValueError("TX quadrature lengths differ")
        length = len(values)
        power += float(np.dot(values, values)) / length
        del values
    quantum_power = float(np.mean(np.abs(symbols)**2)) / (cfg.dac_rate / cfg.symbol_rate)
    photons = 2.92e-9 * quantum_power / power / (cfg.hv * cfg.symbol_rate)
    cache.write_text(json.dumps(dict(alice_photon_number=photons,
                                    tx_power=power, quantum_power=quantum_power),
                               indent=2), encoding="utf-8")
    return photons


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--post-only", action="store_true")
    parser.add_argument("--raw-limit", type=int, default=32000000)
    parser.add_argument("--max-blocks", type=int, default=40000)
    parser.add_argument("--mode2-gain-scale", type=float, default=10.0)
    args = parser.parse_args()
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    symbols = loadmat(ROOT / "26/symbol.mat")["symbol"][0][:, 0]
    training = loadmat(ROOT / "26/train.mat")["train"][0][:, 0]
    photons = photon_number(symbols)
    print("alice_photon_number", photons, flush=True)
    if not args.post_only:
        trace_info, freq_info = {}, {}
        started = time.perf_counter()
        rx.dual_dsp_bob_shared_clock_unshared_lo_sig_modified(
            None, mat_vector("sp101_ch1.mat", args.raw_limit),
            mat_vector("sp101_ch2.mat", args.raw_limit), training, symbols,
            cfg.symbol_rate, symbols, cfg.C_symbol_rate, cfg.C_roll_off,
            cfg.C_frequencies, photons, cfg.dac_rate, cfg.adc_rate,
            cfg.data_num_symbols, cfg.train_num_symbols, cfg.iter, cfg.roll_off,
            cfg.frequency_shift, cfg.zc_length, cfg.zc_root, cfg.zc_rate,
            cfg.Qtone_filtering_cutoff, cfg.Ctone_filtering_cutoff,
            cfg.Ptone_filtering_cutoff, cfg.process_subframes,
            cfg.subframe_length, cfg.fir_size, excl=cfg.excl,
            pilot_phase_filtering_size=cfg.pilot_phase_filtering_size,
            schema=cfg.schema, debug=False,
            electronic_sequence=mat_vector("spne102_ch1.mat", args.raw_limit),
            electronic_shot_sequence=mat_vector("spnt102_ch1.mat", args.raw_limit),
            _freq_out=freq_info, _freq_only=False, _stream_out=trace_info,
            _stream_max_blocks=args.max_blocks,
            _stream_mode2_gain_scale=args.mode2_gain_scale,
            _comparison_dir=CACHE_DIR,
        )
        trace_info["trace"].to_csv(RESULT_DIR / "timing_trace.csv", index=False)
        trace_info["acquisition_probe_trace"].to_csv(RESULT_DIR / "acquisition_trace.csv", index=False)
        info = {k:v for k,v in trace_info.items()
                if k not in ("trace", "acquisition_probe_trace", "positions")}
        info.update(frontend_and_timing_seconds=time.perf_counter()-started,
                    alice_photon_number=photons, raw_limit=args.raw_limit,
                    max_blocks=args.max_blocks, mode2_gain_scale=args.mode2_gain_scale,
                    noise_files=["spne102_ch1.mat", "spnt102_ch1.mat"])
        (RESULT_DIR / "timing_metadata.json").write_text(
            json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8")
        del trace_info
    signal = np.load(CACHE_DIR / "signal_symbols.npy", mmap_mode="r")
    info = json.loads((RESULT_DIR / "timing_metadata.json").read_text(encoding="utf-8"))
    rows = []
    for mode in ("resampled", "unresampled"):
        print("STAGE post-timing DSP", mode, flush=True)
        electronic = np.load(CACHE_DIR / f"electronic_{mode}.npy", mmap_mode="r")
        total = np.load(CACHE_DIR / f"total_{mode}.npy", mmap_mode="r")
        diagnostics = {}
        np.random.seed(20261018)
        started = time.perf_counter()
        output = rx.finish_receiver_after_timing(
            signal, electronic, total, symbols, training,
            cfg.data_num_symbols, cfg.train_num_symbols, info,
            _stream_out=diagnostics)
        snr, eta, vel, transmittance, excess, skr = DefaultEstimator.estimate_noshot(
            output[1][0], output[0][0], photons, output[2][0])
        row = dict(noise_processing=mode, snr_db=float(snr), detection_efficiency=float(eta),
                   electronic_noise_snu=float(np.asarray(vel).squeeze()),
                   transmittance=float(np.asarray(transmittance).item()),
                   excess_noise_snu=float(np.asarray(excess).item()),
                   skr_bits_per_symbol=float(np.asarray(skr).item()),
                   quantum_symbols=int(output[0].shape[1]),
                   elapsed_seconds=time.perf_counter()-started, **diagnostics)
        row["negative_excess_noise"] = bool(np.asarray(excess).item() < 0)
        rows.append(row)
        np.savez(RESULT_DIR / f"symbols_{mode}.npz", bob=output[0], alice=output[1], vel=output[2])
        pd.DataFrame(rows).to_csv(RESULT_DIR / "parameter_comparison.csv", index=False)
        (RESULT_DIR / "parameter_comparison.json").write_text(
            json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")
        print(json.dumps(row, indent=2, ensure_ascii=False), flush=True)
        del output
    sources = ("DSP_FLL_test_v0.py", "qosst_bob/dsp/godard.py",
               "qosst_bob/dsp/rxdsp_overlapFFT.py")
    (RESULT_DIR / "source_hashes.json").write_text(json.dumps(
        {p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in sources}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
