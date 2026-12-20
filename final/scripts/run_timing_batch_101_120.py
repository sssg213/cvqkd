"""Run Godard and Gardner timing recovery on sp101-sp120, one record per process."""

from __future__ import annotations

import argparse
import gc
import importlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = ROOT / "final/scripts"
RESULTS = ROOT / "final/results/timing_batch_101_120"
CACHE = ROOT / "final/cache/timing_batch_101_120"
RAW_LIMIT = 32_000_000
MAX_BLOCKS = 40_000
MODE2_GAIN = 5.0
ALGORITHMS = {
    "godard": ("godard_streaming_fft_spline", "rxdsp_overlapFFT_godard_final_ppm_noise_lowmem", 1.0),
    "gardner": ("gardner_same_loop_fft_spline", "rxdsp_overlapFFT_gardner_same_loop_lowmem", 4.5),
}


def save_plot(trace, column, ylabel, stem, folder):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    x = trace["block"].to_numpy() + 1
    y = trace[column].to_numpy()
    with plt.rc_context({
        "font.family": "DejaVu Sans", "font.size": 9,
        "axes.linewidth": 0.8, "xtick.direction": "in", "ytick.direction": "in",
        "xtick.top": True, "ytick.right": True,
        "savefig.facecolor": "white", "figure.facecolor": "white",
    }):
        fig, ax = plt.subplots(figsize=(6.0, 3.5), constrained_layout=True)
        ax.plot(x, y, color="#17568a", lw=0.9)
        ax.set_xlabel("Timing-recovery block")
        ax.set_ylabel(ylabel)
        ax.set_xlim(x[0], x[-1])
        ax.grid(True, color="0.86", linewidth=0.45)
        fig.savefig(folder / f"{stem}.png", dpi=300)
        fig.savefig(folder / f"{stem}.pdf")
        plt.close(fig)


def run_record(algorithm: str, file_id: int, keep_cache: bool):
    import numpy as np
    from scipy.io import loadmat

    sys.path[:0] = [str(SCRIPTS), str(ROOT)]
    from run_sp101_ppm_noise_comparison import mat_vector
    import run_godard_streaming_fft_spline_sync as cfg
    from post_dsp_concat_fast import finish_receiver_after_timing_fast
    from qosst_bob.parameters_estimation.base import DefaultEstimator

    loop_name, rx_name, mode1_gain = ALGORITHMS[algorithm]
    loop = importlib.import_module(loop_name)
    original_init = loop.TR_godard_streaming.__init__

    def scaled_init(self, fftsize, sps, tracking_update_blocks=1,
                    mode2_gain_scale=1.0):
        original_init(self, fftsize, sps, tracking_update_blocks,
                      mode2_gain_scale)
        self.imag_kp *= mode1_gain
        self.imag_ki *= mode1_gain

    loop.TR_godard_streaming.__init__ = scaled_init
    rx = importlib.import_module(f"rxdsp_variants.{rx_name}")

    result = RESULTS / algorithm / f"sp{file_id}"
    cache = CACHE / algorithm / f"sp{file_id}"
    result.mkdir(parents=True, exist_ok=True)
    cache.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    symbols = loadmat(ROOT / "26/symbol.mat")["symbol"][0][:, 0]
    training = loadmat(ROOT / "26/train.mat")["train"][0][:, 0]
    tx_info = json.loads((ROOT / "final/cache/sp101_ppm_noise_comparison/tx_power.json").read_text(encoding="utf-8"))
    photons = tx_info["alice_photon_number"]

    info = {}
    print(f"Timing recovery: {algorithm}, sp{file_id}", flush=True)
    rx.dual_dsp_bob_shared_clock_unshared_lo_sig_modified(
        None, mat_vector(f"sp{file_id}_ch1.mat", RAW_LIMIT),
        mat_vector(f"sp{file_id}_ch2.mat", RAW_LIMIT), training, symbols,
        cfg.symbol_rate, symbols, cfg.C_symbol_rate, cfg.C_roll_off,
        cfg.C_frequencies, photons, cfg.dac_rate, cfg.adc_rate,
        cfg.data_num_symbols, cfg.train_num_symbols, cfg.iter, cfg.roll_off,
        cfg.frequency_shift, cfg.zc_length, cfg.zc_root, cfg.zc_rate,
        cfg.Qtone_filtering_cutoff, cfg.Ctone_filtering_cutoff,
        cfg.Ptone_filtering_cutoff, cfg.process_subframes,
        cfg.subframe_length, cfg.fir_size, excl=cfg.excl,
        pilot_phase_filtering_size=cfg.pilot_phase_filtering_size,
        schema=cfg.schema, debug=False,
        electronic_sequence=mat_vector("spne102_ch1.mat", RAW_LIMIT),
        electronic_shot_sequence=mat_vector("spnt102_ch1.mat", RAW_LIMIT),
        _freq_only=False, _stream_out=info, _stream_max_blocks=MAX_BLOCKS,
        _stream_mode2_gain_scale=MODE2_GAIN, _comparison_dir=cache,
    )

    trace = info.pop("trace")
    acquisition = info.pop("acquisition_probe_trace")
    info.pop("positions", None)
    if "tr_tao" not in trace:
        raise RuntimeError("Timing trace has no tr_tao column")
    if not np.isclose(info["noise_final_frequency_ppm"], info["delta_f"] * 1e6):
        raise RuntimeError("Noise and signal frequency corrections differ")
    trace.to_csv(result / "timing_trace.csv", index=False)
    acquisition.to_csv(result / "acquisition_trace.csv", index=False)
    save_plot(trace, "tr_tao", "Timing phase estimate / samples", "tr_tao", result)
    save_plot(trace, "estimated_frequency_ppm", "Estimated clock difference / ppm", "frequency_ppm", result)
    tail = trace.tail(8000)
    info.update(
        algorithm=algorithm, file_id=file_id, raw_limit=RAW_LIMIT,
        max_blocks=MAX_BLOCKS, mode1_gain_scale=mode1_gain,
        mode2_gain_scale=MODE2_GAIN, alice_photon_number=photons,
        noise_files=["spne102_ch1.mat", "spnt102_ch1.mat"],
        receiver_implementation=rx.__name__,
    )
    (result / "timing_metadata.json").write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8")

    signal = np.load(cache / "signal_symbols.npy", mmap_mode="r")
    signal_count = info["noise_output_samples"] // int(cfg.adc_rate / cfg.symbol_rate) - 2048
    signal = signal[:, :signal_count]
    electronic = np.load(cache / "electronic_final_ppm.npy", mmap_mode="r")
    total = np.load(cache / "total_final_ppm.npy", mmap_mode="r")
    np.random.seed(20261018)
    diagnostics = {}
    output = finish_receiver_after_timing_fast(
        signal, electronic, total, symbols, training,
        cfg.data_num_symbols, cfg.train_num_symbols, info,
        _stream_out=diagnostics,
    )
    estimates = DefaultEstimator.estimate_noshot(
        output[1][0], output[0][0], photons, output[2][0]
    )
    snr, eta, vel, transmittance, xi, skr = [float(np.asarray(x).item()) for x in estimates]
    if not all(np.isfinite(v) for v in (snr, eta, vel, transmittance, xi, skr)):
        raise ValueError("Nonfinite parameter estimate")
    row = dict(
        algorithm=algorithm, file_id=file_id, status="completed",
        mode1_gain_scale=mode1_gain, mode2_gain_scale=MODE2_GAIN,
        initial_frequency_ppm=info["initial_frequency_ppm"],
        final_frequency_ppm=info["delta_f"] * 1e6,
        frequency_tail_std_ppm=float(tail["estimated_frequency_ppm"].std()),
        tr_tao_tail_std_samples=float(tail["tr_tao"].std()),
        noise_fixed_ratio=info["noise_fixed_ratio"],
        snr_db=snr, detection_efficiency=eta,
        reconciliation_efficiency=0.96,
        electronic_noise_snu=vel, transmittance=transmittance,
        excess_noise_snu=xi, skr_bits_per_symbol=skr,
        valid_parameter_estimate=bool(xi > 0 and 0 < transmittance < 1),
        negative_excess_noise=bool(xi < 0),
        quantum_symbols=int(output[0].shape[1]),
        elapsed_seconds=time.perf_counter() - start,
        **diagnostics,
    )
    (result / "parameters.json").write_text(json.dumps(row, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(row, ensure_ascii=False), flush=True)
    if not keep_cache:
        del signal, electronic, total, output
        gc.collect()
        target = cache.resolve()
        base = CACHE.resolve()
        if target == base or not target.is_relative_to(base) or not target.is_relative_to(ROOT.resolve()):
            raise RuntimeError(f"Unsafe cache path: {target}")
        try:
            shutil.rmtree(target)
        except OSError as exc:
            print(f"Cache cleanup skipped: {exc}", flush=True)


def write_summary(algorithms, file_ids):
    import pandas as pd
    rows = []
    for algorithm in algorithms:
        for file_id in file_ids:
            path = RESULTS / algorithm / f"sp{file_id}/parameters.json"
            if path.exists():
                rows.append(json.loads(path.read_text(encoding="utf-8")))
    RESULTS.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(RESULTS / "parameter_summary.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--algorithms", nargs="+", choices=ALGORITHMS, default=list(ALGORITHMS))
    parser.add_argument("--start", type=int, default=101)
    parser.add_argument("--end", type=int, default=120)
    parser.add_argument("--single-file", type=int)
    parser.add_argument("--algorithm", choices=ALGORITHMS)
    parser.add_argument("--keep-cache", action="store_true")
    args = parser.parse_args()
    if args.single_file is not None:
        if args.algorithm is None:
            parser.error("--single-file requires --algorithm")
        try:
            run_record(args.algorithm, args.single_file, args.keep_cache)
        except Exception as exc:
            folder = RESULTS / args.algorithm / f"sp{args.single_file}"
            folder.mkdir(parents=True, exist_ok=True)
            (folder / "parameters.json").write_text(json.dumps({
                "algorithm": args.algorithm, "file_id": args.single_file,
                "status": "failed", "error": f"{type(exc).__name__}: {exc}",
            }, indent=2, ensure_ascii=False), encoding="utf-8")
            traceback.print_exc()
            raise
        return
    if not 101 <= args.start <= args.end <= 120:
        parser.error("record range must be within sp101-sp120")
    file_ids = list(range(args.start, args.end + 1))
    for algorithm in args.algorithms:
        for file_id in file_ids:
            folder = RESULTS / algorithm / f"sp{file_id}"
            folder.mkdir(parents=True, exist_ok=True)
            existing = folder / "parameters.json"
            required = ("tr_tao.png", "frequency_ppm.png", "timing_trace.csv")
            if existing.exists():
                row = json.loads(existing.read_text(encoding="utf-8"))
                if row.get("status") == "completed" and all((folder / name).exists() for name in required):
                    print(f"SKIP {algorithm} sp{file_id}", flush=True)
                    continue
            print(f"START {algorithm} sp{file_id}", flush=True)
            with (folder / "run.log").open("w", encoding="utf-8") as log:
                command = [
                    sys.executable, "-u", "-B", str(Path(__file__).resolve()),
                    "--algorithm", algorithm, "--single-file", str(file_id),
                ]
                if args.keep_cache:
                    command.append("--keep-cache")
                status = subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
            print(f"DONE {algorithm} sp{file_id}: exit {status.returncode}", flush=True)
            write_summary(args.algorithms, file_ids)
    write_summary(args.algorithms, file_ids)
    print(f"Summary: {RESULTS / 'parameter_summary.csv'}")


if __name__ == "__main__":
    main()
