"""Batch test: final-ppm resampling, first-order phase recovery, then receiver DSP."""

from __future__ import annotations

import argparse
import gc
import importlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = ROOT / "final/scripts"
RESULTS = ROOT / "final/results/separate_timing_batch_101_120"
CACHE = ROOT / "final/cache/separate_timing_batch_101_120"
MODE2_GAIN = 5.0
ALGORITHMS = {
    "godard": ("godard_streaming_fft_spline", "rxdsp_overlapFFT_godard_final_ppm_noise_lowmem", 1.0),
    "gardner": ("gardner_same_loop_fft_spline", "rxdsp_overlapFFT_gardner_same_loop_lowmem", 4.5),
}
os.environ["MPLBACKEND"] = "Agg"
sys.path[:0] = [str(SCRIPTS), str(ROOT)]


def save_json(path, values):
    path.write_text(json.dumps(values, indent=2, ensure_ascii=False), encoding="utf-8")


def phase_only_retime(data, *, algorithm, epsilon, resampler, fft_size, sps):
    """Fixed-rate resampling; only the first-order phase loop is enabled."""
    import numpy as np
    import pandas as pd

    loop = importlib.import_module(ALGORITHMS[algorithm][0])
    detector = loop.TR_godard_streaming(fft_size, sps)
    detector.tr_2nd_en = 0
    detector.freq_loop_en = 0
    detector.imag_2nd_lck = 1
    detector.imag_2nd_lck_latch = 1
    detector.phi_loop_en = 1
    resampler.reset(initial_position=0.0)
    payload = fft_size // 2
    omega = 2 * np.pi * np.fft.fftfreq(fft_size)
    fft_buffer = np.zeros((data.shape[0], fft_size), dtype=np.complex128)
    phase = 0.0
    chunks, rows = [], []
    trailing_partial_samples = 0
    while True:
        current, positions = resampler.pull(epsilon)
        if positions.size < payload:
            trailing_partial_samples = int(positions.size)
            break
        fft_buffer[:, :payload] = fft_buffer[:, payload:]
        fft_buffer[:, payload:] = current
        spectrum = np.fft.fft(fft_buffer, axis=1) / np.sqrt(fft_size)
        spectrum *= np.exp(1j * omega * phase)[None, :]
        applied_phase = phase
        phase, _, ted_imag, _ = detector.run(spectrum[0], 0, 0)
        phase = float(np.asarray(phase).item())
        corrected = np.fft.ifft(spectrum, axis=1) * np.sqrt(fft_size)
        chunks.append(corrected[:, payload:].copy())
        rows.append(dict(
            block=len(rows),
            estimated_frequency_ppm=epsilon * 1e6,
            tr_tao=phase,
            applied_phase_samples=applied_phase,
            ted_imag=float(np.real(np.asarray(ted_imag).item())),
            phase_locked=bool(np.asarray(detector.ted_lck_ind_latch).item()),
            base_next_position=float(resampler.position),
        ))
    output = (np.concatenate(chunks, axis=1) if chunks else
              np.empty((data.shape[0], 0), dtype=np.complex128))
    return output, pd.DataFrame(rows), float(resampler.position), trailing_partial_samples


def install_separate_retime(rx, algorithm, result):
    """Keep the current frequency estimator; rebuild phase recovery from zero."""
    import numpy as np
    from run_timing_batch_101_120 import save_plot
    from streaming_spline_resampler import StreamingSplineResampler

    original_retime = rx.retime_godard_streaming

    def separate_retime(data, **kwargs):
        values = np.asarray(data)
        if values.ndim == 1:
            values = values[None, :]
        fft_size = int(kwargs.get("fft_size", 1280))
        sps = int(kwargs.get("sps", 10))
        resampler = StreamingSplineResampler(
            values, block_size=fft_size // 2,
            lookahead_blocks=float(kwargs.get("lookahead_blocks", 2.0)))
        kwargs = {**kwargs, "max_blocks": None, "keep_positions": False}
        print("STAGE frequency estimation (mode 1 and mode 2)", flush=True)
        scan_output, scan = original_retime(values, resampler=resampler, **kwargs)
        del scan_output
        gc.collect()
        frequency_trace = scan["trace"]
        if frequency_trace.empty:
            raise RuntimeError("Frequency-estimation trace is empty")
        frequency_trace.to_csv(result / "frequency_estimation_trace.csv", index=False)
        acquisition = scan.get("acquisition_probe_trace")
        if acquisition is not None:
            acquisition.to_csv(result / "acquisition_trace.csv", index=False)
        save_plot(frequency_trace, "estimated_frequency_ppm",
                  "Estimated clock difference / ppm", "frequency_ppm", result)
        epsilon = float(scan["delta_f"])
        if not np.isfinite(epsilon) or abs(epsilon) >= 0.01:
            raise RuntimeError("Invalid final frequency estimate")
        stages = dict(
            algorithm=algorithm, final_frequency_ppm=epsilon * 1e6,
            frequency_estimation_blocks=int(len(frequency_trace)),
            frequency_tail_std_ppm=float(frequency_trace.estimated_frequency_ppm.tail(8000).std()),
            frequency_tail_drift_ppm=float(
                frequency_trace.estimated_frequency_ppm.iloc[-1]
                - frequency_trace.estimated_frequency_ppm.iloc[max(0, len(frequency_trace) - 8000)]),
            phase_frequency_correction_ppm=epsilon * 1e6,
        )
        save_json(result / "timing_stages.json", stages)
        print(f"STAGE fixed-ppm resampling and phase recovery: {epsilon * 1e6:.9f} ppm", flush=True)
        corrected, phase_trace, next_position, trailing = phase_only_retime(
            values, algorithm=algorithm, epsilon=epsilon, resampler=resampler,
            fft_size=fft_size, sps=sps)
        if phase_trace.empty:
            raise RuntimeError("First-order phase-recovery trace is empty")
        phase_trace.to_csv(result / "phase_only_trace.csv", index=False)
        save_plot(phase_trace, "tr_tao", "Timing phase estimate / samples", "tr_tao", result)
        phase_tail = phase_trace.tail(8000)
        stages.update(
            final_tr_tao_samples=float(phase_trace.tr_tao.iloc[-1]),
            phase_tail_std_samples=float(phase_tail.tr_tao.std()),
            phase_tail_drift_samples=float(phase_tail.tr_tao.iloc[-1] - phase_tail.tr_tao.iloc[0]),
            phase_recovery_blocks=int(len(phase_trace)),
            phase_tail_lock_fraction=float(phase_tail.phase_locked.mean()),
        )
        save_json(result / "timing_stages.json", stages)
        info = dict(scan)
        info.update(
            trace=phase_trace, delta_f=epsilon,
            output_samples=int(corrected.shape[1]),
            next_source_position=next_position, trailing_partial_samples=trailing,
            frequency_scan_final_ppm=epsilon * 1e6,
            phase_only_final_tr_tao=stages["final_tr_tao_samples"],
            timing_method="final-ppm resampling followed by first-order FFT phase recovery",
        )
        return corrected, info

    rx.retime_godard_streaming = separate_retime


def run_record(algorithm, file_id, keep_cache):
    import numpy as np
    from scipy.io import loadmat
    from run_sp101_ppm_noise_comparison import mat_vector
    import run_godard_streaming_fft_spline_sync as cfg
    from post_dsp_concat_fast import finish_receiver_after_timing_fast
    from qosst_bob.parameters_estimation.base import DefaultEstimator

    loop_name, rx_name, mode1_gain = ALGORITHMS[algorithm]
    loop = importlib.import_module(loop_name)
    original_init = loop.TR_godard_streaming.__init__

    def scaled_init(self, fftsize, sps, tracking_update_blocks=1, mode2_gain_scale=1.0):
        original_init(self, fftsize, sps, tracking_update_blocks, mode2_gain_scale)
        self.imag_kp *= mode1_gain
        self.imag_ki *= mode1_gain

    loop.TR_godard_streaming.__init__ = scaled_init
    rx = importlib.import_module(f"rxdsp_variants.{rx_name}")
    result = RESULTS / algorithm / f"sp{file_id}"
    cache = CACHE / algorithm / f"sp{file_id}"
    result.mkdir(parents=True, exist_ok=True)
    cache.mkdir(parents=True, exist_ok=True)
    install_separate_retime(rx, algorithm, result)
    started = time.perf_counter()
    symbols = loadmat(ROOT / "26/symbol.mat")["symbol"][0][:, 0]
    training = loadmat(ROOT / "26/train.mat")["train"][0][:, 0]
    tx_path = ROOT / "final/cache/sp101_ppm_noise_comparison/tx_power.json"
    photons = float(json.loads(tx_path.read_text(encoding="utf-8"))["alice_photon_number"])
    if not np.isfinite(photons) or photons <= 0:
        raise ValueError("Invalid Alice photon number")

    info = {}
    print(f"START {algorithm} sp{file_id}", flush=True)
    rx.dual_dsp_bob_shared_clock_unshared_lo_sig_modified(
        None, mat_vector(f"sp{file_id}_ch1.mat", None),
        mat_vector(f"sp{file_id}_ch2.mat", None), training, symbols,
        cfg.symbol_rate, symbols, cfg.C_symbol_rate, cfg.C_roll_off,
        cfg.C_frequencies, photons, cfg.dac_rate, cfg.adc_rate,
        cfg.data_num_symbols, cfg.train_num_symbols, cfg.iter, cfg.roll_off,
        cfg.frequency_shift, cfg.zc_length, cfg.zc_root, cfg.zc_rate,
        cfg.Qtone_filtering_cutoff, cfg.Ctone_filtering_cutoff,
        cfg.Ptone_filtering_cutoff, cfg.process_subframes,
        cfg.subframe_length, cfg.fir_size, excl=cfg.excl,
        pilot_phase_filtering_size=cfg.pilot_phase_filtering_size,
        schema=cfg.schema, debug=False,
        electronic_sequence=mat_vector("spne102_ch1.mat", None),
        electronic_shot_sequence=mat_vector("spnt102_ch1.mat", None),
        _freq_only=False, _stream_out=info, _stream_max_blocks=None,
        _stream_mode2_gain_scale=MODE2_GAIN, _comparison_dir=cache,
    )
    if not np.isclose(info["noise_final_frequency_ppm"], info["delta_f"] * 1e6, rtol=0, atol=1e-10):
        raise RuntimeError("Noise and signal frequency corrections differ")
    for key in ("trace", "acquisition_probe_trace", "positions"):
        info.pop(key, None)
    info.update(
        algorithm=algorithm, file_id=file_id, mode1_gain_scale=mode1_gain,
        mode2_gain_scale=MODE2_GAIN, alice_photon_number=photons,
        receiver_implementation=rx.__name__,
        noise_files=["spne102_ch1.mat", "spnt102_ch1.mat"],
    )
    save_json(result / "timing_metadata.json", info)

    signal = np.load(cache / "signal_symbols.npy", mmap_mode="r")
    signal_count = info["noise_output_samples"] // int(cfg.adc_rate / cfg.symbol_rate) - 2048
    if signal_count <= 0:
        raise RuntimeError("Too few matched-filter output symbols")
    signal = signal[:, :signal_count]
    electronic = np.load(cache / "electronic_final_ppm.npy", mmap_mode="r")
    total = np.load(cache / "total_final_ppm.npy", mmap_mode="r")
    np.random.seed(20261018)
    diagnostics = {}
    output = finish_receiver_after_timing_fast(
        signal, electronic, total, symbols, training,
        cfg.data_num_symbols, cfg.train_num_symbols, info, _stream_out=diagnostics)
    estimates = DefaultEstimator.estimate_noshot(output[1][0], output[0][0], photons, output[2][0])
    snr, eta, vel, transmittance, xi, skr = [float(np.asarray(value).item()) for value in estimates]
    if not all(np.isfinite(value) for value in (snr, eta, vel, transmittance, xi, skr)):
        raise ValueError("Nonfinite parameter estimate")
    stages = json.loads((result / "timing_stages.json").read_text(encoding="utf-8"))
    row = dict(
        **stages, file_id=file_id, status="completed",
        snr_db=snr, detection_efficiency=eta, electronic_noise_snu=vel,
        transmittance=transmittance, excess_noise_snu=xi,
        skr_bits_per_symbol=skr, reconciliation_efficiency=0.96,
        negative_excess_noise=bool(xi < 0),
        quantum_symbols=int(output[0].shape[1]),
        elapsed_seconds=time.perf_counter() - started,
        **diagnostics,
    )
    save_json(result / "parameters.json", row)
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

    columns = {
        "algorithm": "检测算法", "file_id": "数据编号", "status": "状态",
        "final_frequency_ppm": "最终检测频差/ppm", "snr_db": "信噪比/dB",
        "detection_efficiency": "探测效率", "electronic_noise_snu": "电噪声/SNU",
        "transmittance": "信道透过率", "excess_noise_snu": "过量噪声/SNU",
        "skr_bits_per_symbol": "渐近安全密钥率/(bit/symbol)",
        "final_tr_tao_samples": "最终一阶环输出/采样点", "error": "错误信息",
    }
    rows = []
    for file_id in file_ids:
        for algorithm in algorithms:
            path = RESULTS / algorithm / f"sp{file_id}/parameters.json"
            if path.exists():
                values = json.loads(path.read_text(encoding="utf-8"))
                rows.append({label: values.get(key) for key, label in columns.items()})
    RESULTS.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows, columns=list(columns.values())).to_csv(
        RESULTS / "参数估计与频差汇总.csv", index=False, encoding="utf-8-sig")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", type=int, default=101)
    parser.add_argument("--end", type=int, default=120)
    parser.add_argument("--algorithms", nargs="+", choices=ALGORITHMS, default=list(ALGORITHMS))
    parser.add_argument("--keep-cache", action="store_true")
    parser.add_argument("--worker", nargs=2, metavar=("ALGORITHM", "FILE_ID"), help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        algorithm, record = args.worker
        file_id = int(record)
        if algorithm not in ALGORITHMS or not 101 <= file_id <= 120:
            parser.error("Invalid worker algorithm or file ID")
        try:
            run_record(algorithm, file_id, args.keep_cache)
        except Exception as exc:
            result = RESULTS / algorithm / f"sp{file_id}"
            result.mkdir(parents=True, exist_ok=True)
            stage_path = result / "timing_stages.json"
            row = json.loads(stage_path.read_text(encoding="utf-8")) if stage_path.exists() else {}
            row.update(algorithm=algorithm, file_id=file_id, status="failed",
                       error=f"{type(exc).__name__}: {exc}")
            save_json(result / "parameters.json", row)
            traceback.print_exc()
            raise
        return
    if not 101 <= args.start <= args.end <= 120:
        parser.error("Record range must be within sp101-sp120")
    file_ids = list(range(args.start, args.end + 1))
    failures = 0
    for file_id in file_ids:
        for algorithm in args.algorithms:
            folder = RESULTS / algorithm / f"sp{file_id}"
            folder.mkdir(parents=True, exist_ok=True)
            # Clear only status files, so a failed rerun cannot reuse old results.
            for name in ("parameters.json", "timing_stages.json", "timing_metadata.json"):
                (folder / name).unlink(missing_ok=True)
            print(f"START {algorithm} sp{file_id} (log: {folder / 'run.log'})", flush=True)
            command = [sys.executable, "-u", "-B", str(Path(__file__).resolve()),
                       "--worker", algorithm, str(file_id)]
            if args.keep_cache:
                command.append("--keep-cache")
            with (folder / "run.log").open("w", encoding="utf-8") as log:
                status = subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
            path = folder / "parameters.json"
            if not path.exists():
                stages_path = folder / "timing_stages.json"
                row = json.loads(stages_path.read_text(encoding="utf-8")) if stages_path.exists() else {}
                row.update(algorithm=algorithm, file_id=file_id, status="failed",
                           error=f"Worker exited with code {status.returncode}; see run.log")
                save_json(path, row)
            row = json.loads(path.read_text(encoding="utf-8"))
            failures += int(status.returncode != 0 or row["status"] != "completed")
            print(f"DONE {algorithm} sp{file_id}: {row['status']}, "
                  f"ppm={row.get('final_frequency_ppm', 'unavailable')}", flush=True)
            write_summary(args.algorithms, file_ids)
    print(f"Summary: {RESULTS / '参数估计与频差汇总.csv'}", flush=True)
    if failures:
        raise SystemExit(f"{failures} record(s) failed; see the summary and per-record run.log")


if __name__ == "__main__":
    main()
