"""0914 dual-polarization clock comparison, with a common seed for every arm."""
from __future__ import annotations

import argparse
import gc
import hashlib
import itertools
import os
import sys
import tempfile
import contextlib
import time
import traceback
from datetime import datetime
from pathlib import Path

sys.dont_write_bytecode = True
os.environ["MPLBACKEND"] = "Agg"
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SCRIPTS = ROOT/"final"/"scripts"

import numpy as np
import scipy

import link


DEFAULT_CASES = [(0., 0.), (0., -.20), (0., .20), (-.28, 0.), (.28, 0.),
                 (-.28, -.10), (.28, .10)]
EXTRA_CASES = [(-.28, -.1063), (.28, .1247)]
METHODS = ("Chin_FDM", "Mixed_Gardner", "Mixed_Godard", "Gaussian_Gardner", "Gaussian_Godard")


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--platform", type=Path, required=True, help="Local simulation_CVQKD (0914) root")
    p.add_argument("--km", type=float, default=26.)
    p.add_argument("--seeds", nargs="+", type=int, default=[10,11])
    p.add_argument("--power", choices=("native", "matched", "both"), default="both")
    p.add_argument("--ppm", nargs="+", type=float, help="ADC rate offset from nominal")
    p.add_argument("--phase-ui", nargs="+", type=float, help="Positive = later symbol centers")
    p.add_argument("--guard-ui", type=int, default=12, help="Fixed extra blank region on each training edge")
    p.add_argument("--chin-symbols", type=int, default=0, help="0 uses the available auxiliary stream")
    p.add_argument("--grid", type=int, default=1000, help="Power search points/UI; use 10 for ADC grid")
    p.add_argument("--plan", action="store_true", help="Show settings without running or writing results")
    p.add_argument("--no-traces", action="store_true", help="Omit per-block NPZ trajectories")
    p.add_argument("--off-grid", action="store_true", help="Also include non-grid phase injections")
    p.add_argument("--ideal-controls", action="store_true", help="Include ideal-clock diagnostics by layout")
    args = p.parse_args()
    if args.ppm is None and args.phase_ui is None:
        args.cases = DEFAULT_CASES + (EXTRA_CASES if args.off_grid else [])
    else:
        if args.off_grid:
            p.error("Specify custom clock points or use --off-grid with the default points")
        args.cases = list(itertools.product(args.ppm or [0.], args.phase_ui or [0.]))
    args.budgets = ["native", "matched"] if args.power == "both" else [args.power]
    args.layouts = [("tdm","common")] + [("chin", power) for power in args.budgets]
    if args.ideal_controls:
        args.layouts.extend(("pilots", power) for power in args.budgets)
    if not np.isfinite(args.km) or args.km < 0:
        p.error("Invalid distance")
    if len(set(args.seeds)) != len(args.seeds) or any(not 0 <= x < 2**32 for x in args.seeds):
        p.error("Seeds must be distinct unsigned 32-bit integers")
    if not 2 <= args.guard_ui <= 40 or args.grid < link.SPS or args.grid % link.SPS:
        p.error("Use a 2..40 UI guard and a grid that is a positive multiple of 10")
    if not 0 <= args.chin_symbols <= link.NUI - 256:
        p.error("Invalid auxiliary observation length")
    if len(set(args.cases)) != len(args.cases):
        p.error("Duplicate test condition")
    for ppm, phase in args.cases:
        if not np.isfinite([ppm, phase]).all() or abs(phase) >= .5:
            p.error("Supply finite values with abs(phase) < 0.5 UI")
        drift = abs(ppm)*1e-6*link.NUI + abs(phase)*(1+abs(ppm)*1e-6)
        if drift+1 >= args.guard_ui:
            p.error(f"Clock drift {drift:.3f} UI risks exposing QPSK. Increase --guard-ui or decrease the offset.")
    args.platform = args.platform.expanduser().resolve()
    if not (args.platform/"qosst_core/comm/filters_FFT.py").is_file():
        p.error("--platform must point to a local 0914 installation containing qosst_core/comm/filters_FFT.py")
    return args


def source_hashes(a):
    files = [a.platform/f for f in ("definePara.py", "optical.py", "fiber.py", "txdsp.py",
                                    "rxdsp.py", "exampleDSP_DPIQ_0914.py", "qosst_alice/dsp_overlapFFT_XY.py",
                                    "qosst_bob/dsp/rxdsp_overlapFFT.py", "qosst_bob/dsp/pilots.py",
                                    "qosst_bob/parameters_estimation/base.py",
                                    "qosst_core/comm/filters_FFT.py", "qosst_core/comm/zc.py")]
    files += [HERE/"timing_profile.py"]
    files += [SCRIPTS/f for f in ("gardner_same_loop_fft_spline.py", "godard_streaming_fft_spline.py",
                                   "streaming_spline_resampler.py")]
    files += [ROOT/"qosst_bob"/"dsp"/"gardner.py",
              ROOT/"qosst_skr"/"gaussian_trusted_heterodyne_asymptotic.py", ROOT/"qosst_skr"/"utils.py"]
    files += [HERE/n for n in ("run.py", "link.py", "recovery.py", "report.py", "payload.py", "run.cmd", "run_all.cmd")]
    return {str(f):hashlib.sha256(f.read_bytes()).hexdigest() for f in files}


def show_plan(a):
    print("Read-only platform:", a.platform)
    print("0914 X + Y, 10 QPSK + 100 Gaussian x 32768, one additional 10-symbol training word.")
    print("Stage 1: independent 1280/640, up to 56320 nominal blocks, capture/replay.")
    print("Stage 2: held rate, phase-only + SRRC + 10:1 on 2560/1280, 256-point IFFT.")
    print("Methods:", ", ".join(METHODS))
    print("Paired seeds:", a.seeds, " Cases (ppm, UI):", a.cases)
    print("Distance (km):", a.km, "RF bands and tones (Hz):", link.check_spectrum())
    print("TDM reused across budgets:", a.budgets, " Extra ideal-clock controls:", a.ideal_controls)
    print("Unique trials:", len(a.seeds)*len(a.cases)*(4+len(a.budgets)))
    print("Approximate scratch space per seed: %.2f GiB" %
          (len(a.layouts)*2*(link.NUI*link.SPS+2*link.PAD_SAMPLES)*8/2**30))


def check_grid(a):
    grid = link.PulseGrid(a.platform)
    print(f"SRRC check passed: {len(grid.h)} active bins, "
          f"max folded gain error = {grid.max_fold_error:.3g}", flush=True)
    return grid


def run(a):
    import recovery as rec
    import payload
    import report
    source = source_hashes(a)
    grid = check_grid(a)
    pe = link.private_file(a.platform/"qosst_bob/parameters_estimation/base.py").DefaultEstimator.estimate
    folder = HERE/"results"/(datetime.now().strftime("%Y%m%d_%H%M%S_%f")+"_"+a.power)
    folder.mkdir(parents=True, exist_ok=False)
    if not a.no_traces:
        (folder/"traces").mkdir()
    print("Results:",folder,flush=True)
    pairs = len(a.seeds)*len(a.cases)
    meta = dict(status="running", args=vars(a), source_sha256=source,
                versions=dict(python=sys.version, numpy=np.__version__, scipy=scipy.__version__),
                methods=METHODS, paired_cases=pairs, planned=pairs*(4+len(a.budgets)),
                controls_planned=pairs*len(a.layouts) if a.ideal_controls else 0,
                nominal_baud=link.RS, fs_nominal=link.FS, sps=link.SPS, rolloff=link.ROLL,
                tdm_train=link.TRAIN, gaussian=link.DATA, groups=link.GROUPS,
                extra_terminal_train=link.TRAIN, preamble_samples=link.PREFIX,
                zc=dict(length=link.ZC_LEN, root=link.ZC_ROOT, repeat=link.ZC_REPEAT, hz=link.ZC_IF),
                nominal_layouts={layout+"_"+power:link.powers(layout,"native" if power=="common" else power)
                                 for layout, power in a.layouts},
                nominal_photons=payload.PHOTONS, attenuation_db_per_km=.2,
                frequency_profile=rec.batch.__file__, mode2_gain=rec.batch.MODE2_GAIN,
                mode1_gain={k:v[2] for k,v in rec.batch.ALGORITHMS.items()},
                scan_phase_kp=dict(gardner=4, godard=1), replay_phase_kp=1,
                scan_fft=rec.FFT, scan_hop=rec.HOP, nominal_scan_blocks=link.NUI*link.SPS//rec.HOP,
                joint_fft=link.FFT_ADC, joint_hop=rec.RX_HOP, symbol_ifft=link.FFT_SYM,
                rx_delay_ui=rec.OUT_DELAY, nominal_rx_blocks=link.NUI*link.SPS//rec.RX_HOP,
                srrc=dict(mapping="even from nonnegative 0914 SRRC bins", active_bins=len(grid.h),
                          max_fold_error=grid.max_fold_error),
                guard_ui=a.guard_ui, taper_ui=4,
                active_gate_samples=int(np.count_nonzero(rec.gate(a.guard_ui))),
                receiver="Known coarse start. X timing applied to both ports. Fixed SOP. TDM phase correction per port.",
                noise="ENU and SENU on both ports, same ADC clock, signal-estimated rate only, no self-lock",
                noise_samples=link.NOISE_SAMPLES, noise_skip=payload.SKIP,
                measured_groups=[payload.FIRST,payload.STOP], group_range="zero-based, exclusive stop",
                lock_rule="Warn if last-fifth phase lock fraction < .95 in either pass, or no tail updates.",
                estimates="0914 DefaultEstimator per polarization, eta=.72 beta=.96. SKR per Gaussian symbol.",
                chin="Pilot phase-difference slope and auxiliary-band power search, platform adaptation")
    rows, controls = [], []
    report.write_json(folder/"metadata.json", meta)
    def save():
        report.write_table(folder/"trials.csv",rows)
        report.write_table(folder/"summary.csv",report.summarize(rows))
        report.write_table(folder/"paired.csv",report.paired(rows))
        report.write_table(folder/"stability.csv",report.stability(rows))
        report.write_table(folder/"ideal_clock.csv",controls)
        meta.update(completed=len(rows), failed=sum(r["status"]=="failed" for r in rows),
                    lock_warnings=sum(bool(r.get("lock_warning")) for r in rows),
                    controls_completed=len(controls),
                    controls_failed=sum(r["status"]=="failed" for r in controls))
        report.write_json(folder/"metadata.json",meta)

    def record(base, method, raw, ports, shared, noise, timing=None, algorithm=None, ideal=False):
        row = dict(base, method=method, status="failed")
        label = "s{seed}_c{case_index:03d}_{layout}_{power}_{method}".format(**row)
        ppm, phi = base["true_ppm"], base["injected_phase_ui"]
        print(f"[{len(rows)+1}/{meta['planned']}] {label} ({ppm:+g} ppm, {phi:+g} UI)", flush=True)
        start = time.perf_counter()
        try:
            fixed_ui = 0.
            if ideal:
                # This result goes only to ideal_clock.csv.
                stats, fixed_ui, diag = {"step":1+ppm*1e-6}, phi, {}
            elif method == "Chin_FDM":
                stats, fixed_ui, diag = rec.chin(raw[0], a.chin_symbols, a.grid)
            else:
                print("  1/2  Independent frequency loop",flush=True)
                stats, diag = rec.estimate_frequency(ports[0] if timing is None else timing, algorithm)
            row.update(stats)
            step = stats["step"]
            row.update(estimated_ppm=(step-1)*1e6, error_ppm=(step-1)*1e6-ppm)
            print("  2/2  Held rate %.8f ppm, X/Y joint timing + filter + decimation" %
                  row["estimated_ppm"], flush=True)
            z, phases, joint, phase_trace = rec.process(
                grid, ports, step, algorithm=algorithm, timing=timing, fixed_ui=fixed_ui)
            row.update(joint)
            row.update(report.score(ppm, phi, step, phases))
            warn = (min(row.get("scan_locked_fraction",1.), row.get("replay_locked_fraction",1.)) < .95
                    or row.get("tail_updates",1) == 0)
            row["lock_warning"] = warn
            if not ideal and not a.no_traces:
                report.save_trace(folder/"traces", label, phases, {**diag, **phase_trace},
                                  stats, ppm, phi)
            if ideal and row["phase_rmse_ui"] > 1e-9:
                raise RuntimeError("Known-clock alignment check failed")
            calibrated, audit = payload.filter_noise(grid, noise, step)
            row.update(audit)
            if not (row["rx_step"] == row["enu_step"] == row["senu_step"]):
                raise RuntimeError("Signal and noise sampling clocks disagree")
            row.update(payload.evaluate(pe, z, shared, calibrated))
            if row["gaussian_symbols_per_pol"] != row["scored_symbols"]:
                raise RuntimeError("Timing and PE windows disagree")
            row["status"] = "lock_warning" if warn else "ok"
            print(" ",row["status"], "frequency error %.6g ppm, time RMSE %.6g ps, SNR (X/Y) %.5g / %.5g dB" %
                  (row["error_ppm"],row["phase_rmse_ps"],row["X_snr_db"],row["Y_snr_db"]),flush=True)
        except Exception as exc:
            row["error"] = str(exc)
            with (folder/"failures.log").open("a",encoding="utf-8") as f:
                print(label,file=f)
                traceback.print_exc(file=f)
            print(" FAILED:",exc,flush=True)
        row["receiver_seconds"] = round(time.perf_counter()-start,3)
        (controls if ideal else rows).append(row)
        save()

    def process_layout(cache, common, layout, power, shared, noise):
        stream, adc = cache[layout, power]
        stream.seek(0)
        analog = np.fromfile(stream, dtype=np.float64).reshape(2, -1)
        raw = link.sample_adc(analog, adc, common["seed"], common["true_ppm"], common["injected_phase_ui"])
        del analog
        if raw.shape != (2,link.NUI*link.SPS):
            raise RuntimeError("Unexpected post-ADC payload length")
        base = dict(common, layout=layout, power=power, adc_sha256=hashlib.sha256(raw).hexdigest())
        ports = tuple(rec.Input(rec.frontend(x, False, a.guard_ui)) for x in raw)
        if layout == "tdm":
            for only_g, prefix in ((False,"Mixed"), (True,"Gaussian")):
                # Both loops use the same selected observation. The matched filter always sees full X/Y.
                side = rec.Input(rec.frontend(raw[0], True, a.guard_ui)) if only_g else None
                for algorithm in ("gardner","godard"):
                    record(base, prefix+"_"+algorithm.title(), raw, ports, shared, noise, side, algorithm)
                    gc.collect()
                del side
        elif layout == "chin":
            record(base, "Chin_FDM", raw, ports, shared, noise)
        if a.ideal_controls:
            record(base, "Ideal", raw, ports, shared, noise, ideal=True)

    def process_seed(seed):
        shared = link.frame(seed)
        fingerprint = hashlib.sha256(shared).hexdigest()
        records = payload.noise_records(a.platform, seed)
        with contextlib.ExitStack() as stack:
            cache = {}
            for layout, power in a.layouts:
                print("Generating paired optical capture", seed, layout, power, flush=True)
                budget = "native" if power == "common" else power
                analog, adc = link.capture(a.platform, grid, shared, seed, layout, budget, a.km)
                stream = stack.enter_context(tempfile.TemporaryFile(dir=folder, prefix="optical_"))
                analog.tofile(stream)
                stream.flush()
                cache[layout, power] = stream, adc
                del analog
            for ci, (freq, phi) in enumerate(a.cases):
                print(f"Seed {seed}, point {ci+1}/{len(a.cases)}: dual ENU + SENU",flush=True)
                noise, hashes = payload.calibration(records, freq, phi)
                common = dict(seed=seed, case_index=ci, true_ppm=freq, injected_phase_ui=phi,
                              reference_sha256=fingerprint, **hashes)
                for layout, power in a.layouts:
                    process_layout(cache, common, layout, power, shared, noise)
                    gc.collect()
                del noise
        if hashlib.sha256(shared).hexdigest() != fingerprint:
            raise RuntimeError("Shared transmitter reference changed")

    try:
        for seed in a.seeds:
            process_seed(seed)
            gc.collect()
        if len(rows) != meta["planned"] or len(controls) != meta["controls_planned"]:
            raise RuntimeError("Incomplete comparison")
        if len(report.paired(rows)) != pairs*(2+4*len(a.budgets)):
            raise RuntimeError("Incomplete set of paired comparisons")
        meta["status"] = "complete_with_failures" if meta["failed"] or meta["controls_failed"] else "complete"
    except BaseException:
        meta["status"] = "interrupted"
        with (folder/"failures.log").open("a",encoding="utf-8") as f:
            traceback.print_exc(file=f)
        raise
    finally:
        meta["source_files_unchanged"] = source_hashes(a) == source
        if not meta["source_files_unchanged"]:
            meta["status"] = "source_changed"
        save()
    print("Saved:",folder/"summary.csv", "Warnings:",meta["lock_warnings"],flush=True)
    if meta["status"] != "complete":
        raise SystemExit("Review metadata.json and failures.log before interpreting results.")


if __name__ == "__main__":
    options = arguments()
    show_plan(options)
    if options.plan:
        check_grid(options)
    else:
        run(options)
