"""Run independent clock recovery tests. Invoke via run.cmd from Windows CMD."""
from __future__ import annotations

import os
import sys
sys.dont_write_bytecode = True
os.environ["MPLBACKEND"] = "Agg"
for env in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[env] = "1"

from datetime import datetime
from itertools import groupby
from pathlib import Path
import hashlib
import json
import time
import traceback

import numpy as np
import pandas as pd
from timing_engine import (B, S, ROOT, HERE, RO, UI_PS, apply_trace, baseline,
                           describe, phase_probe, recover, window)
from test_plan import options, plan
from receiver_metrics import load_record, evaluate
from result_tables import Ledger, atomic, json_save, report


class Tee:
    def __init__(self, stream, log):
        self.stream, self.log = stream, log

    def write(self, text):
        self.log.write(text)
        self.log.flush()
        return self.stream.write(text)

    def flush(self):
        self.log.flush()
        self.stream.flush()

    def __getattr__(self, name):
        return getattr(self.stream, name)


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()[:16]


def versions():
    parent = HERE.parent
    files = [parent/name for name in (
        "gardner_clearcode3promax.py", "godard_nco_lagrange.py", "fiber_clock_system_adapter.py",
        "run_nco_lagrange_system_metrics.py", "post_dsp_concat_fast.py", "excess_noise_policy.py",
        "rxdsp_variants/rxdsp_overlapFFT_godard_nco_lagrange_system.py",
        "rxdsp_variants/rxdsp_overlapFFT_godard_ppm_noise_compare.py")]
    files.append(ROOT / "tr_algorithm_tests/system_tests/run_first_order_system_metrics.py")
    hashes = {str(f.relative_to(ROOT)): hashlib.sha256(f.read_bytes()).hexdigest() for f in files}
    frontend_version = digest(hashes)[:10]
    for f in sorted(HERE.glob("*.py")):
        hashes[str(f.relative_to(ROOT))] = hashlib.sha256(f.read_bytes()).hexdigest()
    return hashes, frontend_version


def case(src, tag, off, path, a):
    method, detector, mode, width = path
    n = src.blocks*B
    row = dict(test=a.test, group=src.group, record=f"sp{src.record}" if src.record else "sim",
               blocks=src.blocks, symbols=n, duration_ms=n/5e5, seed=src.seed,
               sim_snr_db=src.snr if not src.record else "", profile=tag,
               injected=off.nonzero(), injected_phase_ui=off.phase, injected_ppm=off.ppm, injected_step_ppm=off.step,
               anchor="midpoint" if off.centered else "start",
               injected_first_ppm=off.ppm-off.step, injected_second_ppm=off.ppm+off.step,
               injected_end_minus_start_ui=off.ppm*(n-1)*1e-6,
               signed_rms_ui=(round(off.ppm*1e-6*np.sqrt((n*n-1)/12), 12) if off.centered else off.phase)
               if a.test=="sensitivity" else "",
               method=method, detector=detector, window=mode, width=width,
               window_start=window(mode,width)[0] if width else "",
               staged_path=a.staged_path if method.startswith("staged") else "",
               calibration_id=102 if a.pe else "", pe_requested=a.pe)
    row["case_id"] = digest(row)
    row.update(source="", timing_success=False, dsp_success=False, pe_success=False,
               skr_success=False, stage="input", error="", alice_signature="")
    return row


def trace_csv(folder, row, tr, off, fixed):
    n = len(tr.read)
    values = dict(block=np.arange(n), time_symbols=np.arange(n)*B, read_ui=tr.read,
                  ted_output=tr.ted)
    if tr.oracle is None:
        values["nco_rate_ppm"] = tr.rate*1e6
    if tr.scan is not None:
        values["first_pass_read_ui"] = tr.scan
    if row["group"] != "sp1_native_sfo":
        ref = fixed + off.at(values["time_symbols"]+fixed, n*B)
        values.update(target_ui=ref, residual_ui=ref-tr.read)
    target = folder/"traces"/(row["record"]+"_"+row["case_id"]+".csv.gz")
    target.parent.mkdir(exist_ok=True)
    atomic(target, lambda file: pd.DataFrame(values).to_csv(file, index=False, compression="gzip"))
    row["trace"] = str(target.relative_to(folder))


def one(row, src, off, a, folder, bundle, signals, fixed, preprobe):
    x = signals[0]
    row.update(source=bundle["source"], stage="timing", pre_probe_ppm=preprobe,
               reference_phase_ui=fixed, n_input_samples=len(x))
    if row["detector"] == "reference":
        tr = baseline(row["method"], x, fixed, off)
    else:
        tr = recover(x, row["method"], row["detector"], row["window"], row["width"], a)
    row.update(describe(tr, src.group, off, fixed, a))
    if row["method"] == "phase_only":
        row.pop("frequency_error_ppm", None)
        row["estimated_ppm"] = ""
    if "residual_ui_rms" in row:
        row["residual_ps_rms"] = row["residual_ui_rms"]*UI_PS
    if a.trace:
        trace_csv(folder, row, tr, off, fixed)
    row["stage"] = "correction"
    y = apply_trace(x, tr)
    if not np.isfinite(y).all():
        raise FloatingPointError("Non-finite corrected waveform")
    # Use the same open-loop data-region probe for all methods, including sp1.
    _, post, _ = phase_probe(y[len(y)//2:])
    row.update(timing_success=True, post_probe_ppm=post,
               post_probe_abs_ppm=abs(post))
    if a.pe:
        corrected = [y] + [apply_trace(s, tr) for s in signals[1:]]
        evaluate(bundle, corrected, row)
    else:
        row["dsp_success"] = True
    row["stage"] = "done"


def pending_rows(src, tag, off, paths, a, ledger):
    for path in paths:
        row = case(src, tag, off, path, a)
        if not ledger.skip(row["case_id"], a.retry):
            yield row


def broken(ledger, rows, stage, exc):
    traceback.print_exc()
    for r in rows:
        r.update(stage=stage, error=repr(exc))
        ledger.save(r)


def run_input(a, folder, tasks, src, ledger, ver, total):
    pending = []
    for _, tag, off, paths in tasks:
        rows = list(pending_rows(src, tag, off, paths, a, ledger))
        if rows:
            pending.append((off, rows))
    if not pending:
        return
    print(f"\nLoading {src} ({src.group})", flush=True)
    try:
        bundle = load_record(src.record, src.blocks, a.pe or max(a.blocks)*S > 1200000,
                             src.snr, src.seed, ver)
        clean = bundle["x"]
        if not np.isfinite(clean).all() or np.var(clean) <= 0:
            raise ValueError("Invalid input waveform")
        if src.record:
            # sp2 has zero native frequency offset but can have a static phase.
            ref = clean[:128*S] if src.group == "sp1_native_sfo" else clean
            fixed = phase_probe(ref)[0]
        else:
            fixed = 0.
    except Exception as exc:
        broken(ledger, (r for _, rows in pending for r in rows), "input", exc)
        return
    names = ("x", "y", "shot", "electronic") if a.pe else ("x",)
    for off, rows in pending:
        try:
            signals = tuple(off.inject(bundle[name], src.group) for name in names)
            preprobe = phase_probe(signals[0][len(signals[0])//2:])[1]
        except Exception as exc:
            broken(ledger, rows, "injection", exc)
            continue
        for r in rows:
            head = (f"{r['record']} {r['method']} {r['detector']} {r['window']} W={r['width']} "
                    f"phase={off.phase:g} ppm={off.ppm:g} step={off.step:g}")
            print(f"  {head}", flush=True)
            t0 = time.perf_counter()
            try:
                one(r, src, off, a, folder, bundle, signals, fixed, preprobe)
            except Exception as exc:
                r["error"] = repr(exc)
                traceback.print_exc()
            r["elapsed_s"] = time.perf_counter()-t0
            ledger.save(r)
            print(f"  [{len(ledger.rows)}/{total}] {r['stage']} {r['elapsed_s']:.1f}s "
                  f"rate={r.get('estimated_ppm','-')} K={r.get('skr_bit_per_symbol','-')}",
                  flush=True)
        del signals


def main():
    a = options()
    if Path.cwd().resolve() != ROOT.resolve():
        raise RuntimeError("Start in the CV-QKD root or use run.cmd")
    jobs = list(plan(a))
    total = sum(len(paths) for _, _, _, paths in jobs)
    hashes, frontend_ver = versions()
    cfg = {k:v for k,v in vars(a).items() if k not in ("dry_run","retry","summary_only")}
    signature = digest([cfg, hashes])
    label = a.test + ("_pe" if a.pe else "_timing")
    folder = ROOT/"final/results/timing_1219"/label/signature
    print(f"{label}: {total} cases, {len(a.ids) if a.test!='sim' else 0} acquisition(s).")
    print(f"Blocks={a.blocks}  windows={a.windows}  staged={a.staged_path}  PE={a.pe}")
    print(f"Output: {folder}")
    if a.dry_run:
        print(json.dumps(cfg, indent=2))
        return 0
    if a.summary_only and not (folder/"timing_runs.csv").is_file():
        raise FileNotFoundError(f"No saved results for these arguments: {folder}")
    folder.mkdir(parents=True, exist_ok=True)
    logs = ROOT/"final/logs/timing_1219"
    logs.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = logs/f"{label}_{signature}_{stamp}.log"
    print("Log:", log_path)
    old_out, old_err = sys.stdout, sys.stderr
    with log_path.open("a", encoding="utf-8") as log:
        try:
            sys.stdout, sys.stderr = Tee(old_out, log), Tee(old_err, log)
            print("Command:", sys.argv)
            print(f"Plan: {total} cases. Output: {folder}")
            meta = folder/"test_metadata.json"
            if not meta.is_file():
                json_save(meta, dict(
                    created=stamp, cfg=cfg, source_versions=hashes, cases=total,
                    python=sys.version, numpy=np.__version__, pandas=pd.__version__,
                    calibration=102 if a.pe else None, input_type="complex 2 sps",
                    symbol_rate=500000000, roll_off=RO, block_symbols=B,
                    groups={"sp101-120":"natural SFO, unknown absolute value, no injection",
                            "sp201-220":"zero SFO, estimated constant phase",
                            "sim":"pure Gaussian RRC, sample-power SNR, no optical data"},
                    any_artificial_offsets=any(off.nonzero() for _,_,off,_ in jobs),
                    injection="33-tap Kaiser sinc inverse time warp before recovery on all channels",
                    Gardner="gardner_clearcode3promax, negative TED for read-ahead convention",
                    Godard="angle(mean over 32 blocks of mean(conj(upper)*lower)))/(2*pi)",
                    control="256 UI updates. Identical detector-independent P/PI parameters. "
                            "Absolute NCO read indices with 4-point Lagrange. No extra AGC or gain.",
                    staged="P trajectory slope after 25% or PI mean rate in last half, then new P loop. "
                           "matched = composed Lagrange, fft = cubic spline + FFT phase.",
                    joint="PI velocity and proportional phase update with 4-point Lagrange",
                    phase_reference="Estimated on clean sp2 or initial sp1 for fixed baseline only. "
                                    "No truth provided to loops.",
                    metrics="Last half, except when noted. Capture = consecutive in-band run "
                            "and at least 95% of tail in band. Diagnostic, not a specification. "
                            "post_probe_ppm is a noisy open-loop diagnostic, not absolute truth.",
                    pe="Common FFT, MIMO and PSCR, extra 8 edge blocks excluded per side. "
                       "Pair only identical retained Alice symbol streams. Raw xi, xi>=0 for SKR. "
                       "Asymptotic point estimates only, no finite-size bound.",
                    limitations="Offline controlled implementation. Same gains do not imply equal "
                                "bandwidth. Repeated injections are paired, not independent trials."))
            ledger = Ledger(folder)
            if not a.summary_only:
                try:
                    for src, tasks in groupby(jobs, key=lambda job: job[0]):
                        run_input(a, folder, tasks, src, ledger, frontend_ver, total)
                except KeyboardInterrupt:
                    print("\nStopped. Completed rows are saved. Repeat the same command to resume.")
                    return 130
            if not ledger.rows:
                raise RuntimeError("No stored cases")
            fails = report(folder, a)
            if len(ledger.rows) < total:
                print(f"Partial results: {len(ledger.rows)}/{total} saved.")
            if fails:
                print("See stage/error in timing_runs.csv. Repeat with --retry to retry failures.")
            return int(fails > 0)
        finally:
            sys.stdout, sys.stderr = old_out, old_err


if __name__ == "__main__":
    raise SystemExit(main())
