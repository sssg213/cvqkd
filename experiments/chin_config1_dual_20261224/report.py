"""Scoring is downstream of all estimators. Times and errors are in transmitter UI."""
from __future__ import annotations

import csv
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

from link import BLOCK, TRAIN, RS, HALF, NUI
from payload import FIRST, STOP
from recovery import OUT_DELAY

PS = 1e12/RS


def write_json(path, payload):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, allow_nan=False,
                              indent=2, default=str), encoding="utf-8")
    tmp.replace(path)


def write_table(path: Path, rows):
    if not rows:
        return
    fields = list(dict.fromkeys(k for row in rows for k in row))
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def score(ppm, phase_ui, step, phases):
    """Actual sampling instant after frequency correction and the applied phase shift.

    A receiver command p (UI) reads raw position step*(k+p) in nominal UI.
    The simulated ADC sampled that position at step*(k+p)/(1+ppm*1e-6)-phase_ui.
    No per-trial zeroing, phase fitting, wrapping or discarded large errors.
    """
    scale = step/(1 + ppm*1e-6)
    if not np.isfinite(step) or not np.isfinite(phases).all():
        raise ValueError("Non-finite sampling command")
    first, stop = FIRST, STOP
    if len(phases)*HALF-OUT_DELAY < stop*BLOCK:
        raise ValueError("Too few outputs to score all common Gaussian symbol positions")
    moments = np.zeros(2)
    count = outside = 0
    peak = 0.
    for start in range(first, stop, 128):
        k = (np.arange(start, min(start+128, stop))[:, None]*BLOCK
             + np.arange(TRAIN, BLOCK)).ravel()
        err = k*(scale-1) + phases[(k+OUT_DELAY)//HALF]*scale - phase_ui
        count += err.size
        moments += np.sum(err), np.sum(err*err)
        peak = max(peak, float(np.max(np.abs(err))))
        outside += int(np.count_nonzero(np.abs(err) >= .5))
    if count != (stop-first)*(BLOCK-TRAIN) or not count:
        raise RuntimeError("Inconsistent evaluation window")
    bias, mse = moments/count
    estimated = (step-1)*1e6
    rms = math.sqrt(mse)
    return dict(estimated_ppm=estimated, error_ppm=estimated-ppm,
                residual_rate_ppm=(scale-1)*1e6, rate_only_drift_ui=NUI*(scale-1),
                phase_bias_ui=bias, phase_rmse_ui=rms, phase_rmse_ps=rms*PS,
                phase_std_ps=math.sqrt(max(0.,mse-bias*bias))*PS,
                max_abs_ui=peak, outside_half_ui=outside, scored_symbols=count,
                last_applied_ui=phases[-1])


def save_trace(folder, name, phases, diag, stats, ppm, phase):
    """One record per 128 UI output block plus native frequency-loop traces."""
    k = np.arange(len(phases))*HALF-OUT_DELAY
    scale = stats["step"] / (1+ppm*1e-6)
    err = k*(scale-1) + phases*scale - phase
    np.savez_compressed(folder/(name+".npz"), block_start_ui=k, applied_ui=phases,
                        residual_at_block_start_ui=err, **diag)


PE_FIELDS = [p+"_"+field for p in ("X","Y") for field in
             ("snr_db", "shot_variance", "vel_snu", "transmission", "excess_alice_snu",
              "excess_bob_snu", "skr_bit_per_gaussian")]


def summarize(rows):
    grouped = defaultdict(list)
    for row in rows:
        grouped[(row["true_ppm"], row["injected_phase_ui"], row["method"], row["power"])].append(row)
    output = []
    for (ppm, phase, method, power), cases in grouped.items():
        valid = [r for r in cases if "phase_rmse_ui" in r]
        pe = [r for r in cases if r["status"] != "failed"]
        s = dict(method=method, power=power, true_ppm=ppm, injected_phase_ui=phase,
                 trials=len(cases), timing_results=len(valid), system_results=len(pe),
                 failed=len(cases)-len(pe), lock_warnings=sum(bool(r.get("lock_warning")) for r in cases),
                 trials_outside_half_ui=sum(r["outside_half_ui"] > 0 for r in valid))
        if valid:
            fe = np.array([r["error_ppm"] for r in valid])
            rms = np.array([r["phase_rmse_ui"] for r in valid])
            s.update(freq_bias_ppm=fe.mean(), freq_rmse_ppm=np.sqrt(np.mean(fe**2)),
                     phase_bias_ui=np.mean([r["phase_bias_ui"] for r in valid]),
                     phase_rmse_ui=np.sqrt(np.mean(rms**2)),
                     phase_rmse_ps=PS*np.sqrt(np.mean(rms**2)))
        for field in PE_FIELDS:
            available = [r[field] for r in pe if r.get(field) is not None]
            if "skr_" in field:
                s[field+"_n"] = len(available)
            if available:
                s[field+"_mean"] = np.mean(available)
        output.append(s)
    return output


def stability(rows):
    wanted = ("seed", "case_index", "method", "true_ppm", "injected_phase_ui", "status",
              "probe_blocks", "scan_blocks", "mode2_updates", "tail_blocks", "tail_updates",
              "half_frame_ppm", "three_quarter_ppm", "estimated_ppm", "error_ppm",
              "residual_rate_ppm", "rate_only_drift_ui",
              "tail_std_ppm", "tail_drift_ppm", "tail_span_ppm", "clipped_updates",
              "scan_locked_fraction", "rx_blocks", "replay_locked_fraction",
              "phase_loop_frequency_updates", "rx_step", "enu_step", "senu_step",
              "phase_rmse_ui", "outside_half_ui")
    return [{k:r.get(k) for k in wanted} for r in rows if r["method"] != "Chin_FDM"]


def paired(rows):
    """Exactly one pair per seed and condition. No substitution for missing measurements."""
    groups = defaultdict(dict)
    for r in rows:
        key = (r["seed"], r["case_index"], r["true_ppm"], r["injected_phase_ui"])
        arm = (r["method"], r["power"])
        if arm in groups[key]:
            raise ValueError(f"Duplicate measurement {key}, {arm}")
        groups[key][arm] = r
    out = []
    for (seed, ci, ppm, phase), arms in groups.items():
        comparisons = []
        for det in ("Gardner", "Godard"):
            comparisons.append((("Mixed_"+det, "common"), ("Gaussian_"+det, "common")))
        for power in ("native", "matched"):
            for method, budget in arms:
                if budget == "common":
                    comparisons.append(((method, budget), ("Chin_FDM", power)))
        for a, b in comparisons:
            if a not in arms or b not in arms:
                continue
            x, y = arms[a], arms[b]
            common = ["reference_sha256", "ENU_sha256", "SENU_sha256"]
            if a[1] == b[1]:
                common.append("adc_sha256")
            if any(x[k] != y[k] for k in common):
                raise RuntimeError(f"Unpaired trial for {seed}, {ci}, {a}, {b}")
            r = dict(seed=seed, case_index=ci, true_ppm=ppm, injected_phase_ui=phase,
                     method_A=a[0], method_B=b[0], power=b[1], status_A=x["status"],
                     status_B=y["status"], pair_ok=all(
                         row["status"] == "ok" and row.get("outside_half_ui") == 0 for row in (x,y)))
            if all("phase_rmse_ui" in row for row in (x, y)):
                if x["scored_symbols"] != y["scored_symbols"]:
                    raise RuntimeError("Mismatched symbol counts")
                r["delta_abs_error_ppm"] = abs(x["error_ppm"]) - abs(y["error_ppm"])
                for field in ["phase_rmse_ui", "phase_rmse_ps"] + PE_FIELDS:
                    if x.get(field) is not None and y.get(field) is not None:
                        r["delta_"+field] = x[field] - y[field]
            out.append(r)
    return out
