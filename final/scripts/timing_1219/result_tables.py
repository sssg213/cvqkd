"""Incremental, resumable row storage and within-record comparisons."""
from __future__ import annotations

import csv
import json
import os
from pathlib import Path
import numpy as np
import pandas as pd

CONFIG = ["group", "blocks", "sim_snr_db", "profile", "injected_phase_ui", "injected_ppm", "injected_step_ppm",
          "method", "detector", "window", "width"]
TIMING = ["estimated_ppm", "applied_slope_ppm", "post_probe_ppm", "frequency_error_ppm",
          "residual_ppm", "residual_ui_rms", "residual_ps_rms", "trajectory_jitter_ui",
          "trajectory_jitter_ps", "capture_us", "capture_symbols", "captured",
          "branch_changes", "tail_branch", "tail_in_band", "step_peak_error_ui",
          "pre_step_ppm", "post_step_ppm", "post_probe_abs_ppm"]
PE = ["transmittance", "excess_noise_snu", "snr_db", "valid_symbols", "retention"]
KEY = ["skr_bit_per_symbol"]
METRICS = TIMING + PE + KEY


def as_bool(value):
    return str(value).lower() in ("true", "1", "1.0")


def atomic(path, write):
    tmp = path.with_suffix(path.suffix + ".tmp")
    write(tmp)
    try:
        os.replace(tmp, path)
    except PermissionError as exc:
        raise PermissionError(f"Close the spreadsheet {path}. Pending work is in {tmp}") from exc


def json_save(path, data):
    atomic(path, lambda dst: dst.write_text(json.dumps(data, indent=2, ensure_ascii=False,
                                                       default=str), encoding="utf-8"))


class Ledger:
    """One current entry per case. An interrupted replacement leaves the old CSV intact."""
    def __init__(self, folder):
        self.path = folder/"timing_runs.csv"
        self.rows = {}
        self.columns = {}
        if self.path.exists():
            with self.path.open(encoding="utf-8-sig", newline="") as fp:
                for row in csv.DictReader(fp):
                    self.rows[row["case_id"]] = row
                    self.columns.update(dict.fromkeys(row))

    def skip(self, key, retry):
        r = self.rows.get(key)
        return bool(r and (r["stage"] == "done" or not retry))

    def save(self, row):
        self.rows[row["case_id"]] = row
        self.columns.update(dict.fromkeys(row))

        def dump(path):
            with path.open("w", encoding="utf-8-sig", newline="") as fp:
                w = csv.DictWriter(fp, fieldnames=list(self.columns))
                w.writeheader()
                w.writerows(self.rows.values())
                fp.flush()
                os.fsync(fp.fileno())
        atomic(self.path, dump)


def export(frame, dest):
    atomic(dest, lambda path: frame.to_csv(path, index=False, encoding="utf-8-sig"))


def clean_table(folder):
    frame = pd.read_csv(folder/"timing_runs.csv", encoding="utf-8-sig", low_memory=False,
                        keep_default_na=False)
    for name in ("timing_success", "dsp_success", "pe_success", "skr_success"):
        frame[name] = frame[name].map(as_bool)
    for name in METRICS:
        if name not in frame:
            frame[name] = np.nan
        flag = "timing_success" if name in TIMING else "pe_success" if name in PE else "skr_success"
        frame[name] = pd.to_numeric(frame[name], errors="coerce").where(frame[flag])
    return frame


def summarize(frame, folder):
    stats = []
    for names, part in frame.groupby(CONFIG, sort=False, dropna=False):
        d = dict(zip(CONFIG, names))
        d.update(cases=len(part), completed=int((part.stage == "done").sum()),
                 failed=int((part.stage != "done").sum()),
                 timing_ok=int(part.timing_success.sum()), dsp_ok=int(part.dsp_success.sum()),
                 pe_ok=int(part.pe_success.sum()), skr_ok=int(part.skr_success.sum()),
                 capture_yes=int((part.captured == 1).sum()), capture_n=int(part.captured.count()))
        for key in METRICS:
            nums = part[key].dropna()
            if not len(nums):
                continue
            d[key+"_mean"] = nums.mean()
            d[key+"_sd"] = nums.std(ddof=1)
            if key == "capture_us":
                d["capture_us_median"] = nums.median()
                d["capture_us_p95"] = nums.quantile(.95)
            if key == "frequency_error_ppm":
                d["frequency_rmse_ppm"] = float(np.sqrt(np.mean(nums**2)))
        stats.append(d)
    export(pd.DataFrame(stats), folder/"timing_summary.csv")


def comparisons(frame, folder):
    # Include the source in the matching key. A sp1 observation cannot pair with sp2.
    idx = ["record", "seed", "source"] + CONFIG
    rows = frame.to_dict("records")
    by_key = {tuple(r[c] for c in idx): r for r in rows}
    out = []
    for a in rows:
        def add(label, **change):
            key = tuple(change.get(c, a[c]) for c in idx)
            b = by_key.get(key)
            if b is None or a["case_id"] == b["case_id"]:
                return
            same = (a["pe_success"] and b["pe_success"]
                    and a["alice_signature"] == b["alice_signature"]
                    and a["valid_symbols"] == b["valid_symbols"])
            d = {c: a[c] for c in idx}
            d.update(comparison=label, case_a=a["case_id"], case_b=b["case_id"],
                     shared_pe_symbols=bool(same), stage_a=a["stage"], stage_b=b["stage"])
            for m in METRICS:
                if m in TIMING or same:
                    d["delta_"+m] = a[m] - b[m]
            out.append(d)
        if a["detector"] == "Godard":
            add("Godard - Gardner", detector="Gardner")
        if a["method"] == "joint":
            for m in ("staged_slope", "staged_second"):
                add("joint - " + m, method=m)
        if a["method"] in ("joint", "staged_slope", "staged_second"):
            add(a["method"]+" - phase_only", method="phase_only")
        if a["method"] == "staged_second":
            add("staged_second - staged_slope", method="staged_slope")
        if a["window"] == "data":
            add("data - mixed", window="mixed")
        if a["window"] in ("data", "mixed"):
            add(a["window"]+" - full", window="full", width=256)
        if a["detector"] != "reference":
            for ref in ("fixed", "known", "variance"):
                add("recovered - "+ref, method=ref, detector="reference", window="none", width=0)
        if a["method"] == "fixed":
            add("fixed - known", method="known")
        if a["injected"] in (True, "True", "true", 1):
            profile = "constant" if a["test"] == "sensitivity" else "original"
            add("injected - original", profile=profile, injected_phase_ui=0., injected_ppm=0., injected_step_ppm=0.)
        if a["injected_step_ppm"] != 0:
            add("step - steady", profile="constant_rate" if a["injected_ppm"] else
                "constant_phase" if a["injected_phase_ui"] else "original", injected_step_ppm=0.)
        if a["profile"] == "linear":
            target = float(a["signed_rms_ui"])
            add("linear - constant at equal RMS", profile="constant", injected_phase_ui=target, injected_ppm=0.)
    export(pd.DataFrame(out) if out else pd.DataFrame(columns=["comparison","case_a","case_b"]),
           folder/"paired_algorithm_comparison.csv")


def plot(frame, folder, a):
    """One diagnostic figure. All scanned values remain in the CSV tables."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    good = frame[frame.timing_success].copy()
    if good.empty:
        return
    if a.test == "sensitivity":
        good = good[good.method == "fixed"]
        x, xl = "signed_rms_ui", "Signed timing RMS (UI)"
    elif a.test == "sim":
        x, xl = "sim_snr_db", "Input sample SNR (dB)"
    elif a.test == "frequency":
        x, xl = "injected_ppm", "Injected frequency difference (ppm)"
    elif a.test == "phase":
        x, xl = "injected_phase_ui", "Injected phase (UI)"
    elif a.test == "dynamic":
        x, xl = "injected_step_ppm", "Half of the frequency step (ppm)"
    else:
        x, xl = "record", "Acquisition ID"
    if a.test != "sensitivity":
        loops = good[good.detector != "reference"]
        if not loops.empty:
            good = loops
    if good.empty:
        return
    # Isolation of an explicit slice prevents pooling SNRs, widths or offsets.
    keep = ["blocks", "window", "width", "injected_phase_ui", "injected_ppm", "injected_step_ppm"]
    if a.test == "sensitivity":
        keep = ["blocks"]
    if x in keep:
        keep.remove(x)
    for k in keep:
        good = good[good[k] == good.iloc[0][k]]
    if a.test == "sensitivity":
        curves = good.groupby("profile", sort=False)
    else:
        curves = good.groupby(["method","detector"], sort=False)
    if a.pe and good.pe_success.any():
        panels = [("transmittance", "Transmittance"), ("excess_noise_snu", "Excess noise (SNU)"),
                  ("skr_bit_per_symbol", "Asymptotic SKR (bit/symbol)")]
    elif a.test in ("observe", "system"):
        panels = [("estimated_ppm", "Estimated rate (ppm)"),
                  ("trajectory_jitter_ps", "Detrended jitter (ps)")]
    else:
        panels = [("residual_ps_rms", "Residual RMS (ps)"), ("captured", "Capture fraction")]
    fig, axes = plt.subplots(len(panels), 1, figsize=(9, 2.7*len(panels)+1), sharex=True)
    for name, sub in curves:
        name = name if isinstance(name, str) else " / ".join(name)
        clr = ("#1565ac" if "Gardner" in name or name=="constant" else
               "#d96908" if "Godard" in name or name=="linear" else "black")
        style = "--" if "staged_slope" in name else ":" if "staged_second" in name else "-"
        if "phase_only" in name:
            style = "-."
        for ax, (y, yl) in zip(axes, panels):
            # Do not draw a connecting segment between the sp1 and sp2 groups.
            for j, (_, g) in enumerate(sub.groupby("group")):
                avg = g.groupby(x)[y].mean().sort_index()
                ax.plot(avg.index, avg.values, marker="o", ms=4, lw=1.3,
                        label=name if j == 0 else None, ls=style, color=clr)
            ax.set_ylabel(yl)
            ax.grid(alpha=.18)
    axes[-1].set_xlabel(xl)
    if x == "record":
        labs = sorted(good.record.unique())
        axes[-1].set_xticks(labs[::max(1,(len(labs)+9)//10)])
        axes[-1].tick_params(axis="x", labelsize=8, rotation=25)
    fig.suptitle(a.test+"  |  "+", ".join(f"{k}={good.iloc[0][k]}" for k in keep), fontsize=10)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center",
               bbox_to_anchor=(.5,.955), ncol=2, fontsize=8, frameon=False)
    fig.tight_layout(rect=(0,0,1,.85))
    for suffix in ("png", "pdf"):
        fig.savefig(folder/("diagnostic."+suffix), dpi=320, bbox_inches="tight")
    plt.close(fig)


def report(folder, a):
    frame = clean_table(folder)
    summarize(frame, folder)
    comparisons(frame, folder)
    plot(frame, folder, a)
    fails = int((frame.stage != "done").sum())
    print(f"Saved {len(frame)} cases, {fails} failed. Output: {folder}", flush=True)
    return fails
