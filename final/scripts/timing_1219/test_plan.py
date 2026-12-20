"""Define reproducible paired supplemental test conditions before reading data."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from itertools import product
import math
from timing_engine import B, Offset, get_group, window

ALL_RECORDS = list(range(101, 121)) + list(range(201, 221))
INJECT = ("phase", "frequency", "dynamic", "sensitivity")


def values(text, cast):
    return list(dict.fromkeys(cast(s.strip()) for s in text.split(",")))


def record_list(text):
    if text is None or text.lower() == "all":
        return ALL_RECORDS
    out = []
    for item in text.lower().replace("sp", "").split(","):
        start, sep, end = item.partition("-")
        a, b = int(start), int(end) if sep else int(start)
        if a > b or a < 101 or b > 220:
            raise ValueError(f"Invalid record range {item}")
        for i in range(a, b+1):
            get_group(i)
            out.append(i)
    return list(dict.fromkeys(out))


def options():
    p = argparse.ArgumentParser(description="Timing tests, all paths relative to the project root.")
    p.add_argument("test", choices=("observe", "system", "sim", *INJECT))
    p.add_argument("--ids", help="101-120,201-220 or 201 (one sp2 for injection)")
    p.add_argument("--blocks", help="one or more multiples of eight, e.g. 2560,5120,10240")
    p.add_argument("--windows", help="full,mixed,data")
    p.add_argument("--widths", help="even symbol counts between 32 and 208")
    p.add_argument("--phase", help="UI list, e.g. --phase=-0.4,0,0.4")
    p.add_argument("--ppm", help="mean ppm list, e.g. --ppm=-0.28,0,0.28")
    p.add_argument("--steps", help="half-change in ppm for dynamic")
    p.add_argument("--snrs", help="sim only, sample SNR dB")
    p.add_argument("--seeds", help="sim only, e.g. 1,2,3")
    p.add_argument("--pe", action="store_true", help="include full receiver, PE and asymptotic SKR")
    p.add_argument("--arch", choices=("both", "staged", "joint"), default="both")
    p.add_argument("--detector", choices=("both", "Gardner", "Godard"), default="both")
    p.add_argument("--estimator", choices=("slope", "second", "both"), default="slope")
    p.add_argument("--staged-path", choices=("matched", "fft"),
                   help="matched=common Lagrange, fft=spline + frequency-domain phase shift")
    p.add_argument("--kp", type=float, default=.025)
    p.add_argument("--ki", type=float, default=.00008)
    p.add_argument("--tol", type=float, default=.05)
    p.add_argument("--hold", type=int, default=64)
    p.add_argument("--variance", action="store_true", help="add fixed maximum-variance baseline")
    p.add_argument("--add-phase-only", action="store_true",
                   help="also run the first-order P loop without frequency recovery")
    p.add_argument("--with-loops", action="store_true", help="also run loops in sensitivity")
    p.add_argument("--trace", action="store_true", help="save per-block timing traces as CSV.GZ")
    p.add_argument("--dry-run", action="store_true", help="print plan only, no DSP or output writes")
    p.add_argument("--summary-only", action="store_true", help="rebuild tables/plots, no DSP")
    p.add_argument("--retry", action="store_true", help="retry failed cases too")
    a = p.parse_args()
    t = a.test
    a.average = 32
    a.pe = a.pe or t in ("system", "sensitivity")
    if t == "sim" and (a.pe or a.ids or a.windows or a.variance):
        p.error("sim uses only synthetic Gaussian samples, no --ids, --pe, --variance or --windows")
    if t != "sim" and (a.snrs or a.seeds):
        p.error("--snrs and --seeds are for sim")
    if t not in ("phase", "frequency", "dynamic", "sim", "sensitivity") and a.phase:
        p.error("Natural record tests do not accept --phase")
    if t not in ("frequency", "dynamic", "sim") and a.ppm:
        p.error("--ppm is only for frequency, dynamic or sim")
    if t != "dynamic" and a.steps:
        p.error("--steps is for dynamic")
    if t != "sensitivity" and a.with_loops:
        p.error("--with-loops only applies to sensitivity")
    if t == "sensitivity" and a.add_phase_only and not a.with_loops:
        p.error("Use --with-loops to add active recovery to sensitivity")
    if a.arch == "joint" and a.estimator != "slope":
        p.error("--estimator is only for staged")
    if a.summary_only and a.retry:
        p.error("--retry requires a normal run")
    try:
        if t == "sim":
            a.ids = [0]
        elif t in INJECT:
            a.ids = record_list(a.ids or "201")
            if len(a.ids) != 1 or get_group(a.ids[0]) != "sp2_zero_sfo":
                p.error("Injection requires ONE zero-SFO record sp201-sp220. sp1 is not allowed.")
        else:
            a.ids = record_list(a.ids)
        default_blocks = ("2560,5120,10240" if t == "frequency" else
                          "10240" if a.pe or t == "dynamic" else "2304")
        a.blocks = values(a.blocks or default_blocks, int)
        if any(n < 128 or n % 8 or n > 10240 for n in a.blocks):
            p.error("Use blocks in [128,10240] divisible by 8")
        if not (1 <= a.hold <= min(a.blocks) and 0 < a.tol < .5 and
                0 < a.kp < 1 and 0 < a.ki < 1):
            p.error("Check --hold, --tol, --kp or --ki")
        default_windows = "full,mixed,data" if t == "observe" else "full"
        a.windows = ["gaussian"] if t == "sim" else values(a.windows or default_windows, str)
        if t != "sim" and set(a.windows)-{"full", "mixed", "data"}:
            p.error("Windows are full,mixed,data")
        if a.widths and a.windows == ["full"]:
            p.error("full has fixed width 256. Use --windows mixed,data for --widths.")
        a.widths = values(a.widths or ("64,128" if t == "sim" else "128"), int)
        for w in a.widths:
            window("data", w)
        a.staged_path = a.staged_path or ("fft" if a.windows == ["full"] else "matched")
        if a.staged_path == "fft" and any(w in a.windows for w in ("mixed", "data")):
            p.error("For gated windows use --staged-path matched to prevent FFT leakage")
        phase_grid = {"phase": "0,-0.4,0.4,-0.49,0.49", "sim": "0,-0.4,0.4",
                      "sensitivity": "0,-0.05,0.05,-0.10,0.10,-0.15,0.15"}
        ppm_grid = {"frequency": "0,-0.14,0.14,-0.28,0.28", "dynamic": "0.28",
                    "sim": "0,-0.28,0.28"}
        a.phase = values(a.phase or phase_grid.get(t, "0"), float)
        a.ppm = values(a.ppm or ppm_grid.get(t, "0"), float)
        a.steps = values(a.steps or ("0,0.28,-0.28" if t == "dynamic" else "0"), float)
        a.snrs = values(a.snrs or ("-6,-3,0" if t == "sim" else "0"), float)
        a.seeds = values(a.seeds or ("1,2,3" if t == "sim" else "0"), int)
        if min(a.seeds) < 0 or not all(math.isfinite(z) for z in a.phase+a.ppm+a.steps+a.snrs):
            p.error("Invalid seed or nonfinite test parameter")
        if max(map(abs, a.phase)) > .5 or max(map(abs, a.ppm))+max(map(abs, a.steps)) > 100:
            p.error("This test bench covers phase within 0.5 UI and rate within 100 ppm")
    except ValueError as exc:
        p.error(str(exc))
    return a


@dataclass(frozen=True)
class Input:
    record: int
    blocks: int
    snr: float
    seed: int

    @property
    def group(self):
        return get_group(self.record) if self.record else "simulation"


def scenarios(a, src):
    if a.test == "sensitivity":
        # Exact discrete RMS over the nominal symbol times t=0,...,N-1.
        n = src.blocks*B
        for u in a.phase:
            yield "constant", Offset(u)
            if u:
                yield "linear", Offset(0., 1e6*u*math.sqrt(12/(n*n-1)), centered=True)
        return
    for ph, ppm, step in product(a.phase, a.ppm, a.steps):
        offset = Offset(ph, ppm, step)
        if src.group == "sp1_native_sfo" and offset.nonzero():
            raise ValueError("sp1 only accepts its original, natural timing offset")
        tag = ("step" if step else "constant_rate" if ppm else "constant_phase" if ph else "original")
        yield tag, offset


def paths(a, src, off):
    include_loops = a.test != "sensitivity" or a.with_loops
    if include_loops:
        paths_ = []
        if a.arch != "joint":
            if a.estimator in ("slope", "both"):
                paths_.append("staged_slope")
            if a.estimator in ("second", "both"):
                paths_.append("staged_second")
        if a.arch != "staged":
            paths_.append("joint")
        if a.add_phase_only:
            paths_.append("phase_only")
        dets = ["Gardner", "Godard"] if a.detector == "both" else [a.detector]
        for mode in a.windows:
            for w in ([B] if mode == "full" else a.widths):
                for m, d in product(paths_, dets):
                    yield m, d, mode, w
    if a.test in INJECT or a.test == "system" or (a.pe and a.test == "observe"):
        yield "fixed", "reference", "none", 0
        if off.nonzero() and src.group == "sp2_zero_sfo":
            yield "known", "reference", "none", 0
    if a.variance:
        yield "variance", "reference", "none", 0


def plan(a):
    for i, n, snr, seed in product(a.ids, a.blocks, a.snrs, a.seeds):
        src = Input(i, n, snr, seed)
        for tag, off in scenarios(a, src):
            yield src, tag, off, list(paths(a, src, off))
