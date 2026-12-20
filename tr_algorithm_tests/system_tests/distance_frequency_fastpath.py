"""Estimator-equivalent frequency-only path for the distance comparison.

This module is a test adapter, not a new timing-recovery algorithm. It calls
the saved receiver's original filters, synchronization, fractional delay and
detector classes, with the same constants and sample/block counts as
``dual_dsp_bob_shared_clock_unshared_lo_sig_modified``.

Only computations that do not feed the frequency estimate are omitted:
* X pilot-tone output, Y quantum branch and noise-calibration branches;
* diagnostic Gardner tracking in the Godard receiver (its result is unused);
* Godard's zero-weight Y input (the original weights are exactly [1, 0]);
* corrected time-domain output and the post-TR symbol-extraction FFT loop;
* debug plots.

The original Godard overlap buffer retains the uncorrected previous input
half. Its IFFT write-back modifies an already-consumed interval, never the
buffer or a future TR input, so it cannot affect the next detector call.
Full-record pilot frequency search and all three required full-record FIR
filters are retained. In particular, ZC filtering is not truncated before
the original first-10-million-samples selection.

Native Godard gains, lock gates, 36000-block frequency commits and Gardner
frequency fitting are unchanged. The caller must still redirect Godard's
hardcoded diagnostic log and handle the outer resampling/convergence loop.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np

# The existing shared settings module imports its local noise-policy helper.
_SYSTEM_TEST_DIR = Path(__file__).resolve().parent
if str(_SYSTEM_TEST_DIR) not in sys.path:
    sys.path.insert(0, str(_SYSTEM_TEST_DIR))

import run_first_order_system_metrics as common


def _scalar(value: Any) -> float:
    return float(np.asarray(value).item())


def frequency_frontend(receiver, data: np.ndarray, pilot: np.ndarray):
    """Return exactly the X samples that feed either saved timing detector."""
    adc_rate = common.ADC_RATE
    symbol_rate = common.SYMBOL_RATE
    f_pilot_center = receiver.find_center_freq(
        pilot, adc_rate, 1.7e9, 2.1e9, common.EXCL, PQ=True
    )

    # Run ZC first so its full filtered record is released before X/pilot FIRs.
    # These filters have no shared state, so order does not change samples.
    zc_filtered = receiver.downfreq(
        data, adc_rate, f_pilot_center - 1.7e9, 0, common.FIR_SIZE, 0.3e9
    )
    zc_search = np.concatenate((np.zeros(200000), zc_filtered[: int(1e7)]))
    del zc_filtered
    zc_rate = common.ZC_RATE if common.ZC_RATE != 0 else common.DAC_RATE
    begin_zc, end_zc = receiver.synchronisation_zc(
        zc_search, common.ZC_ROOT, common.ZC_LENGTH, resample=adc_rate / zc_rate
    )
    del zc_search
    num_up = int(
        common.DATA_NUM_SYMBOLS * common.ITERATIONS
        + common.TRAIN_NUM_SYMBOLS * common.ITERATIONS
    ) * (adc_rate / symbol_rate)
    begin_data = int(end_zc)
    end_data = int(begin_data + num_up)

    x_filtered = receiver.downfreq(
        data,
        adc_rate,
        f_pilot_center,
        int(common.FREQUENCY_SHIFT),
        common.FIR_SIZE,
        symbol_rate * (1 + common.ROLL_OFF) * 1,
    )[begin_data:end_data].copy()
    pilot_filtered = receiver.downfreq_pilot(
        pilot,
        adc_rate,
        f_pilot_center,
        0,
        common.FIR_SIZE,
        common.PTONE_FILTERING_CUTOFF,
    )[begin_data:end_data].copy()

    # Preserve the original real-arithmetic order and conjugation convention.
    xi, xq = np.real(x_filtered), np.imag(x_filtered)
    pi, pq = np.real(pilot_filtered), np.imag(pilot_filtered)
    corrected_i = (xi * pi + xq * pq) / np.abs(pilot_filtered)
    corrected_q = (xi * pq - xq * pi) / np.abs(pilot_filtered)
    x = corrected_i - 1j * corrected_q
    return x, {
        "pilot_center_hz": float(f_pilot_center),
        "begin_zc": int(begin_zc),
        "begin_data": begin_data,
        "end_data": end_data,
        "timing_input_samples": int(len(x)),
        "frequency_fastpath": True,
    }


def run_gardner_frequency(receiver, x: np.ndarray) -> dict:
    """Use the saved current-Gardner loop and its original batch estimator."""
    estimator = receiver.TR_gardner_vfll(
        10, common.TRAIN_NUM_SYMBOLS, common.DATA_NUM_SYMBOLS
    )
    estimator.tr_2nd_en = 1
    train_sig, _ = estimator.separate_train_quantum(x)
    blk_samps = common.TRAIN_NUM_SYMBOLS * 10
    n_blocks = len(train_sig) // blk_samps
    tao_log = np.zeros(n_blocks)
    ted_log = np.zeros(n_blocks)
    lock_block = None
    for blk in range(n_blocks):
        block = train_sig[blk * blk_samps : (blk + 1) * blk_samps]
        current_delay = _scalar(estimator.tr_phi_acc)
        block = receiver.frac_delay(block, current_delay)
        tao, ted = estimator.run(block, block_index=blk)
        tao_log[blk] = _scalar(tao)
        ted_log[blk] = float(ted)
        if lock_block is None and estimator.ted_lck_ind == 1:
            lock_block = blk

    if lock_block is None:
        raise RuntimeError("Gardner did not lock; frequency estimation is unavailable")
    delta_f = float(estimator.finalize_frequency_estimate())
    tao_compensation = float(np.median(tao_log[lock_block:]))
    return {
        "delta_f": delta_f,
        "delta_f_ppm": delta_f * 1e6,
        "lock_block": int(lock_block),
        "fit_points": int(estimator.freq_fit_points),
        "fit_rms_samples": float(estimator.freq_fit_rms_samples),
        "tao_compensation_samples": tao_compensation,
        "fixed_tem_tao_samples": -tao_compensation,
        "tao_log": tao_log,
        "ted_log": ted_log,
        "phase_start_samples": float(tao_log[lock_block]),
        "phase_end_samples": float(tao_log[-1]),
        "tr_blocks": int(n_blocks),
    }


def run_godard_frequency(receiver, x: np.ndarray) -> dict:
    """Run the original native Godard equations on the nonzero-weight input."""
    downsample0 = int(common.ADC_RATE / common.SYMBOL_RATE)
    tr_size = 512 * 8 * 10 // (2 * 2 * 2 * 2 * 2)
    pldtr = tr_size // 2
    tr_blocks = len(x) // pldtr
    fft_buffer = np.zeros(tr_size, dtype=complex)
    fbrt = receiver.fbrt0(tr_size)
    estimator = receiver.TR_godard(tr_size, downsample0)
    estimator.tr_2nd_en = 1
    tao = 0
    tao_log = np.zeros(tr_blocks)
    ted_log = np.zeros(tr_blocks)
    lock_log = np.zeros(tr_blocks, dtype=int)
    native_commits = 0
    first_imag_lock = None
    first_pll_lock = None

    for blk in range(tr_blocks):
        start = blk * pldtr
        fft_buffer = np.hstack((fft_buffer[pldtr:], x[start : start + pldtr]))
        spectrum = receiver.fft(fft_buffer) / np.sqrt(tr_size)
        # Retain the original test offset of negative zero and delay order.
        spectrum = fbrt.frac_delay_comp_rx(spectrum, -0)
        compensated = fbrt.frac_delay_comp_rx(spectrum, tao)
        signal_tr = 1.0 * compensated
        committed = bool(estimator.ii == 36000 and estimator.imag_flag == 1)
        tao, _ted_real, ted_imag, _ted_imag_ui = estimator.run(signal_tr, 0, 0)
        native_commits += int(committed)
        tao_log[blk] = _scalar(tao)
        ted_log[blk] = _scalar(ted_imag)
        lock_log[blk] = int(_scalar(estimator.ted_lck_ind_latch))
        if first_pll_lock is None and lock_log[blk] == 1:
            first_pll_lock = blk
        if first_imag_lock is None and estimator.imag_2nd_lck_latch == 1:
            first_imag_lock = blk

    delta_f = _scalar(estimator.freq_loop_acc0)
    return {
        "delta_f": delta_f,
        "delta_f_ppm": delta_f * 1e6,
        "native_commit_count": native_commits,
        "pll_locked": bool(_scalar(estimator.ted_lck_ind_latch)),
        "imag_locked": bool(_scalar(estimator.imag_2nd_lck_latch)),
        "calls_since_native_commit": int(estimator.ii),
        "lock_block": first_pll_lock,
        "imag_lock_block": first_imag_lock,
        "tr_blocks": int(tr_blocks),
        "tao_log": tao_log,
        "ted_log": ted_log,
        "lock_log": lock_log,
    }


def run_fast_frequency(receiver, shared: dict, data: np.ndarray, pilot: np.ndarray, algorithm: str) -> dict:
    """Drop-in frequency-pass adapter; shared symbols do not enter either TED."""
    if algorithm not in {"old_gardner", "godard"}:
        raise ValueError(f"Unsupported fast frequency algorithm: {algorithm}")
    if common.SCHEMA != receiver.SINGLE_POLARISATION_RF_HETERODYNE:
        raise ValueError("This fast path only supports the saved RF heterodyne schema")
    x, frontend_diagnostics = frequency_frontend(receiver, data, pilot)
    if algorithm == "old_gardner":
        diagnostics = run_gardner_frequency(receiver, x)
    else:
        diagnostics = run_godard_frequency(receiver, x)
    diagnostics.update(frontend_diagnostics)
    return diagnostics
