"""Post-timing receiver copy; only array collection is optimized.

Source: rxdsp_variants/rxdsp_overlapFFT_godard_ppm_noise_compare.py,
finish_receiver_after_timing. Original files are not modified.
This module does not run the frontend or Godard timing recovery.
"""
from __future__ import annotations

from rxdsp_variants.rxdsp_overlapFFT_godard_ppm_noise_compare import (
    np, TDEQ, PSCR, complex_to_real, real_to_complex, process_2d_array_loop,
)


def finish_receiver_after_timing_fast(useful_symbol, useful_ele_symbolX,
                                 useful_shot_symbolX, symbol, train_sequence,
                                 data_num_symbols, train_num_symbols,
                                 stream_info, _freq_out=None, _stream_out=None):
    """Copied post-timing DSP with equivalent list-based output collection.

    MIMO, PSCR, normalization, frame selection, and final cropping are unchanged.
    Unused coefficient histories and unused training-output concatenations
    are omitted; all adaptive updates still run in their original order.
    """
    useful_Xsymbol = useful_symbol[0, :]
    useful_Ysymbol = useful_symbol[1, :]
    interval = data_num_symbols + train_num_symbols
    frames = min(len(useful_Xsymbol) // interval,
                 len(useful_Ysymbol) // interval,
                 len(useful_ele_symbolX) // interval,
                 len(useful_shot_symbolX) // interval,
                 len(symbol) // data_num_symbols,
                 len(train_sequence) // train_num_symbols)
    if frames < 1:
        raise RuntimeError("No complete frame shared by received and transmitted data")
    useful_Xsymbol = useful_Xsymbol[:frames * interval]
    useful_Ysymbol = useful_Ysymbol[:frames * interval]
    if _stream_out is not None:
        _stream_out["receiver_valid_frames"] = int(frames)
    useful_ele_symbolX = useful_ele_symbolX[:frames * interval]
    useful_shot_symbolX = useful_shot_symbolX[:frames * interval]
    useful_ele_symbol = useful_ele_symbolX[:len(useful_Xsymbol)]
    useful_shot_symbol = useful_shot_symbolX[:len(useful_Xsymbol)]
    DSP_symbols0 = symbol[:int(len(useful_Xsymbol) *(data_num_symbols/(data_num_symbols+train_num_symbols)))]
    train_sequence =train_sequence[:int(len(useful_Xsymbol) *(train_num_symbols/(data_num_symbols+train_num_symbols)))]

    DSP_symbols=np.vstack((DSP_symbols0, np.zeros(len(DSP_symbols0))))
    train_sequence=np.vstack((train_sequence, np.zeros(len(train_sequence))))

    total_symbols = len(DSP_symbols[0, :])
    iter = total_symbols // data_num_symbols
    block_size = data_num_symbols + train_num_symbols

    all_num1 = (np.arange(iter + 1) * block_size).astype(int)
    all_num2 = all_num1 + train_num_symbols
    all_num3 = all_num2 + data_num_symbols

    all_num2 = np.minimum(all_num2, len(useful_Xsymbol))
    all_num3 = np.minimum(all_num3, len(useful_Xsymbol))

    qpsk_slices = []
    data_slices = []

    for i in range(iter ):
        if all_num1[i] < all_num2[i]:  # 确保有QPSK数据
            qpsk_slices.append(slice(all_num1[i], all_num2[i]))
        if all_num2[i] < all_num3[i]:  # 确保有数据
            data_slices.append(slice(all_num2[i], all_num3[i]))

    if qpsk_slices:
        useful_XQPSK = np.concatenate([useful_Xsymbol[s] for s in qpsk_slices])
        useful_YQPSK = np.concatenate([useful_Ysymbol[s] for s in qpsk_slices])
    else:
        useful_XQPSK = np.array([], dtype=useful_Xsymbol.dtype)
        useful_YQPSK = np.array([], dtype=useful_Ysymbol.dtype)

    if data_slices:
        useful_Xdata = np.concatenate([useful_Xsymbol[s] for s in data_slices])
        useful_Ydata = np.concatenate([useful_Ysymbol[s] for s in data_slices])

    else:
        useful_Xdata = np.array([], dtype=useful_Xsymbol.dtype)
        useful_Ydata = np.array([], dtype=useful_Ysymbol.dtype)

    def optimized_vstack(arr1, arr2):
        """优化的垂直堆叠函数"""
        if len(arr1) == 0 or len(arr2) == 0:
            return np.array([])

        result = np.empty((2, max(len(arr1), len(arr2))), dtype=arr1.dtype)
        result[0, :len(arr1)] = arr1
        result[1, :len(arr2)] = arr2
        return result


    useful_data0 = complex_to_real((useful_Xdata))
    symbol = complex_to_real((DSP_symbols[0, :]))
    cov_data = np.cov(symbol, useful_data0)[0][1]
    auto_data = np.cov(symbol, symbol)[0][0]
    t_data = (cov_data * np.conj(auto_data)) / (auto_data * np.conj(auto_data))
    z_data = useful_data0 - t_data * symbol
    snr_Ps0 = 10 * np.log10(np.var(np.sqrt(2) * (useful_data0 - z_data)) / np.var(z_data))
    aa = np.sum(np.abs(useful_Xdata))

    shot_X = np.var(complex_to_real(useful_shot_symbolX)) - np.var(complex_to_real(useful_ele_symbolX))
    if _stream_out is not None:
        _stream_out.update(noise_electronic_variance=float(np.var(complex_to_real(useful_ele_symbolX))),
                           noise_total_variance=float(np.var(complex_to_real(useful_shot_symbolX))),
                           shot_noise_variance=float(shot_X),
                           noise_symbols=int(len(useful_ele_symbolX)))
    if not np.isfinite(shot_X) or shot_X <= 0:
        raise RuntimeError('Nonpositive shot-noise variance')
    shot_Y=shot_X
    vel_X = np.var(complex_to_real(useful_ele_symbolX)) / shot_X
    vel_Y = vel_X
    vel = np.vstack((vel_X, vel_Y))
    useful_Xdata = real_to_complex(complex_to_real(useful_Xdata) / np.sqrt(shot_X))
    useful_Ydata = real_to_complex(complex_to_real(useful_Ydata) / np.sqrt(shot_Y))
    useful_XQPSK = real_to_complex(complex_to_real(useful_XQPSK) / np.sqrt(shot_X))
    useful_YQPSK = real_to_complex(complex_to_real(useful_YQPSK) / np.sqrt(shot_Y))

    useful_QPSK = optimized_vstack(useful_XQPSK, useful_YQPSK)
    useful_data = optimized_vstack(useful_Xdata, useful_Ydata)


    tdeq = TDEQ(10, np.var(useful_shot_symbolX), np.var(useful_ele_symbolX))  # 时域均衡器
    pscr = PSCR(10)  # 相位恢复器
    equalized_data_chunks = []
    del_DSP_symbol_chunks = []
    for n in range(0, int(iter) - 1):
        MIMO_data = useful_data[:, n * data_num_symbols: (n + 1) * data_num_symbols]
        MIMO_QPSK = useful_QPSK[:, n * train_num_symbols: (n + 1) * train_num_symbols]
        MIMO_train = train_sequence[:, n * train_num_symbols: (n + 1) * train_num_symbols]
        MIMO_train[1, :] = 0
        rxTD_split_eq, original_eq_out, bb = tdeq.run(MIMO_data, MIMO_QPSK, MIMO_QPSK)


        corrected_td, corrected_ts, deRot, deRot_old, phiErr = pscr.run(rxTD_split_eq.copy(), original_eq_out.copy(),
                                                                        MIMO_train)
        tdeq.Wupd_modified(MIMO_train, corrected_ts, MIMO_QPSK, deRot_old, np.zeros(2))

        equalized_data_chunks.append(corrected_td.copy())
        del_DSP_symbol_chunks.append(
            DSP_symbols[:, n * data_num_symbols: (n + 1) * data_num_symbols].copy()
        )
    equalized_data = (np.concatenate(equalized_data_chunks, axis=1)
                      if equalized_data_chunks else np.empty((2, 0)))
    del_DSP_symbols = (np.concatenate(del_DSP_symbol_chunks, axis=1)
                       if del_DSP_symbol_chunks else np.empty((2, 0)))
    del equalized_data_chunks, del_DSP_symbol_chunks
    equalized_data_x = equalized_data[0, :]
    del_DSP_symbols_x = del_DSP_symbols[0, :]





    snr_ts = 0

    useful_data = complex_to_real((equalized_data_x))
    symbol = complex_to_real((del_DSP_symbols_x))
    cov_data = np.cov(symbol, useful_data)[0][1]
    auto_data = np.cov(symbol, symbol)[0][0]
    t_data = (cov_data * np.conj(auto_data)) / (auto_data * np.conj(auto_data))
    z_data = useful_data - t_data * symbol
    snr_Q = 10 * np.log10(np.var(np.sqrt(2) * (useful_data - z_data)) / np.var(z_data))
    aa = 5
    equalized_data = process_2d_array_loop(equalized_data, data_num_symbols, aa)
    del_DSP_symbols = process_2d_array_loop(del_DSP_symbols, data_num_symbols, aa)
    if _freq_out is not None:
        _freq_out["delta_f"] = stream_info["delta_f"]
    return equalized_data, del_DSP_symbols, vel, snr_Ps0
