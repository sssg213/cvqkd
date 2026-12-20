# qosst-bob - Bob module of the Quantum Open Software for Secure Transmissions.
# Author: Lu Fan
# Date: 2024/8/28

# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.

# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.


"""
Main module for the DSP algorithm.

Warning: the DSP _dsp_bob_shared_clock_shared_lo, _dsp_bob_shared_clock_unshared_lo and _dsp_bob_unshared_clock_shared_lo
are adapated versions of old DSP and might not work. There are untested.
"""
# pylint: disable=too-many-lines
import logging
import os
from scipy.fftpack import fft, ifft
import matplotlib.pyplot as plt
from typing import Tuple, List, Optional
from dataclasses import dataclass, field
import pandas as pd
import numpy as np
from scipy.interpolate import interp1d
from scipy.ndimage import shift as spline_shift
from scipy.signal import resample_poly

from qosst_core.schema.detection import (
    DetectionSchema,
    SINGLE_POLARISATION_RF_HETERODYNE,
)
from qosst_core.comm.filters import root_raised_cosine_filter
import qosst_core.comm.filters_FFT as filters
from .gardner import TR_gardner
from .gardner_vfll import TR_gardner_vfll
from gardner_clearcode3promax import (
    GardnerClearcodeOptions,
)
from godard_nco_lagrange import godard_nco_lagrange_shared_retime

from .zc import synchronisation_zc
from .pilots import (
    recover_tone,
    find_one_pilot,
    find_two_pilots,
    find_center_freq,
    correct_noise_data,
    correct_noise_QPSKsequence,
    correct_noise_train,
    correct_noise_train0,
    equivalent_adc_rate_one_pilot,
correct_noise_QAMsequence,
)
from .resample import (
    _best_sampling_point_int,
    _downsample_float,
    downsample,
    _best_sampling_point_float,
    best_sampling_point,
)
from .MIMO import TDEQ
from .CR import PSCR
from .godard_v3 import TR_0
from .godard import TR_godard


def _baseband_resample_to_2sps(
    signal: np.ndarray,
    *,
    adc_rate: float,
    symbol_rate: float,
    carrier_frequency: float,
) -> np.ndarray:
    """Move the quantum band to DC and anti-alias resample it to 2 sps."""

    input_sps = int(round(adc_rate / symbol_rate))
    if input_sps < 1 or not np.isclose(input_sps, adc_rate / symbol_rate):
        raise ValueError("MATLAB retimer requires an integer input SPS")
    samples = np.asarray(signal, dtype=np.complex128)
    phase = np.exp(
        -1j
        * 2.0
        * np.pi
        * float(carrier_frequency)
        * np.arange(samples.size, dtype=float)
        / float(adc_rate)
    )
    divisor = np.gcd(input_sps, 2)
    return resample_poly(
        samples * phase,
        2 // divisor,
        input_sps // divisor,
        padtype="line",
    )


def _inject_clock_errors_2sps(
    signal: np.ndarray,
    *,
    phase_ui: float,
    frequency_difference_ppm: float,
) -> np.ndarray:
    """Inject controlled timing errors at the retimer input."""

    values = np.asarray(signal, dtype=np.complex128)
    if abs(float(phase_ui)) > 1e-15:
        values = np.asarray(
            spline_shift(
                values,
                shift=2.0 * float(phase_ui),
                order=3,
                mode="nearest",
                prefilter=True,
            ),
            dtype=np.complex128,
        )
    if abs(float(frequency_difference_ppm)) > 1e-15:
        scale = 1.0 / (1.0 + float(frequency_difference_ppm) * 1e-6)
        output_count = int(values.size - 32)
        source_positions = scale * np.arange(output_count, dtype=float)
        values = np.asarray(
            interp1d(
                np.arange(values.size, dtype=float),
                values,
                kind="cubic",
                copy=False,
                bounds_error=True,
                assume_sorted=True,
            )(source_positions),
            dtype=np.complex128,
        )
    return values
from .gardner import TR_gardner, frac_delay

logger = logging.getLogger(__name__)


# pylint: disable=too-many-instance-attributes
@dataclass
class DSPDebug:
    """
    Dataclass for debug information for the DSP.
    """

    begin_zadoff_chu: int = 0  #: Beginning of the Zadoff-Chu sequence.
    end_zadoff_chu: int = 0  #: End of the Zadoff-Chu sequence.
    begin_data: int = 0  #: Beginning of useful data.
    end_data: int = 0  #: End of useful data.
    tones: List[np.ndarray] = field(
        default_factory=list
    )  #: List of arrays containing filtered tone used for phase recovery.
    uncorrected_data: List[np.ndarray] = field(
        default_factory=list
    )  #: List of arrays containing data before phase correction.
    real_pilot_frequencies: List[float] = field(
        default_factory=list
    )  #: List of recovered pilot frequencies.
    beat_frequency: float = (
        0  #: Beat frequency between signal and LO laser in the LLO setup.
    )
    delta_frequency_pilots: float = 0  #: Difference of frequency between the two tones.
    equi_adc_rate: float = 0  #: Equivalent ADC rate in case the clock is not shared.

    def __str__(self) -> str:
        res = "DSP Debug :\n"
        res += f"Begin Zadoff-Chu : {self.begin_zadoff_chu}\n"
        res += f"End Zadoff-Chu : {self.end_zadoff_chu}\n"
        res += f"Begin data : {self.begin_data}\n"
        res += f"End data : {self.end_data}\n"
        res += f"Tones : {len(self.tones)} arrays\n"
        res += f"Uncorrected data : {len(self.uncorrected_data)} arrays\n"
        res += f"Real pilot frequencies : {','.join([str(freq*1e-6) for freq in self.real_pilot_frequencies])} MHz\n"
        res += f"Beat frequency : {self.beat_frequency*1e-6} MHz\n"
        res += f"Delta frequency pilots : {self.delta_frequency_pilots*1e-6} MHz\n"
        res += f"Equi ADC rate : {self.equi_adc_rate*1e-9} GSamples/s\n"
        return res


@dataclass
class SpecialDSPParams:
    """
    Dataclass for the parameters to give to the special DSP function for the elec and shot noise.
    """

    symbol_rate: float  #: Symbol rate in Symbols/s,.
    adc_rate: float  #: Symbol rate in Samples/s, recovered in case clock is not shared.
    roll_off: float  #: Roll off of the RRC filter.
    frequency_shift: float  #: Frequency shift of the data, recovered in case clock is not shared and/or LLO setup.
    schema: DetectionSchema  #: Detection schema to know how to interpret the data.

    def __str__(self) -> str:
        return f"Symbol rate = {self.symbol_rate*1e-6} MBaud, ADC Rate = {self.adc_rate*1e-9} GSamples/s, Roll Off = {self.roll_off}, Frequency shift = {self.frequency_shift*1e-6} MHz, Detection schema = {str(self.schema)}"


def dual_dsp_bob_shared_clock_unshared_lo_sig_modified(

        sequence: np.ndarray,
        useful_data: np.ndarray,
        pilot_sequence: np.ndarray,
        train_sequence: np.ndarray,
        symbol: np.ndarray,
        symbol_rate: float,
        C_DSP_symbols: np.ndarray,
        C_symbol_rate: float,
        C_roll_off: float,
        C_frequencies: float,
        alice_photon_number: float,
        dac_rate: float,
        adc_rate: float,
        data_num_symbols: int,
        train_num_symbols: int,
        iter: int,
        roll_off: float,
        frequency_shift: float,
        zc_length: int,
        zc_root: int,
        zc_rate: float,
        Qtone_filtering_cutoff: float,
        Ctone_filtering_cutoff: float,
        Ptone_filtering_cutoff: float,
        process_subframes: bool,
        subframe_length: int,
        fir_size: int,
        excl=None,
        pilot_phase_filtering_size: int = 0,
        schema: DetectionSchema = SINGLE_POLARISATION_RF_HETERODYNE,
        debug: bool = False,
        electronic_sequence: Optional[np.ndarray] = None,
        electronic_shot_sequence: Optional[np.ndarray] = None,
) -> Tuple[Optional[List[np.ndarray]], Optional[List[np.ndarray]], Optional[List[np.ndarray]]]:
    """
    DSP in the case of a shared clock and an unshared local oscillator.

    This simplifies the DSP, since there is no clock difference.

    Args:
        data (np.ndarray): data after the QKD system on which to apply the DSP.
        pilot_sequence(np.ndarray): pilot data after the QKD system.
        train_sequence(np.ndarray): train sequence after the Txdsp.
        symbol(np.ndarray): Original quantum symbol,it is only used to calculate the signal-to-noise ratio, not for the RxDSP process.
        symbol_rate (float): symbol rate in Symbols per second.
        alice_photon_number (float): Alice average photon number.
        dac_rate (float): DAC rate in Hz.
        adc_rate (float): ADC rate in Hz.
        data_num_symbols (int): number of sent symbols per group.
        train_num_symbols: number of train data to generate per group.
        iter(int): The number of groups.
        roll_off (float): roll off value for the RRC filter
        frequency_shift (float): frequency shift of the quantum data in Hz.
        zc_length (int): length of the Zadoff-Chu sequence.
        zc_root (int): root of the Zadoff-Chu sequence.
        zc_rate (float): rate of the Zadoff-Chu sequence.
        Qtone_filtering_cutoff (float): cutoff for the FIR filter for the quantum signal filtering, in Hz.
        Ptone_filtering_cutoff (float): cutoff for the FIR filter for the pilot filtering, in Hz.
        process_subframes (bool, optional): if the data should be processed at subframes. Defaults to False.
        subframe_length (int, optional): if the previous parameter is True, the length, in samples, of the subframe. Defaults to 0.
        fir_size (int, optional): FIR size. Defaults to 500.
        excl (Optional[List[Tuple[float, float]]], optional): exclusion zones for the research of pilots (i.e. frequencies where we are sure the pilots are not), given as a list of tuples of float, each elements defining excluded segment (start frequency, stop frequency).
        pilot_phase_filtering_size (int, optional): Size of the uniformed filter to apply to the phase of the recovered pilots for correction. Defaults to 0.
        schema (DetectionSchema, optional): detection schema to use for the DSP. Defaults to qosst_core.schema.emission.SINGLE_POLARISATION_RF_HETERODYNE.
        debug (bool, optional): wether to return a debug dict. Defaults to False.
        electronic_sequence (bool, optional): electronic noise sequence. Defaults to none.
        electronic_shot_sequence(bool, optional): totol noise sequence. Defaults to none.
    Returns:
        Tuple[Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray]]: array of symbols, electronic_DSP_symbols,electronic_shot_DSP_symbols.
    """
    logger.warning("Using untested DSP.")
    logger.info("Starting DSP with shared clock and unshared local oscillator.")
    logger.warning("This is specialized DSP that was less tested than the general DSP.")

    if schema != SINGLE_POLARISATION_RF_HETERODYNE:
        logging.critical(
            "This specialized DSP was not intended for another schema than SINGLE_POLARISATION_RF_HETERODYNE. Aborting."
        )
        return None, None, None

    if debug:
        logger.info("Debug mode is on.")
        dsp_debug = DSPDebug()
    else:
        dsp_debug = None

    zc_freq=1.7e9
    P_fre_min =1.7e9
    P_fre_max = 2.1e9
    # 找pilot的中心频率
    f_pilot_center = find_center_freq(pilot_sequence, adc_rate, P_fre_min, P_fre_max, excl, PQ=True)
    # 将pilot中频调制恢复到基频
    useful_data_ori=useful_data

    downfreq_Xdata_sequence = downfreq(useful_data_ori, adc_rate, f_pilot_center, int(frequency_shift),fir_size, symbol_rate*(1+roll_off)*1)
    downfreq_Ydata_sequence = downfreq(pilot_sequence, adc_rate, f_pilot_center,
                                       int(frequency_shift), fir_size, symbol_rate*(1+roll_off)*1)
    # downfreq_data_sequence = downfreq(useful_data_ori, adc_rate, f_pilot_center,
    #                                   int( frequency_shift), fir_size, 0.7e9)
    downfreq_pilot_sequence = downfreq_pilot(pilot_sequence, adc_rate, f_pilot_center,0, fir_size, Ptone_filtering_cutoff)
    downfreq_zc_sequence= downfreq(useful_data, adc_rate, f_pilot_center-zc_freq, 0,fir_size, 0.3e9)

    # # 下采样前zc找头
    # # plt.plot(downfreq_zc_sequence)
    # # plt.show()
    # plt.plot(downfreq_data_sequence0)
    # plt.show()
    # 所需要的量子信号的总数量812319 -0.039
    # snr_Q
    downfreq_data_sequence0=np.concatenate((np.zeros(200000),downfreq_zc_sequence))
    NUM_up = int(data_num_symbols * iter + train_num_symbols * (iter )) * adc_rate / symbol_rate
    begin_zc, end_zc = synchronisation_zc(
        downfreq_data_sequence0,
        zc_root,
        zc_length,
        resample=adc_rate / zc_rate,
    )

    # end_zc=1248211
    # zc的尾是信号的头
    begin_data = int(end_zc)
    end_data = int(begin_data + NUM_up)
    downfreq_electronic_sequence = downfreq(electronic_sequence[-len(electronic_shot_sequence):], adc_rate,f_pilot_center,frequency_shift, fir_size,
                                            symbol_rate*(1+roll_off)*1)
    downfreq_electronic_shot_sequence = downfreq(electronic_shot_sequence, adc_rate, f_pilot_center,frequency_shift, fir_size,
                                                 symbol_rate*(1+roll_off)*1)

    # downfreq_data_sequence = downfreq(useful_data, adc_rate, f_pilot_center-frequency_shift, fir_size, 2e9)
    downfreq_Xdata_sequence = downfreq_Xdata_sequence[begin_data:end_data]
    downfreq_Ydata_sequence = downfreq_Ydata_sequence[begin_data:end_data]
    downfreq_electronic_sequence = downfreq_electronic_sequence[begin_data:end_data]
    downfreq_pilot_sequence = downfreq_pilot_sequence[begin_data:end_data]
    downfreq_electronic_shot_sequence = downfreq_electronic_shot_sequence[begin_data:end_data]


    # 补快变相位噪声
    subframe_XIdata = np.real(downfreq_Xdata_sequence)
    subframe_XQdata = np.imag(downfreq_Xdata_sequence)
    pilot_Idata = np.real(downfreq_pilot_sequence)
    pilot_Qdata = np.imag(downfreq_pilot_sequence)

    subframe_after_XIdata = (subframe_XIdata * pilot_Idata + subframe_XQdata * pilot_Qdata) / (np.abs(downfreq_pilot_sequence))
    subframe_after_XQdata = (subframe_XIdata * pilot_Qdata - subframe_XQdata * pilot_Idata) / (np.abs(downfreq_pilot_sequence))
    subframe_after_Xdata = subframe_after_XIdata -1j * subframe_after_XQdata

    subframe_YIdata = np.real(downfreq_Ydata_sequence)
    subframe_YQdata = np.imag(downfreq_Ydata_sequence)
    pilot_Idata = np.real(downfreq_pilot_sequence)
    pilot_Qdata = np.imag(downfreq_pilot_sequence)

    subframe_after_YIdata = (subframe_YIdata * pilot_Idata + subframe_YQdata * pilot_Qdata) / (
        np.abs(downfreq_pilot_sequence))
    subframe_after_YQdata = (subframe_YIdata * pilot_Qdata - subframe_YQdata * pilot_Idata) / (
        np.abs(downfreq_pilot_sequence))
    subframe_after_Ydata = subframe_after_YIdata - 1j * subframe_after_YQdata
    # pilot_after_Idata = (subframe_Idata * pilot_Idata + subframe_Qdata * pilot_Qdata) / (np.abs(downfreq_data_sequence))
    # pilot_after_Qdata = (subframe_Qdata * pilot_Idata - subframe_Idata * pilot_Qdata) / (np.abs(downfreq_data_sequence)) *8
    # pilot_after_data = pilot_after_Idata - 1j * pilot_after_Qdata
    downfreq_Xdata_sequence=subframe_after_Xdata
    downfreq_Ydata_sequence = subframe_after_Ydata

    sps = 4
    fftsize = 512 * 8
    signal_EN = 1
    useful_Xsymbol = lineareq(signal_EN, downfreq_Xdata_sequence, fftsize, sps, adc_rate, symbol_rate, roll_off,
                              frequency_shift)
    useful_Ysymbol = lineareq(signal_EN, downfreq_Ydata_sequence, fftsize, sps, adc_rate, symbol_rate, roll_off,
                              frequency_shift)
    signal_EN = 0
    useful_shot_symbolX = lineareq(signal_EN, downfreq_electronic_shot_sequence, fftsize, sps, adc_rate, symbol_rate,
                                   roll_off, frequency_shift)
    useful_ele_symbolX = lineareq(signal_EN, downfreq_electronic_sequence, fftsize, sps, adc_rate, symbol_rate,
                                  roll_off, frequency_shift)


    interval = data_num_symbols + train_num_symbols
    useful_Xsymbol = useful_Xsymbol[:int(np.floor(len(useful_Xsymbol) // interval) * interval)]
    useful_Ysymbol = useful_Ysymbol[:int(np.floor(len(useful_Ysymbol) // interval) * interval)]
    useful_ele_symbol = useful_ele_symbolX[:len(useful_Xsymbol)]
    useful_shot_symbol = useful_shot_symbolX[:len(useful_Xsymbol)]
    DSP_symbols0 = symbol[:int(len(useful_Xsymbol) *(data_num_symbols/(data_num_symbols+train_num_symbols)))]
    train_sequence =train_sequence[:int(len(useful_Xsymbol) *(train_num_symbols/(data_num_symbols+train_num_symbols)))]


    # 预先计算所有需要的索引
    total_symbols = len(DSP_symbols0)
    iter = total_symbols // data_num_symbols
    block_size = data_num_symbols + train_num_symbols

    # 预先计算所有块的起始和结束索引
    all_num1 = (np.arange(iter + 1) * block_size).astype(int)
    all_num2 = all_num1 + train_num_symbols
    all_num3 = all_num2 + data_num_symbols

    # 处理边界情况，确保不越界
    all_num2 = np.minimum(all_num2, len(useful_Xsymbol))
    all_num3 = np.minimum(all_num3, len(useful_Xsymbol))

    # 收集所有切片索引
    qpsk_slices = []
    data_slices = []

    for i in range(iter + 1):
        if all_num1[i] < all_num2[i]:  # 确保有QPSK数据
            qpsk_slices.append(slice(all_num1[i], all_num2[i]))
        if all_num2[i] < all_num3[i]:  # 确保有数据
            data_slices.append(slice(all_num2[i], all_num3[i]))

    # 一次性连接所有切片
    if qpsk_slices:
        useful_XQPSK = np.concatenate([useful_Xsymbol[s] for s in qpsk_slices])
        useful_YQPSK = np.concatenate([useful_Ysymbol[s] for s in qpsk_slices])
    else:
        useful_XQPSK = np.array([], dtype=useful_Xsymbol.dtype)
        useful_YQPSK = np.array([], dtype=useful_Ysymbol.dtype)

    if data_slices:
        useful_Xdata = np.concatenate([useful_Xsymbol[s] for s in data_slices])
        useful_Ydata = np.concatenate([useful_Ysymbol[s] for s in data_slices])
        useful_ele = np.concatenate([useful_ele_symbol[s] for s in data_slices])
        useful_shot = np.concatenate([useful_shot_symbol[s] for s in data_slices])
    else:
        useful_Xdata = np.array([], dtype=useful_Xsymbol.dtype)
        useful_Ydata = np.array([], dtype=useful_Ysymbol.dtype)
        useful_ele = np.array([], dtype=useful_ele_symbol.dtype)
        useful_shot = np.array([], dtype=useful_shot_symbol.dtype)

    # 优化 vstack 操作 - 使用预先分配的方式
    def optimized_vstack(arr1, arr2):
        """优化的垂直堆叠函数"""
        if len(arr1) == 0 or len(arr2) == 0:
            return np.array([])

        result = np.empty((2, max(len(arr1), len(arr2))), dtype=arr1.dtype)
        result[0, :len(arr1)] = arr1
        result[1, :len(arr2)] = arr2
        return result

    DSP_symbols = np.vstack((DSP_symbols0, np.zeros(len(DSP_symbols0)))).T



    useful_data0 = complex_to_real((np.abs(useful_Xdata)))
    symbol = complex_to_real((np.abs(DSP_symbols[0, :])))
    cov_data = np.cov(symbol, useful_data0)[0][1]
    # compute <x,x>
    auto_data = np.cov(symbol, symbol)[0][0]
    #  t=<x,y>/<x,x>
    t_data = (cov_data * np.conj(auto_data)) / (auto_data * np.conj(auto_data))
    # t_data=1
    # z=y-tx
    z_data = useful_data0 - t_data * symbol
    snr_Ps0 = 10 * np.log10(np.var(np.sqrt(2) * (useful_data0 - z_data)) / np.var(z_data))
    aa = np.sum(np.abs(useful_Xdata))

    shot_X = np.var(complex_to_real(useful_shot_symbolX)) - np.var(complex_to_real(useful_ele_symbolX))
    vel_X = np.var(complex_to_real(useful_ele_symbolX)) / shot_X
    vel = np.vstack((vel_X, vel_X))
    useful_Xdata = real_to_complex(complex_to_real(useful_Xdata) / np.sqrt(shot_X))
    useful_Ydata = real_to_complex(complex_to_real(useful_Ydata) / np.sqrt(shot_X))
    useful_XQPSK = real_to_complex(complex_to_real(useful_XQPSK) / np.sqrt(shot_X))
    useful_YQPSK = real_to_complex(complex_to_real(useful_YQPSK) / np.sqrt(shot_X))


    useful_QPSK = optimized_vstack(useful_XQPSK, useful_YQPSK)
    useful_data = optimized_vstack(useful_Xdata, useful_Ydata)
    train_sequence=optimized_vstack(train_sequence, np.zeros_like(train_sequence))




    tdeq = TDEQ(10, np.var(useful_shot_symbolX), np.var(useful_ele_symbolX))
    pscr = PSCR(10)
    equalized_data = np.empty((2, 0))
    del_DSP_symbols = np.empty((2, 0))

    W_history_X = np.vstack((np.array([], dtype=complex), np.array([], dtype=complex))).T
    W_history_Y = np.vstack((np.array([], dtype=complex), np.array([], dtype=complex))).T
    for n in range(0, int(iter) - 1):
        MIMO_data = useful_data[:, n * data_num_symbols: (n + 1) * data_num_symbols]
        MIMO_QPSK = useful_QPSK[:, n * train_num_symbols: (n + 1) * train_num_symbols]
        MIMO_train = train_sequence[:, n * train_num_symbols: (n + 1) * train_num_symbols]
        #
        # 1. 均衡，得到原始的均衡器输出
        # 注意：这里的 rxTs_split 是原始输出，我们叫它 original_eq_out
        rxTD_split_eq, original_eq_out, bb = tdeq.run(MIMO_data, MIMO_QPSK, MIMO_QPSK)
        # rxTD_split_eq=MIMO_data
        # original_eq_out=MIMO_QPSK
        # 2. MIMO更新：使用原始输出计算误差并更新
        #    注意：这里 poErr 和 phiErr 应该是0，因为相位问题由PSCR独立处理
        # tdeq.Wupd(MIMO_train, original_eq_out, MIMO_QPSK, np.zeros(2), np.zeros(2))

        # 3. 相位恢复：将原始均衡输出送入PSCR
        #    pscr.run 会就地修改它的输入，所以我们传递一个副本以保持 original_eq_out 不变
        #    或者，让 pscr.run 返回一个新数组而不是就地修改
        #    这里我们假设它返回新数组，这是更好的实践
        corrected_td, corrected_ts, deRot, deRot_old, phiErr = pscr.run(rxTD_split_eq.copy(), original_eq_out.copy(),
                                                                        MIMO_train)

        tdeq.Wupd(MIMO_train, original_eq_out, MIMO_QPSK, deRot_old, np.zeros(2))
        # corrected_td=rxTD_split_eq
        # 4. 最终输出：这一轮的最终输出是经过相位校正的信号
        #    在你的代码中，用于拼接的应该是经过所有处理的最终信号
        #    你的 hstack 应该使用 corrected_td

        equalized_data = np.hstack((equalized_data, corrected_td))
        del_DSP_symbols = np.hstack((del_DSP_symbols, DSP_symbols[:, n * data_num_symbols: (n + 1) * data_num_symbols]))
        # W_history_X=np.vstack((W_history_X, np.vstack((tdeq.CoeQKD[0,:],tdeq.CoeQKD[1,:])).T))
        # W_history_Y = np.vstack((W_history_Y, np.vstack((tdeq.CoeQKD[2,:],tdeq.CoeQKD[3,:])).T))
    equalized_data_x = equalized_data[0, :]
    del_DSP_symbols_x = del_DSP_symbols[0, :]
    # plt.plot(np.abs(W_history_X.T[0,:]))
    # plt.plot(np.abs(W_history_X.T[1, :]))
    # plt.plot(np.abs(W_history_Y.T[0, :]))
    # plt.plot(np.abs(W_history_Y.T[1, :]))
    # plt.show()

    useful_data = complex_to_real((equalized_data_x))
    symbol = complex_to_real((del_DSP_symbols_x))
    cov_data = np.cov(symbol, useful_data)[0][1]
    # compute <x,x>
    auto_data = np.cov(symbol, symbol)[0][0]
    #  t=<x,y>/<x,x>
    t_data = (cov_data * np.conj(auto_data)) / (auto_data * np.conj(auto_data))
    # t_data=1
    # z=y-tx
    z_data = useful_data - t_data * symbol
    snr_Q = 10 * np.log10(np.var(np.sqrt(2) * (useful_data - z_data)) / np.var(z_data))
    aa = 1
    equalized_data = process_2d_array_loop(equalized_data, data_num_symbols, aa)
    del_DSP_symbols = process_2d_array_loop(del_DSP_symbols, data_num_symbols, aa)
    return equalized_data, del_DSP_symbols, vel_X


def real_to_complex(input_data: np.ndarray) -> np.ndarray:
    """
    Transform the input data of a real np array of size 2n
    to a complex np array of size n such that if the input data is
    [a_1, b_1, a_2, b_2, ..., a_n, b_n] then the output array
    is [a_1+i*b_1, a_2+i*b_2, ..., a_n+i*b_n].

    Args:
        input_data (np.ndarray): the input real array of size 2n.

    Returns:
        np.ndarray: the output complex array of size n.
    """
    # 提取实部：索引为 0, 2, 4...
    real_part = input_data[::2]

    # 提取虚部：索引为 1, 3, 5...
    imag_part = input_data[1::2]

    # 组合成复数 (a + bi)
    return real_part + 1j * imag_part


def lineareq(signal_EN,data_sequence,fftsize,sps,adc_rate,symbol_rate,roll_off,frequency_shift):
    ratioFFT=1
    downsample0=int(adc_rate/symbol_rate)
    sps=int(adc_rate/symbol_rate)
    buswidth = int(fftsize / 2)
    pldTx_Q = buswidth
    olpTx_Q = buswidth
    fftSizeTx_Q = pldTx_Q + olpTx_Q

    upsample = int(adc_rate / symbol_rate)
    ipldTx = pldTx_Q * upsample
    iolpTx = olpTx_Q * upsample
    ifftSizeTx = ipldTx + iolpTx

    fftSizeRx = ratioFFT * ifftSizeTx
    pldRx = int(fftSizeRx / 2)

    ifftSizeRx_Q = int(fftSizeTx_Q * ratioFFT)
    ipldRx_Q = int(ifftSizeRx_Q / 2)
    iolpRx_Q = ifftSizeRx_Q - ipldRx_Q
    HsrrcRx_Q = filters.FilterSRRC(ifftSizeRx_Q * sps * ratioFFT, sps, roll_off).H

    HsrrcRx_Q = HsrrcRx_Q[np.where(abs(HsrrcRx_Q) > 1e-8)[0]]

    frqShiftTx_Q = int(frequency_shift / adc_rate * ifftSizeTx)
    frqShiftRx_Q = int(frqShiftTx_Q * ratioFFT)

    demusPos_Q = np.hstack((np.arange(len(HsrrcRx_Q) // 2), np.arange(fftSizeRx - len(HsrrcRx_Q) // 2, fftSizeRx)))

    demusPos_Q = np.mod(demusPos_Q + frqShiftRx_Q, fftSizeRx)

    NblkRx = int(len(data_sequence) / pldRx)
    fftBufRx = np.zeros(fftSizeRx, dtype=complex)

    rxSym_Q = np.zeros(int(len(data_sequence) / downsample0), dtype=complex)
    lofo_phaseRx_Q = 0

    # tr = TR(fftsize, 10)
    # FBRT = fbrt(fftsize * 10)


    for nblk in range(NblkRx):
        idxIn = np.arange(pldRx) + nblk * pldRx
        fftBufRx = np.hstack((fftBufRx[pldRx:], data_sequence[idxIn]))

        # fig, (ax1, ax2) = plt.subplots(2, 1, layout='constrained')
        # ax1.psd(downfreq_electronic_shot_sequence[idxIn], 512, 5e9, color='k', linewidth=2)
        # ax1.psd(fftBufRx_shot, 512, 5e9, color='r', linewidth=2)
        # ax2.psd(downfreq_electronic_sequence[idxIn], 512, 5e9, color='k', linewidth=2)
        # ax2.psd(fftBufRx_ele, 512, 5e9, color='r', linewidth=2)
        # ax1.set_ylim(-140, -120)
        # ax2.set_ylim(-140, -120)
        # plt.show()
        tmp_data = fft(fftBufRx) / np.sqrt(fftSizeRx)

        # tr=TR()
        # fdOut=tr.fracDelayComp_TED(tmp_data)
        # fdOut = tr.godard_TED(tmp_data)

        # tmp_data=fdOut
        # 补偿fbrt.frac_delay_comp_rx(TMPSignal, trtao[i])
        # tmp_data = FBRT.frac_delay_comp_TX(tmp_data, tr.tr_tao)

        tmpQ = tmp_data[demusPos_Q] * HsrrcRx_Q

        # if signal_EN==1:
        #     tr.run(tmpQ, 0, 0)

        tmpQ = fddsWiAlias(tmpQ, len(HsrrcRx_Q) / ifftSizeRx_Q)
        # plt.plot(tmpQ)
        # plt.show()
        # tr

        tmpQ = ifft(tmpQ) * np.sqrt(ifftSizeRx_Q) * np.exp(-1j * 2 * np.pi * lofo_phaseRx_Q)


        lofo_phaseRx_Q = lofo_phaseRx_Q + frqShiftRx_Q / fftSizeRx * pldRx

        rxSym_Q[np.arange(ipldRx_Q) + nblk * ipldRx_Q] = tmpQ[np.arange(ipldRx_Q) + iolpRx_Q // 2]

    # plt.plot(tr.ted_imag_tes)
    # plt.show()
    useful_symbol = rxSym_Q[(olpTx_Q + iolpRx_Q) // 2:]
    return useful_symbol



def process_2d_array_loop(data_2d, data_num_symbols, aa):
    """
    使用循环处理二维数组，模拟重塑、切片和展平的操作。

    参数:
    data_2d (np.ndarray): 输入的二维数组，形状为 (2, N)。
    data_num_symbols (int): 每个数据块的长度。
    aa (int): 每个块前后要切除的符号数。

    返回:
    np.ndarray: 处理后的二维数组，形状为 (2, M)，其中M是处理后的总长度。
    """
    # 检查输入是否合法
    if data_2d.shape[1] % data_num_symbols != 0:
        raise ValueError("数组的总列数必须是 data_num_symbols 的整数倍。")

    # 初始化一个空的列表来存放处理后的块
    processed_blocks_list_x = []
    processed_blocks_list_y = []

    # 计算总块数
    num_blocks = data_2d.shape[1] // data_num_symbols

    for i in range(num_blocks):
        # 提取当前块
        start_idx = i * data_num_symbols
        end_idx = (i + 1) * data_num_symbols
        current_block = data_2d[:, start_idx:end_idx]

        # 切除每个块的边缘
        trimmed_block = current_block[:, aa:-aa]

        # 将处理后的块添加到列表中
        processed_blocks_list_x.append(trimmed_block[0, :])
        processed_blocks_list_y.append(trimmed_block[1, :])

    # 使用 np.hstack 将所有处理过的块拼接起来
    processed_x = np.hstack(processed_blocks_list_x)
    processed_y = np.hstack(processed_blocks_list_y)

    # 将两个一维数组堆叠成最终的二维数组
    return np.vstack((processed_x, processed_y))


def dual_dsp_bob_shared_clock_unshared_lo_sig(

        sequence: np.ndarray,
        useful_data: np.ndarray,
        pilot_sequence: np.ndarray,
        train_sequence: np.ndarray,
        symbol: np.ndarray,
        symbol_rate: float,
        C_DSP_symbols: np.ndarray,
        C_symbol_rate: float,
        C_roll_off: float,
        C_frequencies: float,
        alice_photon_number: float,
        dac_rate: float,
        adc_rate: float,
        data_num_symbols: int,
        train_num_symbols: int,
        iter: int,
        roll_off: float,
        frequency_shift: float,
        zc_length: int,
        zc_root: int,
        zc_rate: float,
        Qtone_filtering_cutoff: float,
        Ctone_filtering_cutoff: float,
        Ptone_filtering_cutoff: float,
        process_subframes: bool,
        subframe_length: int,
        fir_size: int,
        excl=None,
        pilot_phase_filtering_size: int = 0,
        schema: DetectionSchema = SINGLE_POLARISATION_RF_HETERODYNE,
        debug: bool = False,
        electronic_sequence: Optional[np.ndarray] = None,
        electronic_shot_sequence: Optional[np.ndarray] = None,
        _freq_out=None,
        _freq_only=False,
        _tr_2nd_en=True,
) -> Tuple[Optional[List[np.ndarray]], Optional[List[np.ndarray]], Optional[List[np.ndarray]]]:
    """
    DSP in the case of a shared clock and an unshared local oscillator.

    This simplifies the DSP, since there is no clock difference.

    Args:
        data (np.ndarray): data after the QKD system on which to apply the DSP.
        pilot_sequence(np.ndarray): pilot data after the QKD system.
        train_sequence(np.ndarray): train sequence after the Txdsp.
        symbol(np.ndarray): Original quantum symbol,it is only used to calculate the signal-to-noise ratio, not for the RxDSP process.
        symbol_rate (float): symbol rate in Symbols per second.
        alice_photon_number (float): Alice average photon number.
        dac_rate (float): DAC rate in Hz.
        adc_rate (float): ADC rate in Hz.
        data_num_symbols (int): number of sent symbols per group.
        train_num_symbols: number of train data to generate per group.
        iter(int): The number of groups.
        roll_off (float): roll off value for the RRC filter
        frequency_shift (float): frequency shift of the quantum data in Hz.
        zc_length (int): length of the Zadoff-Chu sequence.
        zc_root (int): root of the Zadoff-Chu sequence.
        zc_rate (float): rate of the Zadoff-Chu sequence.
        Qtone_filtering_cutoff (float): cutoff for the FIR filter for the quantum signal filtering, in Hz.
        Ptone_filtering_cutoff (float): cutoff for the FIR filter for the pilot filtering, in Hz.
        process_subframes (bool, optional): if the data should be processed at subframes. Defaults to False.
        subframe_length (int, optional): if the previous parameter is True, the length, in samples, of the subframe. Defaults to 0.
        fir_size (int, optional): FIR size. Defaults to 500.
        excl (Optional[List[Tuple[float, float]]], optional): exclusion zones for the research of pilots (i.e. frequencies where we are sure the pilots are not), given as a list of tuples of float, each elements defining excluded segment (start frequency, stop frequency).
        pilot_phase_filtering_size (int, optional): Size of the uniformed filter to apply to the phase of the recovered pilots for correction. Defaults to 0.
        schema (DetectionSchema, optional): detection schema to use for the DSP. Defaults to qosst_core.schema.emission.SINGLE_POLARISATION_RF_HETERODYNE.
        debug (bool, optional): wether to return a debug dict. Defaults to False.
        electronic_sequence (bool, optional): electronic noise sequence. Defaults to none.
        electronic_shot_sequence(bool, optional): totol noise sequence. Defaults to none.
    Returns:
        Tuple[Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray]]: array of symbols, electronic_DSP_symbols,electronic_shot_DSP_symbols.
    """
    logger.warning("Using untested DSP.")
    logger.info("Starting DSP with shared clock and unshared local oscillator.")
    logger.warning("This is specialized DSP that was less tested than the general DSP.")

    if schema != SINGLE_POLARISATION_RF_HETERODYNE:
        logging.critical(
            "This specialized DSP was not intended for another schema than SINGLE_POLARISATION_RF_HETERODYNE. Aborting."
        )
        return None, None, None

    if debug:
        logger.info("Debug mode is on.")
        dsp_debug = DSPDebug()
    else:
        dsp_debug = None
    # fig, (ax1, ax2) = plt.subplots(2, 1, layout='constrained')
    # ax1.psd(useful_data, 512, adc_rate, color='red')
    # ax1.set_ylabel("quantum")
    # # ax2.psd(electronic_sequence, 512, adc_rate, color='red')
    # # ax2.set_ylabel("electronic")
    # # ax3.psd(electronic_shot_sequence, 512, adc_rate, color='red')
    # # ax3.set_ylabel("totol")
    # ax2.psd(pilot_sequence, 512, adc_rate, color='red')
    # ax2.set_ylabel("pilot")
    # ax1.set_ylim(-140, -110)
    # ax2.set_ylim(-140, -90)
    # # ax3.set_ylim(-200, -90)
    # # ax4.set_ylim(-200, -90)
    # plt.show()
    # plt.figure()
    # plt.scatter(np.real(pilot_sequence), np.imag(pilot_sequence))
    # plt.ylabel('p')
    # plt.xlabel('x')
    # # plt.ylim(-2, 2)
    # # plt.xlim(-2, 2)
    # plt.title('Constellation of pilot with fast-fading phase')
    # plt.show()
    # fig, ax1 = plt.subplots(1, 1, layout='constrained')
    # ax1.psd(useful_data, 512, 5e9, color='r', linewidth=2)
    # plt.show()

    # 将DSP数据映射到IQ调制器上
    # symbol = complex_to_real(symbol)
    # aa = np.sqrt(2 * alice_photon_number / np.var(np.real(symbol))) * np.real(symbol)
    # alice_IQ_symbols = complex_to_real(np.sqrt(2 * alice_photon_number / np.var(symbol)) * symbol)

    P_fre_min =1.7e9
    P_fre_max = 2.1e9
    # 找pilot的中心频率
    f_pilot_center = find_center_freq(pilot_sequence, adc_rate, P_fre_min, P_fre_max, excl, PQ=True)
    # f_pilot_center=f_pilot_center+0.3e9
    # f_pilot_center0 = find_center_freq(useful_data, adc_rate, P_fre_min, P_fre_max, excl, PQ=True)
    # f_pilot_center=f_pilot_center0+0.3e9
    # 将pilot中频调制恢复到基频
    useful_data_ori=useful_data
    downfreq_Xdata_sequence = downfreq(useful_data_ori, adc_rate, f_pilot_center, int(frequency_shift),fir_size, symbol_rate*(1+roll_off)*1)
    downfreq_XPT_sequence = downfreq(useful_data_ori, adc_rate, f_pilot_center, int(0), fir_size,
                                     Ptone_filtering_cutoff)
    downfreq_Ydata_sequence = downfreq(pilot_sequence, adc_rate, f_pilot_center,
                                       int(frequency_shift), fir_size, symbol_rate*(1+roll_off)*1)
    # downfreq_data_sequence = downfreq(useful_data_ori, adc_rate, f_pilot_center,
    #                                   int( frequency_shift), fir_size, 0.7e9)
    downfreq_pilot_sequence = downfreq_pilot(pilot_sequence, adc_rate, f_pilot_center,0, fir_size, Ptone_filtering_cutoff)
    downfreq_zc_sequence= downfreq(useful_data, adc_rate, f_pilot_center-1.7e9, 0,fir_size, 0.3e9)
    # downfreq_pilot_sequence=downfreq_XPT_sequence
    # fig, (ax1,ax2) = plt.subplots(2, 1, layout='constrained')
    # ax1.psd(downfreq_pilot_sequence, 512, 5e9, color='r', linewidth=2)
    # ax2.psd(downfreq_zc_sequence, 512, 5e9, color='r', linewidth=2)
    # ax1.set_ylim(-170, -90)
    # ax2.set_ylim(-170, -90)
    # plt.show()
    # # 信号找头
    downsample0 = adc_rate / symbol_rate
    # # 下采样前zc找头
    downfreq_data_sequence0 = downfreq_zc_sequence
    # # plt.plot(downfreq_zc_sequence)
    # # plt.show()
    # plt.plot(downfreq_data_sequence0)
    # plt.show()
    # 所需要的量子信号的总数量812319 -0.039
    # snr_Q
    downfreq_data_sequence0=np.concatenate((np.zeros(200000),downfreq_data_sequence0))
    NUM_up = int(data_num_symbols * iter + train_num_symbols * (iter )) * downsample0
    if zc_rate == 0:
        zc_rate = dac_rate
    # 通过zc找到头尾
    begin_zc, end_zc = synchronisation_zc(
        downfreq_data_sequence0,
        zc_root,
        zc_length,
        resample=adc_rate / zc_rate,
    )

    # end_zc=1248211
    # zc的尾是信号的头
    begin_data = int(end_zc)
    # begin_data = int(end_zc - 400000)
    # begin_data = int(end_zc + 400000)
    # begin_data = int(end_zc + 400000)
    end_data = int(begin_data + NUM_up)
    # aa=electronic_sequence[0:int(15e6)]
    downfreq_electronic_sequence = downfreq(electronic_sequence[-len(electronic_shot_sequence):], adc_rate,f_pilot_center,frequency_shift, fir_size,
                                            symbol_rate*(1+roll_off)*1)
    downfreq_electronic_shot_sequence = downfreq(electronic_shot_sequence, adc_rate, f_pilot_center,frequency_shift, fir_size,
                                                 symbol_rate*(1+roll_off)*1)



    # downfreq_data_sequence = downfreq(useful_data, adc_rate, f_pilot_center-frequency_shift, fir_size, 2e9)
    downfreq_Xdata_sequence = downfreq_Xdata_sequence[begin_data:end_data]
    downfreq_XPT_sequence=downfreq_XPT_sequence[begin_data:end_data]
    downfreq_Ydata_sequence = downfreq_Ydata_sequence[begin_data:end_data]
    downfreq_electronic_sequence = downfreq_electronic_sequence[begin_data:end_data]
    downfreq_pilot_sequence = downfreq_pilot_sequence[begin_data:end_data]
    downfreq_electronic_shot_sequence = downfreq_electronic_shot_sequence[begin_data:end_data]
    # data0 = np.var(downfreq_data_sequence)
    # sequence=sequence[1+end_zc-begin_zc+200000:len(sequence)-1]-np.sqrt(4) * np.exp(
    #         1j * 2 * np.pi * np.arange(sequence[1+end_zc-begin_zc+200000:len(sequence)-1].shape[0]) * 0.3e9 / adc_rate)
    # sequence = sequence[1 + end_zc - begin_zc + 200000:len(sequence) - 1]
    # fig, (ax1,ax2) = plt.subplots(2, 1, layout='constrained')
    # ax1.psd(downfreq_pilot_sequence, 512, 5e9, color='r', linewidth=2)
    # ax2.psd(downfreq_Xdata_sequence, 512, 5e9, color='r', linewidth=2)
    # ax1.set_ylim(-200, -90)
    # ax2.set_ylim(-200, -90)
    # plt.show()


    # 补快变相位噪声
    subframe_XIdata = np.real(downfreq_Xdata_sequence)
    subframe_XQdata = np.imag(downfreq_Xdata_sequence)
    pilot_Idata = np.real(downfreq_pilot_sequence)
    pilot_Qdata = np.imag(downfreq_pilot_sequence)

    subframe_after_XIdata = (subframe_XIdata * pilot_Idata + subframe_XQdata * pilot_Qdata) / (np.abs(downfreq_pilot_sequence))
    subframe_after_XQdata = (subframe_XIdata * pilot_Qdata - subframe_XQdata * pilot_Idata) / (np.abs(downfreq_pilot_sequence))
    subframe_after_Xdata = subframe_after_XIdata -1j * subframe_after_XQdata

    subframe_YIdata = np.real(downfreq_Ydata_sequence)
    subframe_YQdata = np.imag(downfreq_Ydata_sequence)
    pilot_Idata = np.real(downfreq_pilot_sequence)
    pilot_Qdata = np.imag(downfreq_pilot_sequence)

    subframe_after_YIdata = (subframe_YIdata * pilot_Idata + subframe_YQdata * pilot_Qdata) / (
        np.abs(downfreq_pilot_sequence))
    subframe_after_YQdata = (subframe_YIdata * pilot_Qdata - subframe_YQdata * pilot_Idata) / (
        np.abs(downfreq_pilot_sequence))
    subframe_after_Ydata = subframe_after_YIdata - 1j * subframe_after_YQdata
    # pilot_after_Idata = (subframe_Idata * pilot_Idata + subframe_Qdata * pilot_Qdata) / (np.abs(downfreq_data_sequence))
    # pilot_after_Qdata = (subframe_Qdata * pilot_Idata - subframe_Idata * pilot_Qdata) / (np.abs(downfreq_data_sequence)) *8
    # pilot_after_data = pilot_after_Idata - 1j * pilot_after_Qdata
    downfreq_Xdata_sequence=subframe_after_Xdata
    downfreq_Ydata_sequence = subframe_after_Ydata



    aa = np.sum(np.abs(downfreq_Xdata_sequence))
    ratioFFT = 1
    sps = 4
    fftsize = 512*8
    buswidth = int(fftsize / 2)
    pldTx_Q = buswidth
    olpTx_Q = buswidth
    fftSizeTx_Q = pldTx_Q + olpTx_Q

    pldTx_C = int(buswidth * C_symbol_rate / symbol_rate)
    olpTx_C = int(buswidth * C_symbol_rate / symbol_rate)
    fftSizeTx_C = pldTx_C + olpTx_C

    upsample = int(adc_rate / symbol_rate)
    ipldTx = pldTx_Q * upsample
    iolpTx = olpTx_Q * upsample
    ifftSizeTx = ipldTx + iolpTx

    fftSizeRx = ratioFFT * ifftSizeTx
    pldRx = int(fftSizeRx / 2)

    ifftSizeRx_Q = int(fftSizeTx_Q * ratioFFT)
    ipldRx_Q = int(ifftSizeRx_Q / 2)
    iolpRx_Q = ifftSizeRx_Q - ipldRx_Q

    ifftSizeRx_C = int(fftSizeTx_C * ratioFFT)
    ipldRx_C = int(ifftSizeRx_C / 2)
    iolpRx_C = ifftSizeRx_C - ipldRx_C

    HsrrcRx_Q = filters.FilterSRRC(ifftSizeRx_Q * sps * ratioFFT, sps, roll_off).H
    HsrrcRx_C = filters.FilterSRRC(ifftSizeRx_C * sps * ratioFFT, sps, C_roll_off).H

    HsrrcRx_Q = HsrrcRx_Q[np.where(abs(HsrrcRx_Q) > 1e-8)[0]]
    HsrrcRx_C = HsrrcRx_C[np.where(abs(HsrrcRx_C) > 1e-8)[0]]

    frqShiftTx_Q = int(frequency_shift / adc_rate * ifftSizeTx)
    frqShiftTx_C = int(C_frequencies / adc_rate * ifftSizeTx)
    frqShiftRx_Q = int(frqShiftTx_Q * ratioFFT)
    frqShiftRx_C = int(frqShiftTx_C * ratioFFT)

    demusPos_Q = np.hstack((np.arange(len(HsrrcRx_Q) // 2), np.arange(fftSizeRx - len(HsrrcRx_Q) // 2, fftSizeRx)))
    demusPos_C = np.hstack((np.arange(len(HsrrcRx_C) // 2), np.arange(fftSizeRx - len(HsrrcRx_C) // 2, fftSizeRx)))

    demusPos_Q = np.mod(demusPos_Q + frqShiftRx_Q, fftSizeRx)
    demusPos_C = np.mod(demusPos_C + frqShiftRx_C, fftSizeRx)

    NblkRx = int(len(downfreq_Xdata_sequence) / pldRx)
    fftBufRx_X = np.zeros(fftSizeRx, dtype=complex)
    fftBufRx_Y = np.zeros(fftSizeRx, dtype=complex)
    fftBufRx_ele = np.zeros(fftSizeRx, dtype=complex)
    fftBufRx_shot = np.zeros(fftSizeRx, dtype=complex)

    rxSym_XQ = np.zeros(int(len(downfreq_Xdata_sequence) / downsample0), dtype=complex)
    rxSym_YQ = np.zeros(int(len(downfreq_Ydata_sequence) / downsample0), dtype=complex)
    rxSym_ele = np.zeros(int(len(downfreq_Xdata_sequence) / downsample0), dtype=complex)
    rxSym_shot = np.zeros(int(len(downfreq_Xdata_sequence) / downsample0), dtype=complex)
    rxSym_C = np.zeros(int(len(downfreq_Xdata_sequence) / downsample0 * (C_symbol_rate / symbol_rate)), dtype=complex)

    lofo_phaseRx_Q = 0
    lofo_phaseRx_C = 0

    for nblk in range(NblkRx):
        idxIn = np.arange(pldRx) + nblk * pldRx
        fftBufRx_X = np.hstack((fftBufRx_X[pldRx:], downfreq_Xdata_sequence[idxIn]))
        fftBufRx_Y = np.hstack((fftBufRx_Y[pldRx:], downfreq_Ydata_sequence[idxIn]))
        fftBufRx_ele = np.hstack((fftBufRx_ele[pldRx:], downfreq_electronic_sequence[idxIn]))
        fftBufRx_shot = np.hstack((fftBufRx_shot[pldRx:], downfreq_electronic_shot_sequence[idxIn]))
        # fig, (ax1, ax2) = plt.subplots(2, 1, layout='constrained')
        # ax1.psd(downfreq_electronic_shot_sequence[idxIn], 512, 5e9, color='k', linewidth=2)
        # ax1.psd(fftBufRx_shot, 512, 5e9, color='r', linewidth=2)
        # ax2.psd(downfreq_electronic_sequence[idxIn], 512, 5e9, color='k', linewidth=2)
        # ax2.psd(fftBufRx_ele, 512, 5e9, color='r', linewidth=2)
        # ax1.set_ylim(-140, -120)
        # ax2.set_ylim(-140, -120)
        # plt.show()
        tmp_Xdata = fft(fftBufRx_X) / np.sqrt(fftSizeRx)
        tmp_Ydata = fft(fftBufRx_Y) / np.sqrt(fftSizeRx)
        tmp_ele  = fft(fftBufRx_ele) / np.sqrt(fftSizeRx)
        tmp_shot  = fft(fftBufRx_shot) / np.sqrt(fftSizeRx)

        tmpXQ = tmp_Xdata[demusPos_Q] * HsrrcRx_Q
        tmpYQ = tmp_Ydata[demusPos_Q] * HsrrcRx_Q
        tmpQ_ele = tmp_ele[demusPos_Q] * HsrrcRx_Q
        tmpQ_shot = tmp_shot[demusPos_Q] * HsrrcRx_Q
        tmpC = tmp_Xdata[demusPos_C] * HsrrcRx_C

        tmpXQ = fddsWiAlias(tmpXQ, len(HsrrcRx_Q) / ifftSizeRx_Q)
        tmpYQ = fddsWiAlias(tmpYQ, len(HsrrcRx_Q) / ifftSizeRx_Q)
        tmpQ_ele = fddsWiAlias(tmpQ_ele, len(HsrrcRx_Q) / ifftSizeRx_Q)
        tmpQ_shot = fddsWiAlias(tmpQ_shot, len(HsrrcRx_Q) / ifftSizeRx_Q)
        tmpC = fddsWiAlias(tmpC, len(HsrrcRx_C) / ifftSizeRx_C)
        # plt.plot(tmpQ)
        # plt.show()

        tmpXQ = ifft(tmpXQ) * np.sqrt(ifftSizeRx_Q) * np.exp(-1j * 2 * np.pi * lofo_phaseRx_Q)
        tmpYQ = ifft(tmpYQ) * np.sqrt(ifftSizeRx_Q) * np.exp(-1j * 2 * np.pi * lofo_phaseRx_Q)
        tmpQ_ele = ifft(tmpQ_ele) * np.sqrt(ifftSizeRx_Q) * np.exp(-1j * 2 * np.pi * lofo_phaseRx_Q)
        tmpQ_shot = ifft(tmpQ_shot) * np.sqrt(ifftSizeRx_Q) * np.exp(-1j * 2 * np.pi * lofo_phaseRx_Q)
        tmpC = ifft(tmpC) * np.sqrt(ifftSizeRx_C) * np.exp(-1j * 2 * np.pi * lofo_phaseRx_C)

        lofo_phaseRx_Q = lofo_phaseRx_Q + frqShiftRx_Q / fftSizeRx * pldRx
        lofo_phaseRx_C = lofo_phaseRx_C + frqShiftRx_C / fftSizeRx * pldRx
        rxSym_C[np.arange(ipldRx_C) + nblk * ipldRx_C] = tmpC[np.arange(ipldRx_C) + iolpRx_C // 2]
        rxSym_XQ[np.arange(ipldRx_Q) + nblk * ipldRx_Q] = tmpXQ[np.arange(ipldRx_Q) + iolpRx_Q // 2]
        rxSym_YQ[np.arange(ipldRx_Q) + nblk * ipldRx_Q] = tmpYQ[np.arange(ipldRx_Q) + iolpRx_Q // 2]
        rxSym_ele[np.arange(ipldRx_Q) + nblk * ipldRx_Q] = tmpQ_ele[np.arange(ipldRx_Q) + iolpRx_Q // 2]
        rxSym_shot[np.arange(ipldRx_Q) + nblk * ipldRx_Q] = tmpQ_shot[np.arange(ipldRx_Q) + iolpRx_Q // 2]

    useful_Xsymbol = rxSym_XQ[(olpTx_Q + iolpRx_Q) // 2:]
    useful_Ysymbol = rxSym_YQ[(olpTx_Q + iolpRx_Q) // 2:]
    useful_ele=rxSym_ele[(olpTx_Q + iolpRx_Q) // 2:]
    useful_shot=rxSym_shot[(olpTx_Q + iolpRx_Q) // 2:]

    interval = data_num_symbols + train_num_symbols
    useful_Xsymbol = useful_Xsymbol[:int(np.floor(len(useful_Xsymbol) // interval) * interval)]
    useful_Ysymbol = useful_Ysymbol[:int(np.floor(len(useful_Ysymbol) // interval) * interval)]
    useful_ele_symbol = useful_ele[:len(useful_Xsymbol)]
    useful_shot_symbol = useful_shot[:len(useful_Xsymbol)]
    DSP_symbols0 = symbol[:int(len(useful_Xsymbol) *(data_num_symbols/(data_num_symbols+train_num_symbols)))]
    train_sequence =train_sequence[:int(len(useful_Xsymbol) *(train_num_symbols/(data_num_symbols+train_num_symbols)))]




    # plt.figure()
    # plt.scatter(np.real(useful_Xsymbol), np.imag(useful_Xsymbol))
    # plt.ylabel('p')
    # plt.xlabel('x')
    # # plt.ylim(-2, 2)
    # # plt.xlim(-2, 2)
    # plt.title('Constellation of sended QAM Symbols')
    # plt.show()
    # useful_pilot = downsample_pilot_sequence
    # aa=np.abs(useful_Xsymbol)
    # plt.plot(aa[0:50])
    # plt.show()
    aa=np.sum(np.abs(useful_Xsymbol))
    bb = np.sum(np.abs(useful_Ysymbol))


    # 预先计算所有需要的索引
    total_symbols = len(DSP_symbols0)
    iter = total_symbols // data_num_symbols
    block_size = data_num_symbols + train_num_symbols

    # 预先计算所有块的起始和结束索引
    all_num1 = (np.arange(iter + 1) * block_size).astype(int)
    all_num2 = all_num1 + train_num_symbols
    all_num3 = all_num2 + data_num_symbols

    # 处理边界情况，确保不越界
    all_num2 = np.minimum(all_num2, len(useful_Xsymbol))
    all_num3 = np.minimum(all_num3, len(useful_Xsymbol))

    # 收集所有切片索引
    qpsk_slices = []
    data_slices = []

    for i in range(iter + 1):
        if all_num1[i] < all_num2[i]:  # 确保有QPSK数据
            qpsk_slices.append(slice(all_num1[i], all_num2[i]))
        if all_num2[i] < all_num3[i]:  # 确保有数据
            data_slices.append(slice(all_num2[i], all_num3[i]))

    # 一次性连接所有切片
    if qpsk_slices:
        useful_XQPSK = np.concatenate([useful_Xsymbol[s] for s in qpsk_slices])
        useful_YQPSK = np.concatenate([useful_Ysymbol[s] for s in qpsk_slices])
    else:
        useful_XQPSK = np.array([], dtype=useful_Xsymbol.dtype)
        useful_YQPSK = np.array([], dtype=useful_Ysymbol.dtype)

    if data_slices:
        useful_Xdata = np.concatenate([useful_Xsymbol[s] for s in data_slices])
        useful_Ydata = np.concatenate([useful_Ysymbol[s] for s in data_slices])
        useful_ele = np.concatenate([useful_ele_symbol[s] for s in data_slices])
        useful_shot = np.concatenate([useful_shot_symbol[s] for s in data_slices])
    else:
        useful_Xdata = np.array([], dtype=useful_Xsymbol.dtype)
        useful_Ydata = np.array([], dtype=useful_Ysymbol.dtype)
        useful_ele = np.array([], dtype=useful_ele_symbol.dtype)
        useful_shot = np.array([], dtype=useful_shot_symbol.dtype)

    # 优化 vstack 操作 - 使用预先分配的方式
    def optimized_vstack(arr1, arr2):
        """优化的垂直堆叠函数"""
        if len(arr1) == 0 or len(arr2) == 0:
            return np.array([])

        result = np.empty((2, max(len(arr1), len(arr2))), dtype=arr1.dtype)
        result[0, :len(arr1)] = arr1
        result[1, :len(arr2)] = arr2
        return result

    # 创建最终结果
    useful_QPSK = optimized_vstack(useful_XQPSK, useful_YQPSK)
    useful_data = optimized_vstack(useful_Xdata, useful_Ydata)

    # 对于 tx_QPSK 和 tx_data，如果不需要动态计算，可以预先计算
    if len(train_sequence) > 0:
        tx_QPSK = np.vstack((train_sequence, np.zeros_like(train_sequence)))
    else:
        tx_QPSK = np.array([])

    if len(DSP_symbols0) > 0:
        tx_data = np.vstack((DSP_symbols0, np.zeros_like(DSP_symbols0)))
    else:
        tx_data = np.array([])
    # tx_QPSK=train_sequence.T
    # tx_data=DSP_symbols0.T

    aa = np.sum(np.abs(useful_Xdata))


    DSP_symbols0=np.vstack((DSP_symbols0, np.zeros(len(DSP_symbols0)))).T


    # plt.figure()
    # plt.scatter(np.real(useful_XQPSK), np.imag(useful_XQPSK))
    # plt.ylabel('p')
    # plt.xlabel('x')
    # # plt.ylim(-2, 2)
    # # plt.xlim(-2, 2)
    # plt.title('Constellation of sended QAM Symbols')
    # plt.show()
    aa=1

    # useful_data0 = complex_to_real((np.abs(useful_Xdata)))
    # symbol0 = complex_to_real((np.abs(tx_data[0])))
    # cov_data = np.cov(symbol0, useful_data0)[0][1]
    # # compute <x,x>
    # auto_data = np.cov(symbol0, symbol0)[0][0]
    # #  t=<x,y>/<x,x>
    # t_data = (cov_data * np.conj(auto_data)) / (auto_data * np.conj(auto_data))
    # # t_data=1
    # # z=y-tx
    # z_data = useful_data0 - t_data * symbol0
    # snr_T0 = 10 * np.log10(np.var(np.sqrt(2) * (useful_data0 - z_data)) / np.var(z_data))
    #
    # useful_data0 = complex_to_real(((useful_QPSK[0])))
    # symbol0 = complex_to_real(((tx_QPSK[0])))
    # cov_data = np.cov(symbol0, useful_data0)[0][1]
    # # compute <x,x>
    # auto_data = np.cov(symbol0, symbol0)[0][0]
    # #  t=<x,y>/<x,x>
    # t_data = (cov_data * np.conj(auto_data)) / (auto_data * np.conj(auto_data))
    # # t_data=1
    # # z=y-tx
    # z_data = useful_data0 - t_data * symbol0
    # snr_Q0 = 10 * np.log10(np.var(np.sqrt(2) * (useful_data0 - z_data)) / np.var(z_data))


    # data_path = f"0708"
    # np.savetxt(os.path.join(data_path, f"201_data.txt"), useful_data)
    # np.savetxt(os.path.join(data_path, f"201_QPSK.txt"), useful_QPSK)
    # np.savetxt(os.path.join(data_path, f"201_Tsdata.txt"), tx_data)
    # np.savetxt(os.path.join(data_path, f"201_TsQPSK.txt"), tx_QPSK)
    # np.savetxt(os.path.join(data_path, f"201_SNU.txt"), useful_shot_symbol)
    # np.savetxt(os.path.join(data_path, f"201_ENU.txt"), useful_ele_symbol)

    # data_path = f"0708"
    # sps=4
    # useful_data = np.loadtxt(os.path.join(data_path, '201_data.txt'), dtype=complex, converters={0: parse_complex, 1: parse_complex})
    # useful_QPSK=np.loadtxt(os.path.join(data_path, '201_QPSK.txt'), dtype=complex, converters={0: parse_complex, 1: parse_complex})
    # tx_data = np.loadtxt(os.path.join(data_path, '201_Tsdata.txt'), dtype=complex, converters={0: parse_complex, 1: parse_complex})
    # tx_QPSK = np.loadtxt(os.path.join(data_path, '201_TsQPSK.txt'), dtype=complex, converters={0: parse_complex, 1: parse_complex})
    # useful_shot_symbol = np.loadtxt(os.path.join(data_path, '201_SNU.txt'), dtype=complex, converters={0: parse_complex})
    # useful_ele_symbol = np.loadtxt(os.path.join(data_path, '201_ENU.txt'), dtype=complex, converters={0: parse_complex})
    #

    # n_taps_eq = 1
    # mu = 0.1  # 步长对于跟踪性能至关重要
    # W = np.eye(2, dtype=complex)
    #
    # # AA = np.sum(np.abs(train_sequence) ** 2)
    # # BB = np.sum(np.abs(useful_XQPSK) ** 2+np.abs(useful_YQPSK) ** 2)
    # # train_sequence_nom = useful_XQPSK * np.sqrt(BB / AA)
    # # useful_YQPSK_nom=useful_YQPSK * np.sqrt(AA / BB)
    #
    # symbols_distorted = np.vstack((useful_XQPSK, useful_YQPSK)).T
    # symbols_eq = np.zeros_like(symbols_distorted)
    # # equalized_data=np.zeros_like(np.vstack((useful_data_X, useful_data_Y)).T)
    # equalized_data = np.vstack((np.array([], dtype=complex), np.array([], dtype=complex))).T
    # del_DSP_symbols = np.vstack((np.array([], dtype=complex), np.array([], dtype=complex))).T
    # symbols_eq_hat = np.vstack(
    #     (np.zeros(train_num_symbols, dtype=complex), (np.zeros(train_num_symbols, dtype=complex)))).T
    # error_history = []
    # # W_history = np.zeros((len(nom_QPSK_X), 2, 2), dtype=complex)  # 存储均衡器系数的演变
    # S_history_0 = np.array([], dtype=complex)
    # S_history_1 = np.array([], dtype=complex)
    # W_history = np.vstack((np.array([], dtype=complex), np.array([], dtype=complex))).T
    # S_history = np.vstack((np.array([], dtype=complex), np.array([], dtype=complex))).T
    # S_0_nn = np.zeros(train_num_symbols, dtype=complex)
    # S_1_nn = np.zeros(train_num_symbols, dtype=complex)
    # S_2_nn = np.zeros(train_num_symbols, dtype=complex)
    # S_3_nn = np.zeros(train_num_symbols, dtype=complex)
    # S_0_TR = np.array([], dtype=complex)
    # S_1_TR = np.array([], dtype=complex)
    # S_2_TR = np.array([], dtype=complex)
    # S_3_TR = np.array([], dtype=complex)
    #
    # W[0, 0] = 1
    # W[1, 1] = 1
    # add = np.zeros_like(W)
    # d_symbols = np.vstack((train_sequence, np.zeros(len(train_sequence)))).T  # 理想参考符号
    #
    # # d_symbols=train_sequence
    #
    # for n in range(0, int(iter) - 1):
    #     y_tapped = symbols_distorted[n * train_num_symbols - n_taps_eq + 1: (n + 1) * train_num_symbols, :]
    #     q_tapped = np.vstack((useful_Xdata, useful_Ydata)).T[
    #                n * data_num_symbols - n_taps_eq + 1: (n + 1) * data_num_symbols, :]
    #     d_symbols_trapped = d_symbols[n * train_num_symbols - n_taps_eq + 1: (n + 1) * train_num_symbols, :]
    #     # b. 计算均衡器输出 x_hat(n)
    #     # x_hat = np.einsum('kij,ki->j', W, y_tapped)
    #     for nn in range(train_num_symbols):
    #         aa = np.abs(np.abs(y_tapped[nn, 1])) ** 2
    #         S_0_nn[nn] = np.abs(y_tapped[nn, 0]) ** 2 + np.abs(y_tapped[nn, 1]) ** 2
    #         S_1_nn[nn] = np.abs(y_tapped[nn, 0]) ** 2 - np.abs(y_tapped[nn, 1]) ** 2
    #         S_2_nn[nn] = 2 * np.real(y_tapped[nn, 0].conj() * y_tapped[nn, 1])
    #         S_3_nn[nn] = 2 * np.imag(y_tapped[nn, 0].conj() * y_tapped[nn, 1])
    #         y_n = y_tapped[nn, :]
    #         # x_hat = W.conj().T @ y_n
    #         x_hat = y_n @ W.conj()
    #         d = d_symbols_trapped[nn, :]
    #         e = d - x_hat
    #         symbols_eq_hat[nn, :] = x_hat
    #         error_history.append(np.linalg.norm(e) ** 2)
    #         # LMS更新规则不变
    #         # W += mu * np.outer( e.conj(),y_n)
    #         add=add+np.outer(e.conj(),y_n)
    #         # W += mu * np.outer(y_n, e.conj())
    #         # W_history = np.concatenate((W_history, W.conj().T))
    #         # U, S, Vt = np.linalg.svd(W)
    #         # S_history_0 = np.concatenate((S_history_0, [np.real(S[0])]))
    #         # S_history_1 = np.concatenate((S_history_1, [np.real(S[1])]))
    #         # W_quantum = W / (S[0])
    #         # W_norm = W_quantum
    #         # U, S0, Vt = np.linalg.svd(W_quantum)
    #         aa = 0
    #     W += mu * add
    #     add=np.zeros_like(W)
    #     W_history = np.concatenate((W_history, W.conj().T))
    #     U, S, Vt = np.linalg.svd(W)
    #     S_history_0 = np.concatenate((S_history_0, [np.real(S[0])]))
    #     S_history_1 = np.concatenate((S_history_1, [np.real(S[1])]))
    #     W_quantum = W / (S[0])
    #     W_norm = W_quantum
    #     U, S0, Vt = np.linalg.svd(W_quantum)
    #
    #     symbols_eq[n * train_num_symbols - n_taps_eq + 1: (n + 1) * train_num_symbols, :] = symbols_eq_hat
    #     aa = np.abs(symbols_eq[n * train_num_symbols - n_taps_eq + 1, 1]) ** 2
    #     # S_0_TR = np.concatenate(S_0_TR,[np.sum(S_0_nn)])
    #     # S_1_TR = np.concatenate(S_1_TR,[np.sum(S_1_nn)])
    #     # S_2_TR = np.concatenate(S_2_TR,[np.sum(S_2_nn)])
    #     # S_3_TR = np.concatenate(S_3_TR,[np.sum(S_3_nn)])
    #     S_0_TR = np.append(S_0_TR, np.sum(S_0_nn) / len(S_0_nn))
    #     S_1_TR = np.append(S_1_TR, np.sum(S_1_nn) / len(S_1_nn))
    #     S_2_TR = np.append(S_2_TR, np.sum(S_2_nn) / len(S_2_nn))
    #     S_3_TR = np.append(S_3_TR, np.sum(S_3_nn) / len(S_3_nn))
    #
    #     current_equalized_data = q_tapped @ W_quantum.conj()
    #     Vxx = abs(1 - abs(W_norm[0, 0]) ** 2 - abs(W_norm[1, 0]) ** 2)
    #     Vyy = abs(1 - abs(W_norm[1, 1]) ** 2 - abs(W_norm[0, 1]) ** 2)
    #     Myx = W_norm[0, 1] * np.conj(W_norm[0, 0]) + W_norm[1, 1] * np.conj(W_norm[1, 0])
    #     Vxy = -np.conj(Myx)
    #     SENU = np.var(complex_to_real(useful_ele_symbol[4000:]))
    #     ANx = np.random.randn(len(current_equalized_data[:, 0])) * np.sqrt(SENU) + 1j * np.random.randn(
    #         len(current_equalized_data[:, 0])) * np.sqrt(SENU)
    #     ANy = np.random.randn(len(current_equalized_data[:, 1])) * np.sqrt(SENU) + 1j * np.random.randn(
    #         len(current_equalized_data[:, 1])) * np.sqrt(SENU)
    #     TNx = np.sqrt(Vxx) * ANx
    #     TNy = np.sqrt(abs(Vyy - abs(Vxy) ** 2 / (Vxx + 1e-20))) * ANy + np.conj(Vxy) / np.sqrt(Vxx + 1e-20) * ANx
    #     current_equalized_data[:, 0] += TNx
    #     current_equalized_data[:, 1] += TNy
    #
    #     equalized_data = np.concatenate((equalized_data, current_equalized_data))
    #     Vxx = abs(1 - abs(W_norm[0, 0]) ** 2 - abs(W_norm[1, 0]) ** 2)
    #     Vyy = abs(1 - abs(W_norm[1, 1]) ** 2 - abs(W_norm[0, 1]) ** 2)
    #     Myx = W_norm[0, 1] * np.conj(W_norm[0, 0]) + W_norm[1, 1] * np.conj(W_norm[1, 0])
    #     Vxy = -np.conj(Myx)
    #     del_DSP_symbols = np.concatenate(
    #         (del_DSP_symbols, DSP_symbols0[(n * data_num_symbols): (n + 1) * data_num_symbols]))
    #
    # # plt.plot(S_0_TR)
    # # plt.plot(S_1_TR / S_0_TR, label='S1')
    # # plt.plot(S_2_TR / S_0_TR, label='S2')
    # # plt.plot(S_3_TR / S_0_TR, label='S3')
    # # plt.legend()
    # # plt.show()
    # # fig = plt.figure(figsize=(18, 12))
    # # gs = fig.add_gridspec(3, 4)
    # # ax7 = fig.add_subplot(gs[0:2, 2:])
    # # ax7.set_title('LMS Error Convergence')
    # # # 对MSE进行平滑处理以便观察趋势
    # # smoothed_mse = np.convolve(np.array(error_history), np.ones(100) / 100, mode='valid')
    # # ax7.plot(smoothed_mse)
    # # ax7.set_xlabel('Symbol Index (x100 for smoothing window)')
    # # ax7.set_ylabel('Mean Squared Error (log scale)')
    # # ax7.set_yscale('log')
    # # ax7.grid(True)
    # # plt.show()
    #
    #
    # equalized_data_x = equalized_data[:, 0]
    # del_DSP_symbols_x = del_DSP_symbols[:, 0]

    #
    # #
    n_taps_eq = 1
    mu = 0.01# 步长对于跟踪性能至关重要
    W = np.eye(2, dtype=complex)

    symbols_distorted = np.vstack((useful_XQPSK, useful_YQPSK)).T
    symbols_eq = np.zeros_like(symbols_distorted)
    # equalized_data=np.zeros_like(np.vstack((useful_data_X, useful_data_Y)).T)
    equalized_data = np.vstack((np.array([], dtype=complex), np.array([], dtype=complex))).T
    del_DSP_symbols = np.vstack((np.array([], dtype=complex), np.array([], dtype=complex))).T
    symbols_eq_hat = np.vstack(
        (np.zeros(train_num_symbols, dtype=complex), (np.zeros(train_num_symbols, dtype=complex)))).T
    error_history = []
    # W_history = np.zeros((len(nom_QPSK_X), 2, 2), dtype=complex)  # 存储均衡器系数的演变
    S_history_0 = np.array([], dtype=complex)
    S_history_1 = np.array([], dtype=complex)
    W_history = np.vstack((np.array([], dtype=complex), np.array([], dtype=complex))).T
    S_history = np.vstack((np.array([], dtype=complex), np.array([], dtype=complex))).T
    S_0_nn=np.zeros(train_num_symbols, dtype=complex)
    S_1_nn = np.zeros(train_num_symbols, dtype=complex)
    S_2_nn = np.zeros(train_num_symbols, dtype=complex)
    S_3_nn = np.zeros(train_num_symbols, dtype=complex)
    S_0_TR=np.array([], dtype=complex)
    S_1_TR = np.array([], dtype=complex)
    S_2_TR = np.array([], dtype=complex)
    S_3_TR = np.array([], dtype=complex)

    W[0, 0] = 1
    W[1, 1] = 1
    d_symbols = np.vstack((train_sequence, np.zeros(len(train_sequence)))).T  # 理想参考符号
    for n in range(0, int(iter) - 1):
        y_tapped = symbols_distorted[n * train_num_symbols - n_taps_eq + 1: (n + 1) * train_num_symbols, :]
        q_tapped = np.vstack((useful_Xdata, useful_Ydata)).T[
                   n * data_num_symbols - n_taps_eq + 1: (n + 1) * data_num_symbols, :]
        d_symbols_trapped = d_symbols[n * train_num_symbols - n_taps_eq + 1: (n + 1) * train_num_symbols, :]
        # b. 计算均衡器输出 x_hat(n)
        # x_hat = np.einsum('kij,ki->j', W, y_tapped)
        for nn in range(train_num_symbols):
            aa = np.abs(np.abs(y_tapped[nn, 1])) ** 2
            S_0_nn[nn] = np.abs(y_tapped[nn, 0]) ** 2 + np.abs(y_tapped[nn, 1]) ** 2
            S_1_nn[nn]=np.abs(y_tapped[nn,0])**2-np.abs(y_tapped[nn,1])**2
            S_2_nn[nn]= 2*np.real(y_tapped[nn,0].conj()*y_tapped[nn,1])
            S_3_nn[nn]= 2*np.imag(y_tapped[nn,0].conj()*y_tapped[nn,1])
            y_n = y_tapped[nn, :]
            # x_hat = W.conj().T @ y_n
            x_hat = y_n @ W.conj()
            d = d_symbols_trapped[nn, :]
            e = d - x_hat
            # LMS更新规则不变
            # W += mu * np.outer( e.conj(),y_n)
            W += mu * np.outer(y_n, e.conj())
            symbols_eq_hat[nn, :] = x_hat
            error_history.append(np.linalg.norm(e) ** 2)

            U, S, Vt = np.linalg.svd(W)

            S_history_0 = np.concatenate((S_history_0, [np.real(S[0])]))
            S_history_1 = np.concatenate((S_history_1, [np.real(S[1])]))
            W_quantum=W/(S[0])
            W_history = np.concatenate((W_history, W.conj().T))
            W_norm=W_quantum
            U, S0, Vt = np.linalg.svd(W_quantum)


        symbols_eq[n * train_num_symbols - n_taps_eq + 1: (n + 1) * train_num_symbols, :] = symbols_eq_hat
        S_0_TR = np.append(S_0_TR, np.sum(S_0_nn)/len(S_0_nn))
        S_1_TR = np.append(S_1_TR, np.sum(S_1_nn)/len(S_1_nn))
        S_2_TR = np.append(S_2_TR, np.sum(S_2_nn)/len(S_2_nn))
        S_3_TR =np.append(S_3_TR,np.sum(S_3_nn)/len(S_3_nn))

        current_equalized_data = q_tapped @ W_quantum.conj()
        Vxx = abs(1 - abs(W_norm[0, 0]) ** 2 - abs(W_norm[1, 0]) ** 2)
        Vyy = abs(1 - abs(W_norm[1, 1]) ** 2 - abs(W_norm[0, 1]) ** 2)
        Myx = W_norm[0, 1] * np.conj(W_norm[0, 0]) + W_norm[1, 1] * np.conj(W_norm[1, 0])
        Vxy = -np.conj(Myx)
        SENU = np.var(complex_to_real(useful_shot_symbol[4000:]))
        ANx = np.random.randn(len(current_equalized_data[:, 0])) * np.sqrt(SENU) + 1j * np.random.randn(
            len(current_equalized_data[:, 0])) * np.sqrt(SENU)
        ANy = np.random.randn(len(current_equalized_data[:, 1])) * np.sqrt(SENU) + 1j * np.random.randn(
            len(current_equalized_data[:, 1])) * np.sqrt(SENU)
        TNx = np.sqrt(Vxx) * ANx
        TNy = np.sqrt(abs(Vyy - abs(Vxy) ** 2 / (Vxx + 1e-20))) * ANy + np.conj(Vxy) / np.sqrt(Vxx + 1e-20) * ANx
        current_equalized_data[:, 0] += TNx
        current_equalized_data[:, 1] += TNy

        equalized_data = np.concatenate((equalized_data, current_equalized_data))
        Vxx = abs(1 - abs(W_norm[0, 0]) ** 2 - abs(W_norm[1, 0]) ** 2)
        Vyy = abs(1 - abs(W_norm[1, 1]) ** 2 - abs(W_norm[0, 1]) ** 2)
        Myx = W_norm[0, 1] * np.conj(W_norm[0, 0]) + W_norm[1, 1] * np.conj(W_norm[1, 0])
        Vxy = -np.conj(Myx)
        del_DSP_symbols = np.concatenate(
            (del_DSP_symbols, DSP_symbols0[(n * data_num_symbols): (n + 1) * data_num_symbols]))
    # plt.plot(np.abs(W_history[:,0][::2]))
    # plt.plot(np.abs(W_history[:,1][::2]))
    # plt.show()
    #
    # plt.plot(S_0_TR)
    # plt.plot(S_1_TR/S_0_TR,label='S1')
    # plt.plot(S_2_TR/S_0_TR,label='S2')
    # plt.plot(S_3_TR/S_0_TR,label='S3')
    # plt.legend()
    # plt.show()
    # fig = plt.figure(figsize=(18, 12))
    # gs = fig.add_gridspec(3, 4)
    # ax7 = fig.add_subplot(gs[0:2, 2:])
    # ax7.set_title('LMS Error Convergence')
    # # 对MSE进行平滑处理以便观察趋势
    # smoothed_mse = np.convolve(np.array(error_history), np.ones(100) / 100, mode='valid')
    # ax7.plot(smoothed_mse)
    # ax7.set_xlabel('Symbol Index (x100 for smoothing window)')
    # ax7.set_ylabel('Mean Squared Error (log scale)')
    # ax7.set_yscale('log')
    # ax7.grid(True)
    # plt.show()

    equalized_data_x = equalized_data[:, 0]
    del_DSP_symbols_x = del_DSP_symbols[:, 0]


    #
    # equalized_data_x = correct_noise_data(
    #     useful_Xdata,
    #     train_sequence,
    #     # np.tile(train_sequence,  int(iter+1)),
    #     useful_XQPSK,
    #     0,
    #     adc_rate,
    #     filter_size=pilot_phase_filtering_size,
    #     interval=iter,
    #     DSP_data=train_sequence
    # )
    # del_DSP_symbols_x = tx_data[0]

    # equalized_data_y = correct_noise_data(
    #     useful_Ydata,
    #     train_sequence[:,1],
    #     # np.tile(train_sequence,  int(iter+1)),
    #     useful_YQPSK,
    #     0,
    #     adc_rate,
    #     filter_size=pilot_phase_filtering_size,
    #     interval=iter,
    #     DSP_data=train_sequence
    # )
    # del_DSP_symbols_y=tx_data[1]

    # symbols_eq[:, 0]
    # d_symbols[:, 0]
    useful_data = complex_to_real((np.abs(useful_XQPSK)))
    symbol = complex_to_real((np.abs(train_sequence)))
    cov_data = np.cov(symbol, useful_data)[0][1]
    # compute <x,x>
    auto_data = np.cov(symbol, symbol)[0][0]
    #  t=<x,y>/<x,x>
    t_data = (cov_data * np.conj(auto_data)) / (auto_data * np.conj(auto_data))
    # t_data=1
    # z=y-tx
    z_data = useful_data - t_data * symbol
    snr_Ps0 = 10 * np.log10(np.var(np.sqrt(2) * (useful_data - z_data)) / np.var(z_data))
    useful_data = complex_to_real(((useful_XQPSK)))
    symbol = complex_to_real(((train_sequence)))
    cov_data = np.cov(symbol, useful_data)[0][1]
    # compute <x,x>
    auto_data = np.cov(symbol, symbol)[0][0]
    #  t=<x,y>/<x,x>
    t_data = (cov_data * np.conj(auto_data)) / (auto_data * np.conj(auto_data))
    # t_data=1
    # z=y-tx
    z_data = useful_data - t_data * symbol
    snr_Ps = 10 * np.log10(np.var(np.sqrt(2) * (useful_data - z_data)) / np.var(z_data))
    # aa = np.sum((equalized_data_x)**2)
    # bb = np.sum((useful_Xdata[:len(equalized_data_x)])**2)
    useful_data = complex_to_real((equalized_data_x))
    symbol = complex_to_real((del_DSP_symbols_x))
    cov_data = np.cov(symbol, useful_data)[0][1]
    # compute <x,x>
    auto_data = np.cov(symbol, symbol)[0][0]
    #  t=<x,y>/<x,x>
    t_data = (cov_data * np.conj(auto_data)) / (auto_data * np.conj(auto_data))
    # t_data=1
    # z=y-tx
    z_data = useful_data - t_data * symbol
    snr_Q = 10 * np.log10(np.var(np.sqrt(2) * (useful_data - z_data)) / np.var(z_data))
    aa=5
    bb=13
    data_blocks_eq = equalized_data_x.reshape(-1, data_num_symbols)
    data_blocks_dsp = del_DSP_symbols_x.reshape(-1, data_num_symbols)
    trimmed_blocks_x = data_blocks_eq[:, aa:-aa]
    trimmed_blocks_dsp = data_blocks_dsp[:, aa:-aa]
    equalized_data_x_0 = trimmed_blocks_x.flatten()
    del_DSP_symbols_x_0 = trimmed_blocks_dsp.flatten()
    return equalized_data_x_0, del_DSP_symbols_x_0, useful_ele_symbol, useful_shot_symbol


def dual_dsp_bob_shared_clock_unshared_lo_sig_modified(

        sequence: np.ndarray,
        useful_data: np.ndarray,
        pilot_sequence: np.ndarray,
        train_sequence: np.ndarray,
        symbol: np.ndarray,
        symbol_rate: float,
        C_DSP_symbols: np.ndarray,
        C_symbol_rate: float,
        C_roll_off: float,
        C_frequencies: float,
        alice_photon_number: float,
        dac_rate: float,
        adc_rate: float,
        data_num_symbols: int,
        train_num_symbols: int,
        iter: int,
        roll_off: float,
        frequency_shift: float,
        zc_length: int,
        zc_root: int,
        zc_rate: float,
        Qtone_filtering_cutoff: float,
        Ctone_filtering_cutoff: float,
        Ptone_filtering_cutoff: float,
        process_subframes: bool,
        subframe_length: int,
        fir_size: int,
        excl=None,
        pilot_phase_filtering_size: int = 0,
        schema: DetectionSchema = SINGLE_POLARISATION_RF_HETERODYNE,
        debug: bool = False,
        electronic_sequence: Optional[np.ndarray] = None,
        electronic_shot_sequence: Optional[np.ndarray] = None,
        _freq_out=None,
        _freq_only=False,
        _tr_2nd_en=True,
        _injected_phase_ui=0.0,
        _injected_frequency_difference_ppm=0.0,
) -> Tuple[Optional[List[np.ndarray]], Optional[List[np.ndarray]], Optional[List[np.ndarray]], Optional[float]]:
    """
    DSP in the case of a shared clock and an unshared local oscillator.

    This simplifies the DSP, since there is no clock difference.

    Args:
        data (np.ndarray): data after the QKD system on which to apply the DSP.
        pilot_sequence(np.ndarray): pilot data after the QKD system.
        train_sequence(np.ndarray): train sequence after the Txdsp.
        symbol(np.ndarray): Original quantum symbol,it is only used to calculate the signal-to-noise ratio, not for the RxDSP process.
        symbol_rate (float): symbol rate in Symbols per second.
        alice_photon_number (float): Alice average photon number.
        dac_rate (float): DAC rate in Hz.
        adc_rate (float): ADC rate in Hz.
        data_num_symbols (int): number of sent symbols per group.
        train_num_symbols: number of train data to generate per group.
        iter(int): The number of groups.
        roll_off (float): roll off value for the RRC filter
        frequency_shift (float): frequency shift of the quantum data in Hz.
        zc_length (int): length of the Zadoff-Chu sequence.
        zc_root (int): root of the Zadoff-Chu sequence.
        zc_rate (float): rate of the Zadoff-Chu sequence.
        Qtone_filtering_cutoff (float): cutoff for the FIR filter for the quantum signal filtering, in Hz.
        Ptone_filtering_cutoff (float): cutoff for the FIR filter for the pilot filtering, in Hz.
        process_subframes (bool, optional): if the data should be processed at subframes. Defaults to False.
        subframe_length (int, optional): if the previous parameter is True, the length, in samples, of the subframe. Defaults to 0.
        fir_size (int, optional): FIR size. Defaults to 500.
        excl (Optional[List[Tuple[float, float]]], optional): exclusion zones for the research of pilots (i.e. frequencies where we are sure the pilots are not), given as a list of tuples of float, each elements defining excluded segment (start frequency, stop frequency).
        pilot_phase_filtering_size (int, optional): Size of the uniformed filter to apply to the phase of the recovered pilots for correction. Defaults to 0.
        schema (DetectionSchema, optional): detection schema to use for the DSP. Defaults to qosst_core.schema.emission.SINGLE_POLARISATION_RF_HETERODYNE.
        debug (bool, optional): wether to return a debug dict. Defaults to False.
        electronic_sequence (bool, optional): electronic noise sequence. Defaults to none.
        electronic_shot_sequence(bool, optional): totol noise sequence. Defaults to none.
    Returns:
        Tuple[Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray]]: array of symbols, electronic_DSP_symbols,electronic_shot_DSP_symbols.
    """
    logger.warning("Using untested DSP.")
    logger.info("Starting DSP with shared clock and unshared local oscillator.")
    logger.warning("This is specialized DSP that was less tested than the general DSP.")

    if schema != SINGLE_POLARISATION_RF_HETERODYNE:
        logging.critical(
            "This specialized DSP was not intended for another schema than SINGLE_POLARISATION_RF_HETERODYNE. Aborting."
        )
        return None, None, None

    if debug:
        logger.info("Debug mode is on.")
        dsp_debug = DSPDebug()
    else:
        dsp_debug = None
    # fig, (ax1, ax2) = plt.subplots(2, 1, layout='constrained')
    # ax1.psd(useful_data, 512, adc_rate, color='red')
    # ax1.set_ylabel("quantum")
    # # ax2.psd(electronic_sequence, 512, adc_rate, color='red')
    # # ax2.set_ylabel("electronic")
    # # ax3.psd(electronic_shot_sequence, 512, adc_rate, color='red')
    # # ax3.set_ylabel("totol")
    # ax2.psd(pilot_sequence, 512, adc_rate, color='red')
    # ax2.set_ylabel("pilot")
    # ax1.set_ylim(-140, -110)
    # ax2.set_ylim(-140, -90)
    # # ax3.set_ylim(-200, -90)
    # # ax4.set_ylim(-200, -90)
    # plt.show()
    # plt.figure()
    # plt.scatter(np.real(pilot_sequence), np.imag(pilot_sequence))
    # plt.ylabel('p')
    # plt.xlabel('x')
    # # plt.ylim(-2, 2)
    # # plt.xlim(-2, 2)
    # plt.title('Constellation of pilot with fast-fading phase')
    # plt.show()
    # fig, ax1 = plt.subplots(1, 1, layout='constrained')
    # ax1.psd(useful_data, 512, 5e9, color='r', linewidth=2)
    # plt.show()

    # 将DSP数据映射到IQ调制器上
    # symbol = complex_to_real(symbol)
    # aa = np.sqrt(2 * alice_photon_number / np.var(np.real(symbol))) * np.real(symbol)
    # alice_IQ_symbols = complex_to_real(np.sqrt(2 * alice_photon_number / np.var(symbol)) * symbol)

    P_fre_min =1.7e9
    P_fre_max = 2.1e9
    # 找pilot的中心频率
    f_pilot_center = find_center_freq(pilot_sequence, adc_rate, P_fre_min, P_fre_max, excl, PQ=True)

    # 将pilot中频调制恢复到基频
    useful_data_ori=useful_data
    downfreq_Xdata_sequence = downfreq(useful_data_ori, adc_rate, f_pilot_center, int(frequency_shift),fir_size, symbol_rate*(1+roll_off)*1)
    downfreq_XPT_sequence = downfreq(useful_data_ori, adc_rate, f_pilot_center, int(0), fir_size,
                                     Ptone_filtering_cutoff)
    downfreq_Ydata_sequence = downfreq(pilot_sequence, adc_rate, f_pilot_center,
                                       int(frequency_shift), fir_size, symbol_rate*(1+roll_off)*1)
    # downfreq_data_sequence = downfreq(useful_data_ori, adc_rate, f_pilot_center,
    #                                   int( frequency_shift), fir_size, 0.7e9)
    downfreq_pilot_sequence = downfreq_pilot(pilot_sequence, adc_rate, f_pilot_center,0, fir_size, Ptone_filtering_cutoff)
    downfreq_zc_sequence= downfreq(useful_data, adc_rate, f_pilot_center-1.7e9, 0,fir_size, 0.3e9)
    # downfreq_pilot_sequence=downfreq_XPT_sequence
    # fig, (ax1,ax2) = plt.subplots(2, 1, layout='constrained')
    # ax1.psd(downfreq_pilot_sequence, 512, 5e9, color='r', linewidth=2)
    # ax2.psd(downfreq_zc_sequence, 512, 5e9, color='r', linewidth=2)
    # ax1.set_ylim(-170, -90)
    # ax2.set_ylim(-170, -90)
    # plt.show()
    # # 信号找头
    downsample0 = adc_rate / symbol_rate
    # # 下采样前zc找头

    # plt.scatter(np.real(downfreq_pilot_sequence[0:int(len(downfreq_pilot_sequence)/2)]), np.imag(downfreq_pilot_sequence[0:int(len(downfreq_pilot_sequence)/2)]))
    # plt.ylabel('p')
    # plt.xlabel('x')
    # # plt.ylim(-2, 2)
    # # plt.xlim(-2, 2)
    # plt.title('Constellation of sended QAM Symbols')
    # plt.show()
    # 所需要的量子信号的总数量812319 -0.039
    # snr_Q
    downfreq_data_sequence0 = downfreq_zc_sequence[0:int(1e7)]
    # plt.plot(downfreq_data_sequence0)
    # plt.show()
    downfreq_data_sequence0=np.concatenate((np.zeros(200000),downfreq_data_sequence0))
    NUM_up = int(data_num_symbols * iter + train_num_symbols * (iter )) * downsample0
    if zc_rate == 0:
        zc_rate = dac_rate
    # 通过zc找到头尾
    begin_zc, end_zc = synchronisation_zc(
        downfreq_data_sequence0,
        zc_root,
        zc_length,
        resample=adc_rate / zc_rate,
    )

    # end_zc=1248211
    # zc的尾是信号的头
    begin_data = int(end_zc)
    # begin_data = int(end_zc - 400000)
    # begin_data = int(end_zc + 400000)
    # begin_data = int(end_zc + 400000)
    end_data = int(begin_data + NUM_up)
    # aa=electronic_sequence[0:int(15e6)]
    downfreq_electronic_sequence = downfreq(electronic_sequence[-len(electronic_shot_sequence):], adc_rate,f_pilot_center,frequency_shift, fir_size,
                                            symbol_rate*(1+roll_off)*1)
    downfreq_electronic_shot_sequence = downfreq(electronic_shot_sequence, adc_rate, f_pilot_center,frequency_shift, fir_size,
                                                 symbol_rate*(1+roll_off)*1)



    # downfreq_data_sequence = downfreq(useful_data, adc_rate, f_pilot_center-frequency_shift, fir_size, 2e9)
    downfreq_Xdata_sequence = downfreq_Xdata_sequence[begin_data:end_data]
    downfreq_XPT_sequence=downfreq_XPT_sequence[begin_data:end_data]
    downfreq_Ydata_sequence = downfreq_Ydata_sequence[begin_data:end_data]
    downfreq_electronic_sequence = downfreq_electronic_sequence[begin_data:end_data]
    downfreq_pilot_sequence = downfreq_pilot_sequence[begin_data:end_data]
    downfreq_electronic_shot_sequence = downfreq_electronic_shot_sequence[begin_data:end_data]
    # data0 = np.var(downfreq_data_sequence)
    # sequence=sequence[1+end_zc-begin_zc+200000:len(sequence)-1]-np.sqrt(4) * np.exp(
    #         1j * 2 * np.pi * np.arange(sequence[1+end_zc-begin_zc+200000:len(sequence)-1].shape[0]) * 0.3e9 / adc_rate)
    # sequence = sequence[1 + end_zc - begin_zc + 200000:len(sequence) - 1]
    # fig, (ax1,ax2) = plt.subplots(2, 1, layout='constrained')
    # ax1.psd(downfreq_pilot_sequence, 512, 5e9, color='r', linewidth=2)
    # ax2.psd(downfreq_Xdata_sequence, 512, 5e9, color='r', linewidth=2)
    # ax1.set_ylim(-200, -90)
    # ax2.set_ylim(-200, -90)
    # plt.show()
    # plt.scatter(np.real(downfreq_pilot_sequence[0:int(len(downfreq_pilot_sequence) / 2)]),
    #             np.imag(downfreq_pilot_sequence[0:int(len(downfreq_pilot_sequence) / 2)]))
    # plt.ylabel('p')
    # plt.xlabel('x')
    # # plt.ylim(-2, 2)
    # # plt.xlim(-2, 2)
    # plt.title('Constellation of sended QAM Symbols')
    # plt.show()


    # 补快变相位噪声
    subframe_XIdata = np.real(downfreq_Xdata_sequence)
    subframe_XQdata = np.imag(downfreq_Xdata_sequence)
    pilot_Idata = np.real(downfreq_pilot_sequence)
    pilot_Qdata = np.imag(downfreq_pilot_sequence)

    subframe_after_XIdata = (subframe_XIdata * pilot_Idata + subframe_XQdata * pilot_Qdata) / (np.abs(downfreq_pilot_sequence))
    subframe_after_XQdata = (subframe_XIdata * pilot_Qdata - subframe_XQdata * pilot_Idata) / (np.abs(downfreq_pilot_sequence))
    subframe_after_Xdata = subframe_after_XIdata -1j * subframe_after_XQdata

    subframe_YIdata = np.real(downfreq_Ydata_sequence)
    subframe_YQdata = np.imag(downfreq_Ydata_sequence)
    pilot_Idata = np.real(downfreq_pilot_sequence)
    pilot_Qdata = np.imag(downfreq_pilot_sequence)

    subframe_after_YIdata = (subframe_YIdata * pilot_Idata + subframe_YQdata * pilot_Qdata) / (
        np.abs(downfreq_pilot_sequence))
    subframe_after_YQdata = (subframe_YIdata * pilot_Qdata - subframe_YQdata * pilot_Idata) / (
        np.abs(downfreq_pilot_sequence))
    subframe_after_Ydata = subframe_after_YIdata - 1j * subframe_after_YQdata
    # pilot_after_Idata = (subframe_Idata * pilot_Idata + subframe_Qdata * pilot_Qdata) / (np.abs(downfreq_data_sequence))
    # pilot_after_Qdata = (subframe_Qdata * pilot_Idata - subframe_Idata * pilot_Qdata) / (np.abs(downfreq_data_sequence)) *8
    # pilot_after_data = pilot_after_Idata - 1j * pilot_after_Qdata
    downfreq_Xdata_sequence=subframe_after_Xdata
    downfreq_Ydata_sequence = subframe_after_Ydata

    ratioFFT = 1
    sps = 4
    fftsize = 512 * 8
    signal_EN = 1
    pt_frequency_shift = 0e9

    # MATLAB-style compensation path.  Shift the quantum band to DC before
    # anti-alias decimation, then let one X-derived PI/NCO trajectory drive
    # both X and Y through the same four-point interpolation and sample slips.
    effective_adc_rate = 2.0 * symbol_rate
    x_2sps = _baseband_resample_to_2sps(
        downfreq_Xdata_sequence,
        adc_rate=adc_rate,
        symbol_rate=symbol_rate,
        carrier_frequency=frequency_shift,
    )
    y_2sps = _baseband_resample_to_2sps(
        downfreq_Ydata_sequence,
        adc_rate=adc_rate,
        symbol_rate=symbol_rate,
        carrier_frequency=frequency_shift,
    )
    x_2sps = _inject_clock_errors_2sps(
        x_2sps,
        phase_ui=_injected_phase_ui,
        frequency_difference_ppm=_injected_frequency_difference_ppm,
    )
    y_2sps = _inject_clock_errors_2sps(
        y_2sps,
        phase_ui=_injected_phase_ui,
        frequency_difference_ppm=_injected_frequency_difference_ppm,
    )
    shot_2sps = _baseband_resample_to_2sps(
        downfreq_electronic_shot_sequence,
        adc_rate=adc_rate,
        symbol_rate=symbol_rate,
        carrier_frequency=frequency_shift,
    )
    electronic_2sps = _baseband_resample_to_2sps(
        downfreq_electronic_sequence,
        adc_rate=adc_rate,
        symbol_rate=symbol_rate,
        carrier_frequency=frequency_shift,
    )
    shot_2sps = _inject_clock_errors_2sps(
        shot_2sps,
        phase_ui=_injected_phase_ui,
        frequency_difference_ppm=_injected_frequency_difference_ppm,
    )
    electronic_2sps = _inject_clock_errors_2sps(
        electronic_2sps,
        phase_ui=_injected_phase_ui,
        frequency_difference_ppm=_injected_frequency_difference_ppm,
    )
    options = GardnerClearcodeOptions(
        reg_bit=16,
        npar=64,
        filter_type="lag",
        kp=5.41e-2,
        ki=3.82e-6,
        u_start=0.5,
        cal_delay=0,
        normalize_output=False,
    )
    (
        corrected_X,
        corrected_Y,
        corrected_shot,
        corrected_electronic,
    ), retiming = (
        godard_nco_lagrange_shared_retime(
            x_2sps,
            (y_2sps, shot_2sps, electronic_2sps),
            options=options,
            roll_off=roll_off,
        )
    )
    # Timing phase is periodic by one symbol (two samples at 2 sps).  Near a
    # phase boundary the NCO may converge to an equivalent trajectory whose
    # unwrapped value differs by an integer symbol.  Compensate that whole-
    # symbol branch before applying the deterministic one-symbol trim used by
    # this receiver, so the recovered samples retain the original frame index.
    branch_begin = max(4, int(0.05 * retiming.u_unwrapped.size))
    branch_end = max(branch_begin + 1, int(0.20 * retiming.u_unwrapped.size))
    matlab_alignment_reference = float(
        np.median(retiming.u_unwrapped[branch_begin:branch_end])
    )
    matlab_symbol_branch = int(np.floor(matlab_alignment_reference / 2.0))
    matlab_alignment_trim = 2 + 2 * matlab_symbol_branch
    if matlab_alignment_trim < 0:
        raise ValueError(
            "NCO symbol branch requires unavailable leading samples: "
            f"branch={matlab_symbol_branch}"
        )
    corrected_X = corrected_X[matlab_alignment_trim:]
    corrected_Y = corrected_Y[matlab_alignment_trim:]
    corrected_shot = corrected_shot[matlab_alignment_trim:]
    corrected_electronic = corrected_electronic[matlab_alignment_trim:]
    # lineareq_QP_DualPol consumes complete overlap-FFT payloads.  A physical
    # net slip of only a few samples would otherwise make it discard almost a
    # whole final payload.  Zero-pad only the missing tail samples; almost all
    # data in that recovered payload are genuine retimer output.
    matlab_fft_tail_pad = (-corrected_X.size) % fftsize
    if matlab_fft_tail_pad:
        tail = (0, int(matlab_fft_tail_pad))
        corrected_X = np.pad(corrected_X, tail)
        corrected_Y = np.pad(corrected_Y, tail)
        corrected_shot = np.pad(corrected_shot, tail)
        corrected_electronic = np.pad(corrected_electronic, tail)
    print(
        "Godard PI/NCO/Lagrange retimer: "
        f"input={retiming.input_length}, output={retiming.output_length}, "
        f"net_slip={retiming.output_length-retiming.input_length:+d}, "
        f"events={np.count_nonzero(retiming.slip_direction)}, "
        f"estimated_sfo={retiming.estimated_sfo*1e6:+.6f} ppm"
    )

    if _freq_out is not None:
        _freq_out["delta_f"] = float(retiming.estimated_sfo)
        _freq_out["delta_f_ppm"] = float(retiming.estimated_sfo * 1e6)
        _freq_out["fixed_tem_tao_samples"] = 0.0
        _freq_out["matlab_retimer_input_samples"] = int(retiming.input_length)
        _freq_out["matlab_retimer_output_samples"] = int(retiming.output_length)
        _freq_out["matlab_retimer_net_slip_samples"] = int(
            retiming.output_length - retiming.input_length
        )
        _freq_out["matlab_retimer_slip_events"] = int(
            np.count_nonzero(retiming.slip_direction)
        )
        _freq_out["matlab_retimer_alignment_trim_samples"] = int(
            matlab_alignment_trim
        )
        _freq_out["matlab_retimer_alignment_reference_samples"] = float(
            matlab_alignment_reference
        )
        _freq_out["matlab_retimer_symbol_branch"] = int(matlab_symbol_branch)
        _freq_out["matlab_retimer_fft_tail_pad_samples"] = int(
            matlab_fft_tail_pad
        )
        _freq_out["matlab_retimer_u_start"] = float(retiming.u_unwrapped[0])
        _freq_out["matlab_retimer_u_end"] = float(retiming.u_unwrapped[-1])
        _freq_out["matlab_retimer_error_rms"] = float(
            np.sqrt(np.mean(retiming.loop_error**2))
        )
        _freq_out["matlab_retimer_calibration_shared_trajectory"] = True
        _freq_out["injected_phase_ui"] = float(_injected_phase_ui)
        _freq_out["injected_frequency_difference_ppm"] = float(
            _injected_frequency_difference_ppm
        )

    if debug:
        plt.figure(figsize=(10, 5))
        plt.plot(retiming.u_unwrapped, color="tab:blue", linewidth=1.2)
        plt.xlabel("64-sample MATLAB clock group")
        plt.ylabel("Unwrapped NCO phase [2-sps sample]")
        plt.title("Gardner clearcode3promax dynamic retiming trajectory")
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.show()

    if _freq_only:
        return None

    # The dynamic retimer has already corrected both timing phase and SFO.
    # Disable the downstream fixed FFT delay to avoid double compensation.
    useful_symbol, PT_symbol = lineareq_QP_DualPol(
        signal_EN,
        np.vstack((corrected_X, corrected_Y)),
        fftsize,
        2,
        effective_adc_rate,
        symbol_rate,
        roll_off,
        0.0,
        pt_frequency_shift,
        _freq_out=None,
        _tr_2nd_en=False,
        _fixed_tem_tao=0.0,
    )

    useful_Xsymbol=useful_symbol[0,:]
    useful_Ysymbol = useful_symbol[1, :]

    # useful_Xsymbol = lineareq(signal_EN,
    #                                                downfreq_Xdata_sequence,
    #                                                fftsize, sps, adc_rate, symbol_rate,
    #                                                roll_off, frequency_shift)
    # useful_Ysymbol = lineareq(signal_EN,
    #                                                downfreq_Ydata_sequence,
    #                                                fftsize, sps, adc_rate, symbol_rate,
    #                                                roll_off, frequency_shift)
    # useful_Xsymbol, PT_Xsymbol = lineareq_QP(signal_EN,
    #                                                downfreq_Xdata_sequence,
    #                                                fftsize, sps, adc_rate, symbol_rate,
    #                                                roll_off, frequency_shift, pt_frequency_shift)
    # useful_Ysymbol, PT_Ysymbol = lineareq_QP(signal_EN,
    #                                          downfreq_Ydata_sequence,
    #                                          fftsize, sps, adc_rate, symbol_rate,
    #                                          roll_off, frequency_shift, pt_frequency_shift)

    signal_EN = 0
    useful_shot_symbolX = lineareq(
        signal_EN,
        corrected_shot,
        fftsize,
        2,
        effective_adc_rate,
        symbol_rate,
        roll_off,
        0.0,
    )
    useful_ele_symbolX = lineareq(
        signal_EN,
        corrected_electronic,
        fftsize,
        2,
        effective_adc_rate,
        symbol_rate,
        roll_off,
        0.0,
    )


    interval = data_num_symbols + train_num_symbols
    useful_Xsymbol = useful_Xsymbol[:int(np.floor(len(useful_Xsymbol) // interval) * interval)]
    useful_Ysymbol = useful_Ysymbol[:int(np.floor(len(useful_Ysymbol) // interval) * interval)]
    useful_ele_symbol = useful_ele_symbolX[:len(useful_Xsymbol)]
    useful_shot_symbol = useful_shot_symbolX[:len(useful_Xsymbol)]
    DSP_symbols0 = symbol[:int(len(useful_Xsymbol) *(data_num_symbols/(data_num_symbols+train_num_symbols)))]
    train_sequence =train_sequence[:int(len(useful_Xsymbol) *(train_num_symbols/(data_num_symbols+train_num_symbols)))]

    DSP_symbols=np.vstack((DSP_symbols0, np.zeros(len(DSP_symbols0))))
    train_sequence=np.vstack((train_sequence, np.zeros(len(train_sequence))))

    # 预先计算所有需要的索引
    total_symbols = len(DSP_symbols[0, :])
    iter = total_symbols // data_num_symbols
    block_size = data_num_symbols + train_num_symbols

    # 预先计算所有块的起始和结束索引
    all_num1 = (np.arange(iter + 1) * block_size).astype(int)
    all_num2 = all_num1 + train_num_symbols
    all_num3 = all_num2 + data_num_symbols

    # 处理边界情况，确保不越界
    all_num2 = np.minimum(all_num2, len(useful_Xsymbol))
    all_num3 = np.minimum(all_num3, len(useful_Xsymbol))

    # 收集所有切片索引
    qpsk_slices = []
    data_slices = []

    for i in range(iter ):
        if all_num1[i] < all_num2[i]:  # 确保有QPSK数据
            qpsk_slices.append(slice(all_num1[i], all_num2[i]))
        if all_num2[i] < all_num3[i]:  # 确保有数据
            data_slices.append(slice(all_num2[i], all_num3[i]))

    # 一次性连接所有切片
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

    # 优化 vstack 操作 - 使用预先分配的方式
    def optimized_vstack(arr1, arr2):
        """优化的垂直堆叠函数"""
        if len(arr1) == 0 or len(arr2) == 0:
            return np.array([])

        result = np.empty((2, max(len(arr1), len(arr2))), dtype=arr1.dtype)
        result[0, :len(arr1)] = arr1
        result[1, :len(arr2)] = arr2
        return result

    # 创建最终结果

    useful_data0 = complex_to_real((useful_Xdata))
    symbol = complex_to_real((DSP_symbols[0, :]))
    cov_data = np.cov(symbol, useful_data0)[0][1]
    # compute <x,x>
    auto_data = np.cov(symbol, symbol)[0][0]
    #  t=<x,y>/<x,x>
    t_data = (cov_data * np.conj(auto_data)) / (auto_data * np.conj(auto_data))
    # t_data=1
    # z=y-tx
    z_data = useful_data0 - t_data * symbol
    snr_Ps0 = 10 * np.log10(np.var(np.sqrt(2) * (useful_data0 - z_data)) / np.var(z_data))
    aa = np.sum(np.abs(useful_Xdata))

    shot_X = np.var(complex_to_real(useful_shot_symbolX)) - np.var(complex_to_real(useful_ele_symbolX))
    shot_Y=shot_X
    # shot_Y = np.var(complex_to_real(useful_shot_symbolY)) - np.var(complex_to_real(useful_ele_symbolY))
    vel_X = np.var(complex_to_real(useful_ele_symbolX)) / shot_X
    # vel_Y = np.var(complex_to_real(useful_ele_symbolY)) / shot_Y
    vel_Y = vel_X
    vel = np.vstack((vel_X, vel_Y))
    useful_Xdata = real_to_complex(complex_to_real(useful_Xdata) / np.sqrt(shot_X))
    useful_Ydata = real_to_complex(complex_to_real(useful_Ydata) / np.sqrt(shot_Y))
    useful_XQPSK = real_to_complex(complex_to_real(useful_XQPSK) / np.sqrt(shot_X))
    useful_YQPSK = real_to_complex(complex_to_real(useful_YQPSK) / np.sqrt(shot_Y))

    useful_QPSK = optimized_vstack(useful_XQPSK, useful_YQPSK)
    useful_data = optimized_vstack(useful_Xdata, useful_Ydata)


    # ========== 2026/05/14 注释掉 MIMO 算法，改用纯 TR 输出 ==========
    tdeq = TDEQ(10, np.var(useful_shot_symbolX), np.var(useful_ele_symbolX))  # 时域均衡器
    pscr = PSCR(10)  # 相位恢复器
    equalized_data = np.empty((2, 0))  # 均衡后的数据
    del_DSP_symbols = np.empty((2, 0))  # 对应的发送符号
    equalized_ts = np.empty((2, 0))  # 均衡后的数据
    del_ts_symbols = np.empty((2, 0))
    # 功率统计（用于调试）
    # for n in range(0, int(iter) - 1):
    #     MIMO_data=useful_data[:, n * data_num_symbols: (n + 1) * data_num_symbols]
    #     MIMO_QPSK=useful_QPSK[:, n * train_num_symbols: (n + 1) * train_num_symbols]
    #     MIMO_train=train_sequence[:, n * train_num_symbols: (n + 1) * train_num_symbols]
    #     rxTD_split, rxTs_split = tdeq.run(MIMO_data, MIMO_QPSK)
    #     # rxTD_split, rxTs_split, deRot, deRot_old, phiErr = pscr.run(rxTD_split, rxTs_split, MIMO_train)
    #     tdeq.Wupd(MIMO_train, rxTs_split,MIMO_QPSK, np.zeros(2), np.zeros(2))
    #     equalized_data=np.hstack((equalized_data, rxTD_split))
    #     del_DSP_symbols=np.hstack((del_DSP_symbols, DSP_symbols[:,n * data_num_symbols: (n + 1) * data_num_symbols]))
    W_history_X = np.vstack((np.array([], dtype=complex), np.array([], dtype=complex))).T
    W_history_Y = np.vstack((np.array([], dtype=complex), np.array([], dtype=complex))).T
    W_ts_X=np.vstack((np.array([], dtype=complex), np.array([], dtype=complex))).T
    W_ts_Y=np.vstack((np.array([], dtype=complex), np.array([], dtype=complex))).T
    CR_Err=np.vstack((np.array([], dtype=complex), np.array([], dtype=complex))).T
    for n in range(0, int(iter) - 1):
        MIMO_data = useful_data[:, n * data_num_symbols: (n + 1) * data_num_symbols]
        MIMO_QPSK = useful_QPSK[:, n * train_num_symbols: (n + 1) * train_num_symbols]
        MIMO_train = train_sequence[:, n * train_num_symbols: (n + 1) * train_num_symbols]
        MIMO_train[1, :] = 0
        #
        # 1. 时域均衡：补偿信道失真
        # 注意：这里的 rxTs_split 是原始输出，我们叫它 original_eq_out
        rxTD_split_eq, original_eq_out, bb = tdeq.run(MIMO_data, MIMO_QPSK, MIMO_QPSK)

        # rxTD_split_eq=MIMO_data
        # original_eq_out=MIMO_QPSK
        # 2. MIMO更新：使用原始输出计算误差并更新均衡器系数
        #    注意：这里 poErr 和 phiErr 应该是0，因为相位问题由PSCR独立处理
        # tdeq.Wupd(MIMO_train, original_eq_out, MIMO_QPSK, np.zeros(2), np.zeros(2))

        # 3. 相位恢复：将原始均衡输出送入PSCR进行相位校正
        #    pscr.run 会就地修改它的输入，所以我们传递一个副本以保持 original_eq_out 不变
        #    或者，让 pscr.run 返回一个新数组而不是就地修改
        #    这里我们假设它返回新数组，这是更好的实践
        corrected_td, corrected_ts, deRot, deRot_old, phiErr = pscr.run(rxTD_split_eq.copy(), original_eq_out.copy(),
                                                                        MIMO_train)
        # deRot_old=np.zeros(2)
        # 4. 更新均衡器：使用相位恢复后的误差更新均衡器系数
        tdeq.Wupd_modified(MIMO_train, corrected_ts, MIMO_QPSK, deRot_old, np.zeros(2))
        # corrected_td=rxTD_split_eq
        # 5. 最终输出：这一轮的最终输出是经过相位校正的信号
        #    在你的代码中，用于拼接的应该是经过所有处理的最终信号
        #    你的 hstack 应该使用 corrected_td

        equalized_data = np.hstack((equalized_data, corrected_td))
        del_DSP_symbols = np.hstack((del_DSP_symbols, DSP_symbols[:, n * data_num_symbols: (n + 1) * data_num_symbols]))
        equalized_ts = np.hstack((equalized_ts, corrected_ts))
        del_ts_symbols = np.hstack((del_ts_symbols, train_sequence[:, n * train_num_symbols: (n + 1) * train_num_symbols]))
        W_history_X=np.vstack((W_history_X, np.vstack((tdeq.CoeQKD[0,:],tdeq.CoeQKD[1,:])).T))
        W_history_Y = np.vstack((W_history_Y, np.vstack((tdeq.CoeQKD[2,:],tdeq.CoeQKD[3,:])).T))
        W_ts_X = np.vstack((W_ts_X, np.vstack((tdeq.Coe[0, :], tdeq.Coe[1, :])).T))
        W_ts_Y = np.vstack((W_ts_Y, np.vstack((tdeq.Coe[2, :], tdeq.Coe[3, :])).T))
        # CR_Err=np.vstack((CR_Err, phiErr))
    equalized_data_x = equalized_data[0, :]
    del_DSP_symbols_x = del_DSP_symbols[0, :]
    # ========== 2026/05/14 MIMO 注释结束 ==========

    # ========== 2026/05/14 新增：直接使用 TR 输出，跳过 MIMO ==========
    # num_data = useful_data.shape[1]
    # equalized_data = useful_data
    # del_DSP_symbols = DSP_symbols[:, :num_data]
    # equalized_data_x = equalized_data[0, :]
    # del_DSP_symbols_x = del_DSP_symbols[0, :]
    # ========== 2026/05/14 新增结束 ==========
    # smoothed_mse = np.convolve(np.array(CR_Err.T[0, :]), np.ones(100) / 100, mode='valid')
    #
    # plt.plot(np.abs(smoothed_mse))
    # plt.plot(np.abs(CR_Err.T[1, :]))
    # plt.plot(np.abs(W_ts_X.T[0, :]))
    # plt.plot(np.abs(W_ts_X.T[1, :]))
    # plt.show()
    # plt.plot(np.abs(W_ts_Y.T[0, :]))
    # plt.plot(np.abs(W_ts_Y.T[1, :]))
    # plt.show()
    # plt.plot(np.abs(W_history_X.T[0,:]))
    # plt.plot(np.abs(W_history_X.T[1, :]))
    # # plt.plot(np.abs(W_history_Y.T[0, :]))
    # # plt.plot(np.abs(W_history_Y.T[1, :]))
    # plt.show()



    # equalized_data_x = correct_noise_data(
    #     useful_Xdata,
    #     train_sequence[0,:],
    #     # np.tile(train_sequence,  int(iter+1)),
    #     useful_XQPSK,
    #     0,
    #     adc_rate,
    #     filter_size=pilot_phase_filtering_size,
    #     interval=iter,
    #     DSP_data=train_sequence
    # )
    # del_DSP_symbols_x = DSP_symbols[0]

    # ========== 2026/05/14 注释掉：snr_ts 计算依赖 MIMO 中间变量 equalized_ts/del_ts_symbols，MIMO 已关闭 ==========
    # useful_data = complex_to_real((equalized_ts[0,:]))
    # symbol = complex_to_real((del_ts_symbols[0,:]))
    # cov_data = np.cov(symbol, useful_data)[0][1]
    # # compute <x,x>
    # auto_data = np.cov(symbol, symbol)[0][0]
    # #  t=<x,y>/<x,x>
    # t_data = (cov_data * np.conj(auto_data)) / (auto_data * np.conj(auto_data))
    # # t_data=1
    # # z=y-tx
    # z_data = useful_data - t_data * symbol
    # snr_ts = 10 * np.log10(np.var(np.sqrt(2) * (useful_data - z_data)) / np.var(z_data))
    # ========== 2026/05/14 注释结束 ==========
    snr_ts = 0

    useful_data = complex_to_real((equalized_data_x))
    symbol = complex_to_real((del_DSP_symbols_x))
    cov_data = np.cov(symbol, useful_data)[0][1]
    # compute <x,x>
    auto_data = np.cov(symbol, symbol)[0][0]
    #  t=<x,y>/<x,x>
    t_data = (cov_data * np.conj(auto_data)) / (auto_data * np.conj(auto_data))
    # t_data=1
    # z=y-tx
    z_data = useful_data - t_data * symbol
    snr_Q = 10 * np.log10(np.var(np.sqrt(2) * (useful_data - z_data)) / np.var(z_data))
    aa = 5
    equalized_data = process_2d_array_loop(equalized_data, data_num_symbols, aa)
    del_DSP_symbols = process_2d_array_loop(del_DSP_symbols, data_num_symbols, aa)
    if _freq_out is not None and "delta_f" not in _freq_out:
        _freq_out["delta_f"] = 0.0
    return equalized_data, del_DSP_symbols, vel, snr_Ps0



class fbrt0:
    def __init__(self, fftsize):
        self.fftsize = fftsize
        self.adc_phi = 0
        self.omega = 2 * np.pi * np.hstack(
            (np.arange(int(self.fftsize / 2)), np.arange(int(-self.fftsize / 2), 0))) / self.fftsize

    def frac_delay_comp_rx(self, fdIn, tr_tao):
        fracDly = tr_tao + self.adc_phi
        delta_phi = np.exp(1j * self.omega * fracDly)
        fdIn *= delta_phi

        return fdIn


# def lineareq_QP_DualPol(signal_EN, data_sequence, fftsize, sps, adc_rate, symbol_rate, roll_off,
#                                    frequency_shift,
#                                    PT_frequency_shift):
#     # --- 1. 数据形状标准化 ---
#     if data_sequence.ndim == 1:
#         data_sequence = data_sequence.reshape(1, -1)
#
#     num_pols = data_sequence.shape[0]  # 2
#
#     # --- 2. 参数设置 ---
#     # 【关键设置】TR 权重
#     # 如果 Y 信号很弱，建议设置 weights = [1.0, 0.0]，即完全由 X 决定时钟，Y 只是“跟随”
#     # 如果 Y 也有一定质量，可以设为 [0.8, 0.2] 等
#     tr_weights = np.array([1.0, 0.0])
#
#     pt_freq_offset = 200e3
#     ratioFFT = 1
#     downsample0 = int(adc_rate / symbol_rate)
#
#     # --- 尺寸计算 (保持不变) ---
#     buswidth = int(fftsize / 2)
#     pldTx_Q = buswidth
#     olpTx_Q = buswidth
#     fftSizeTx_Q = pldTx_Q + olpTx_Q
#
#     upsample = int(adc_rate / symbol_rate)
#     ipldTx = pldTx_Q * upsample
#     iolpTx = olpTx_Q * upsample
#     ifftSizeTx = ipldTx + iolpTx
#
#     fftSizeRx = ratioFFT * ifftSizeTx
#     pldRx = int(fftSizeRx / 2)
#
#     ifftSizeRx_Q = int(fftSizeTx_Q * ratioFFT)
#     ipldRx_Q = int(ifftSizeRx_Q / 2)
#     iolpRx_Q = ifftSizeRx_Q - ipldRx_Q
#
#     # ================= 滤波器设计 =================
#     HsrrcRx_Q_full = filters.FilterSRRC(ifftSizeRx_Q * sps * ratioFFT, sps, roll_off).H
#     valid_indices = np.where(abs(HsrrcRx_Q_full) > 1e-8)[0]
#     HsrrcRx_Q = HsrrcRx_Q_full[valid_indices]
#     filter_len = len(HsrrcRx_Q)
#
#     H_Rx_PT = np.zeros(filter_len, dtype=complex)
#     freq_res_local = adc_rate / fftSizeRx
#     bins_keep = int(pt_freq_offset / freq_res_local) + 2
#     H_Rx_PT[:bins_keep] = 1.0
#     H_Rx_PT[-bins_keep:] = 1.0
#
#     # ================= 频率提取索引 =================
#     base_indices = np.hstack((np.arange(filter_len // 2), np.arange(fftSizeRx - filter_len // 2, fftSizeRx)))
#
#     frqShiftTx_Q = int(frequency_shift / adc_rate * ifftSizeTx)
#     frqShiftRx_Q = int(frqShiftTx_Q * ratioFFT)
#     frqShiftRx_PT = int(PT_frequency_shift / adc_rate * ifftSizeTx * ratioFFT)
#
#     demusPos_Q = np.mod(base_indices + frqShiftRx_Q, fftSizeRx)
#     demusPos_PT = np.mod(base_indices + frqShiftRx_PT, fftSizeRx)
#
#     # ================= 初始化状态变量 =================
#
#     NblkRx = int(data_sequence.shape[1] / pldRx)
#     fftBufRx = np.zeros((num_pols, fftSizeRx), dtype=complex)
#
#     out_len = int(data_sequence.shape[1] / downsample0)
#     rxSym_Q = np.zeros((num_pols, out_len), dtype=complex)
#     rxSym_PT = np.zeros((num_pols, out_len), dtype=complex)
#
#     lofo_phaseRx_Q = 0
#
#     # --- TR 模块初始化 ---
#     # 1. 只有【一个】TR 估算器 (因为我们把信号加权合并了)
#     tr_estimator = TR_0(fftsize * downsample0, downsample0)
#
#     # 2. 必须有【两个】FBRT 补偿器 (因为 X 和 Y 的数据流Buffer是独立的)
#     fbrt_objs = [fbrt0(fftsize * downsample0) for _ in range(num_pols)]
#
#     # 3. 唯一的公共 Tao
#     tr_tao_common = 0.0
#     # 日志
#     trtao_log = np.zeros(NblkRx)
#     ted_real_log = np.zeros(NblkRx)
#     ted_imag_log = np.zeros(NblkRx)
#
#
#     # ================= 主循环 =================
#     for nblk in range(NblkRx):
#         idxIn = np.arange(pldRx) + nblk * pldRx
#         if idxIn[-1] >= data_sequence.shape[1]:
#             break
#
#         # 1. FFT (并行处理)
#         fftBufRx = np.hstack((fftBufRx[:, pldRx:], data_sequence[:, idxIn]))
#         tmp_data = fft(fftBufRx, axis=1) / np.sqrt(fftSizeRx)
#
#         # 2. 时钟恢复与补偿 (Weighted Combined)
#
#         # 容器：存放补偿后的 X 和 Y 数据
#         # 注意：这里必须要用列表或数组暂存，因为后面解调要用各自的数据
#         compensated_data = np.zeros_like(tmp_data)
#
#         # A. 分别对 X 和 Y 进行分数倍时延补偿 (使用同一个 tao)
#         for pol in range(num_pols):
#             # 这里的 tr_tao_common 是上一轮计算出来的
#             compensated_data[pol, :] = fbrt_objs[pol].frac_delay_comp_rx(tmp_data[pol, :], tr_tao_common)
#
#         # B. 【核心修改】加权合成用于鉴相的信号
#         # 如果 weights=[1,0]，则 signal_for_tr 完全等于 compensated_data[0] (X路)
#         signal_for_tr = (tr_weights[0] * compensated_data[0, :] +
#                          tr_weights[1] * compensated_data[1, :])
#
#         # C. 送入唯一的 TR 模块进行估计
#         # tr.run 根据合成信号的误差，算出新的 tao
#
#
#         new_tao, ted_real, ted_imag = tr_estimator.run(signal_for_tr, 0, 0)
#
#         # # D. 更新公共 tao，供下一块使用
#         tr_tao_common = new_tao
#
#         # 记录
#         trtao_log[nblk] = tr_tao_common
#         ted_real_log[nblk] = ted_real
#         ted_imag_log[nblk] = ted_imag
#
#         # 3. 后续解调 (使用各自补偿后的数据)
#         # 这一点很重要：解调时，X用compensated_data[0], Y用compensated_data[1]
#         # 它们已经被对齐了，但数据内容还是各自独立的
#
#         # 提取与滤波 (Broadcast)
#         tmpQ_spec = compensated_data[:, demusPos_Q] * HsrrcRx_Q
#         tmpPT_spec = compensated_data[:, demusPos_PT] * H_Rx_PT
#
#         # 4. 消除混叠
#         tmpQ_spec_list = []
#         tmpPT_spec_list = []
#         for pol in range(num_pols):
#             tmpQ_spec_list.append(fddsWiAlias(tmpQ_spec[pol], filter_len / ifftSizeRx_Q))
#             tmpPT_spec_list.append(fddsWiAlias(tmpPT_spec[pol], filter_len / ifftSizeRx_Q))
#         tmpQ_spec = np.array(tmpQ_spec_list)
#         tmpPT_spec = np.array(tmpPT_spec_list)
#
#         # 5. IFFT
#         tmpQ_time = ifft(tmpQ_spec, n=ifftSizeRx_Q, axis=1) * np.sqrt(ifftSizeRx_Q)
#         tmpPT_time = ifft(tmpPT_spec, n=ifftSizeRx_Q, axis=1) * np.sqrt(ifftSizeRx_Q)
#
#         # 6. 相位补偿 (Frequency Shift)
#         phase_corr = np.exp(-1j * 2 * np.pi * lofo_phaseRx_Q)
#         tmpQ_time = tmpQ_time * phase_corr
#
#         lofo_phaseRx_Q += frqShiftRx_Q / fftSizeRx * pldRx
#
#         # 7. 写入 Output Buffer
#         idx_out = np.arange(ipldRx_Q) + nblk * ipldRx_Q
#         valid_len = min(len(idx_out), rxSym_Q.shape[1] - idx_out[0])
#
#         if valid_len > 0:
#             start_idx = iolpRx_Q // 2
#             rxSym_Q[:, idx_out[:valid_len]] = tmpQ_time[:, start_idx: start_idx + valid_len]
#             rxSym_PT[:, idx_out[:valid_len]] = tmpPT_time[:, start_idx: start_idx + valid_len]
#
#     # # --- 绘图调试 ---
#     # plt.figure()
#     # plt.subplot(2, 1, 1)
#     # plt.plot(trtao_log, color='r', label='Common Tao')
#     # plt.title('Weighted Joint TR Tao')
#     # plt.legend()
#     # plt.grid(True)
#     #
#     # plt.subplot(2, 1, 2)
#     # plt.plot(ted_imag_log, color='b', label='Combined Signal TED')
#     # plt.title('TED Error of Combined Signal')
#     # plt.grid(True)
#     # plt.tight_layout()
#     # plt.show()
#
#     # 截断
#     valid_start = (olpTx_Q + iolpRx_Q) // 2
#     return rxSym_Q[:, valid_start:], rxSym_PT[:, valid_start:]

def lineareq_QP_DualPol(signal_EN, data_sequence, fftsize, sps, adc_rate, symbol_rate, roll_off,
                                   frequency_shift,
                                   PT_frequency_shift,
                                   _freq_out=None,
                                   _tr_2nd_en=True,
                                   _fixed_tem_tao=None):
    # --- 1. 数据形状标准化 ---
    if data_sequence.ndim == 1:
        data_sequence = data_sequence.reshape(1, -1)

    num_pols = data_sequence.shape[0]  # 2

    # --- 2. 参数设置 ---
    tr_weights = np.array([1.0, 0.0])

    pt_freq_offset = 200e3
    ratioFFT = 1
    downsample0 = int(adc_rate / symbol_rate)

    # --- 尺寸计算 (保持不变) ---
    buswidth = int(fftsize / 2)
    pldTx_Q = buswidth
    olpTx_Q = buswidth
    fftSizeTx_Q = pldTx_Q + olpTx_Q

    upsample = int(adc_rate / symbol_rate)
    ipldTx = pldTx_Q * upsample
    iolpTx = olpTx_Q * upsample
    ifftSizeTx = ipldTx + iolpTx

    fftSizeRx = ratioFFT * ifftSizeTx
    pldRx = int(fftSizeRx / 2)

    ifftSizeRx_Q = int(fftSizeTx_Q * ratioFFT)
    ipldRx_Q = int(ifftSizeRx_Q / 2)
    iolpRx_Q = ifftSizeRx_Q - ipldRx_Q

    # ================= 滤波器设计 =================
    HsrrcRx_Q_full = filters.FilterSRRC(ifftSizeRx_Q * sps * ratioFFT, sps, roll_off).H
    valid_indices = np.where(abs(HsrrcRx_Q_full) > 1e-8)[0]
    HsrrcRx_Q = HsrrcRx_Q_full[valid_indices]
    filter_len = len(HsrrcRx_Q)

    H_Rx_PT = np.zeros(filter_len, dtype=complex)
    freq_res_local = adc_rate / fftSizeRx
    bins_keep = int(pt_freq_offset / freq_res_local) + 2
    H_Rx_PT[:bins_keep] = 1.0
    H_Rx_PT[-bins_keep:] = 1.0

    # ================= 频率提取索引 =================
    base_indices = np.hstack((np.arange(filter_len // 2), np.arange(fftSizeRx - filter_len // 2, fftSizeRx)))

    frqShiftTx_Q = int(frequency_shift / adc_rate * ifftSizeTx)
    frqShiftRx_Q = int(frqShiftTx_Q * ratioFFT)
    frqShiftRx_PT = int(PT_frequency_shift / adc_rate * ifftSizeTx * ratioFFT)

    demusPos_Q = np.mod(base_indices + frqShiftRx_Q, fftSizeRx)
    demusPos_PT = np.mod(base_indices + frqShiftRx_PT, fftSizeRx)

    # ================= 初始化状态变量 =================

    NblkRx = int(data_sequence.shape[1] / pldRx)
    fftBufRx = np.zeros((num_pols, fftSizeRx), dtype=complex)

    out_len = int(data_sequence.shape[1] / downsample0)
    rxSym_Q = np.zeros((num_pols, out_len), dtype=complex)
    rxSym_PT = np.zeros((num_pols, out_len), dtype=complex)

    lofo_phaseRx_Q = 0

    # 扩展tr数量
    tr_size = 512 * 8 * 10 // (2 * 2 * 2 * 2 * 2)
    fftBufTr = np.zeros((2, tr_size), dtype=complex)
    pldtr = tr_size // 2
    TRblk = data_sequence.shape[1] // pldtr
    # 初始化
    tem_tao = (
        0.0
        if _fixed_tem_tao is None
        else float(_fixed_tem_tao)
    )
    fbrt_tr = fbrt0(tr_size)
    tr_estimator = TR_godard(tr_size, downsample0)
    tr_estimator.tr_2nd_en = int(_tr_2nd_en)
    # 日志
    trtao_log = np.zeros(TRblk)
    ted_real_log = np.zeros(TRblk)
    ted_imag_log = np.zeros(TRblk)
    ted_imag_ui_log = np.zeros(TRblk)
    lck_log = np.zeros(TRblk, dtype=int)  # 每块的锁定状态

    # 开始tr
    for trblk in range(TRblk):
        idxTr = np.arange(pldtr) + trblk * pldtr
        fftBufTr = np.hstack((fftBufTr[:, pldtr:], data_sequence[:, idxTr]))
        tr_data = fft(fftBufTr, axis=1) / np.sqrt(tr_size)

        compensated_tr = np.zeros_like(tr_data)

        # test
        tr_data[0, :] = fbrt_tr.frac_delay_comp_rx(tr_data[0, :], -0)
        tr_data[1, :] = fbrt_tr.frac_delay_comp_rx(tr_data[1, :], -0)

        compensated_tr[0, :] = fbrt_tr.frac_delay_comp_rx(tr_data[0, :], tem_tao)
        compensated_tr[1, :] = fbrt_tr.frac_delay_comp_rx(tr_data[1, :], tem_tao)

        # signal_tr = (tr_weights[0] * compensated_tr[0, :] + tr_weights[1] * compensated_tr[1, :])
        # new_tao, ted_real, ted_imag, ted_imag_ui = tr_estimator.run(signal_tr, 0, 0)

        # tem_tao = new_tao

        # trtao_log[trblk] = new_tao
        # ted_real_log[trblk] = ted_real
        # ted_imag_log[trblk] = ted_imag
        # ted_imag_ui_log[trblk] = ted_imag_ui
        # lck_log[trblk] = int(tr_estimator.ted_lck_ind_latch)

        td_data = ifft(compensated_tr) * np.sqrt(tr_size)

        data_sequence[:, idxTr] = td_data[:, pldtr:]

    # 评估锁频环
    ted_ui_val = np.mean(ted_imag_ui_log)
    a = 1

    # # --- 绘图调试 ---
    # plt.figure()
    # plt.subplot(2, 1, 1)
    # plt.plot(trtao_log, color='r', label='Common Tao')
    # plt.title('Weighted Joint TR Tao')
    # plt.legend()
    # plt.grid(True)
    #
    # plt.subplot(2, 1, 2)
    # plt.plot(ted_imag_log, color='b', label='Combined Signal TED')
    # plt.title('TED Error of Combined Signal')
    # plt.grid(True)
    # plt.tight_layout()
    # plt.show()

    # ================= 主循环 =================
    for nblk in range(NblkRx):
        idxIn = np.arange(pldRx) + nblk * pldRx
        if idxIn[-1] >= data_sequence.shape[1]:
            break

        # 1. FFT (并行处理)
        fftBufRx = np.hstack((fftBufRx[:, pldRx:], data_sequence[:, idxIn]))
        tmp_data = fft(fftBufRx, axis=1) / np.sqrt(fftSizeRx)

        # 2. 时钟恢复与补偿 (Weighted Combined)

        # 容器：存放补偿后的 X 和 Y 数据
        # 注意：这里必须要用列表或数组暂存，因为后面解调要用各自的数据
        compensated_data = tmp_data

        # 3. 后续解调 (使用各自补偿后的数据)
        # 这一点很重要：解调时，X用compensated_data[0], Y用compensated_data[1]
        # 它们已经被对齐了，但数据内容还是各自独立的

        # 提取与滤波 (Broadcast)
        tmpQ_spec = compensated_data[:, demusPos_Q] * HsrrcRx_Q
        tmpPT_spec = compensated_data[:, demusPos_PT] * H_Rx_PT

        # 4. 消除混叠
        tmpQ_spec_list = []
        tmpPT_spec_list = []
        for pol in range(num_pols):
            tmpQ_spec_list.append(fddsWiAlias(tmpQ_spec[pol], filter_len / ifftSizeRx_Q))
            tmpPT_spec_list.append(fddsWiAlias(tmpPT_spec[pol], filter_len / ifftSizeRx_Q))
        tmpQ_spec = np.array(tmpQ_spec_list)
        tmpPT_spec = np.array(tmpPT_spec_list)

        # 5. IFFT
        tmpQ_time = ifft(tmpQ_spec, n=ifftSizeRx_Q, axis=1) * np.sqrt(ifftSizeRx_Q)
        tmpPT_time = ifft(tmpPT_spec, n=ifftSizeRx_Q, axis=1) * np.sqrt(ifftSizeRx_Q)

        # 6. 相位补偿 (Frequency Shift)
        phase_corr = np.exp(-1j * 2 * np.pi * lofo_phaseRx_Q)
        tmpQ_time = tmpQ_time * phase_corr

        lofo_phaseRx_Q += frqShiftRx_Q / fftSizeRx * pldRx

        # 7. 写入 Output Buffer
        idx_out = np.arange(ipldRx_Q) + nblk * ipldRx_Q
        valid_len = min(len(idx_out), rxSym_Q.shape[1] - idx_out[0])

        if valid_len > 0:
            start_idx = iolpRx_Q // 2
            rxSym_Q[:, idx_out[:valid_len]] = tmpQ_time[:, start_idx: start_idx + valid_len]
            rxSym_PT[:, idx_out[:valid_len]] = tmpPT_time[:, start_idx: start_idx + valid_len]


    # 频偏估计输出
    if _freq_out is not None:
        _freq_out["delta_f"] = tr_estimator.freq_loop_acc0

    # 截断
    valid_start = (olpTx_Q + iolpRx_Q) // 2
    return rxSym_Q[:, valid_start:], rxSym_PT[:, valid_start:]

def lineareq_QP(signal_EN, data_sequence, fftsize, sps, adc_rate, symbol_rate, roll_off, frequency_shift,
                PT_frequency_shift):
    """
    修改后功能：
    1. Q信号：下变频至基带，降采样。
    2. PT信号：同样下变频至基带 (提取复包络)，降采样。
    结果：两者长度一致，一一对应。
    """
    pt_freq_offset = 200e3  # Pilot 半带宽
    ratioFFT = 1
    downsample0 = int(adc_rate / symbol_rate)

    # --- Tx/Rx 尺寸计算 ---
    buswidth = int(fftsize / 2)
    pldTx_Q = buswidth
    olpTx_Q = buswidth
    fftSizeTx_Q = pldTx_Q + olpTx_Q

    upsample = int(adc_rate / symbol_rate)
    ipldTx = pldTx_Q * upsample
    iolpTx = olpTx_Q * upsample
    ifftSizeTx = ipldTx + iolpTx

    # 接收端大尺寸 FFT (全采样率)
    fftSizeRx = ratioFFT * ifftSizeTx
    pldRx = int(fftSizeRx / 2)

    # 接收端小尺寸 IFFT (符号率，降采样后)
    ifftSizeRx_Q = int(fftSizeTx_Q * ratioFFT)  # 1024
    ipldRx_Q = int(ifftSizeRx_Q / 2)
    iolpRx_Q = ifftSizeRx_Q - ipldRx_Q

    # ================= 1. 滤波器设计 =================

    # --- Q 滤波器 (SRRC) ---
    HsrrcRx_Q_full = filters.FilterSRRC(ifftSizeRx_Q * sps * ratioFFT, sps, roll_off).H
    valid_indices = np.where(abs(HsrrcRx_Q_full) > 1e-8)[0]
    HsrrcRx_Q = HsrrcRx_Q_full[valid_indices]
    filter_len = len(HsrrcRx_Q)  # 统一的滤波器窗口长度 (如 6142)

    # --- PT 滤波器 (理想低通 + 线性相位修正) ---
    # 因为 PT 要下变频到 DC，所以我们设计一个 DC 处的低通滤波器
    # 且长度必须与 HsrrcRx_Q 一致，以便共用处理流程
    H_Rx_PT = np.zeros(filter_len, dtype=complex)

    # 计算带宽对应的 bin 数量
    freq_res_local = adc_rate / fftSizeRx  # 注意分辨率基准是大 FFT
    bins_keep = int(pt_freq_offset / freq_res_local) + 2

    # 频域矩形窗 (Rect)
    H_Rx_PT[:bins_keep] = 1.0
    H_Rx_PT[-bins_keep:] = 1.0

    # [关键修复] 添加线性相位延迟，使时域脉冲居中
    # SRRC 滤波器天然是居中的，但手动画的矩形窗是在 t=0。
    # 我们需要将其延迟 filter_len / 2 个样本。
    # k_local = np.fft.fftfreq(filter_len)
    # # 理论延迟应对应 IFFT 窗口的中心，这里近似为 filter_len/2 即可保证能量在窗口内
    # phase_shift = np.exp(-1j * 2 * np.pi * k_local * (filter_len / 2))
    # H_Rx_PT = H_Rx_PT * phase_shift

    # ================= 2. 频率提取索引 (Demux Positions) =================

    # 基础索引 (DC 附近)
    base_indices = np.hstack((np.arange(filter_len // 2), np.arange(fftSizeRx - filter_len // 2, fftSizeRx)))

    # Q 信号移频量
    frqShiftTx_Q = int(frequency_shift / adc_rate * ifftSizeTx)
    frqShiftRx_Q = int(frqShiftTx_Q * ratioFFT)
    # PT 信号移频量
    frqShiftRx_PT = int(PT_frequency_shift / adc_rate * ifftSizeTx * ratioFFT)

    # 计算提取位置
    demusPos_Q = np.mod(base_indices + frqShiftRx_Q, fftSizeRx)
    demusPos_PT = np.mod(base_indices + frqShiftRx_PT, fftSizeRx)

    # ================= 3. 主循环处理 =================


    # 输出数组：现在两者长度完全一致，都是降采样后的长度
    out_len = int(len(data_sequence) / downsample0)
    lofo_phaseRx_PT = 0  # PT 现在也做移频，所以必须有相位补偿

    # ================= 3. 主循环处理 =================

    NblkRx = int(len(data_sequence) / pldRx)
    fftBufRx = np.zeros(fftSizeRx, dtype=complex)

    out_len = int(len(data_sequence) / downsample0)
    rxSym_Q = np.zeros(out_len, dtype=complex)
    rxSym_PT = np.zeros(out_len, dtype=complex)

    lofo_phaseRx_Q = 0
    # lofo_phaseRx_PT = 0  # <--- 注释掉或删除




    for nblk in range(NblkRx):
        idxIn = np.arange(pldRx) + nblk * pldRx
        if idxIn[-1] >= len(data_sequence):
            break
        fftBufRx = np.hstack((fftBufRx[pldRx:], data_sequence[idxIn]))

        # 1. FFT
        tmp_data = fft(fftBufRx) / np.sqrt(fftSizeRx)




        # 2. 提取与滤波
        tmpQ_spec = tmp_data[demusPos_Q] * HsrrcRx_Q
        tmpPT_spec = tmp_data[demusPos_PT] * H_Rx_PT  # 这里已经把 PT 搬移到 DC 了

        # 3. 消除混叠 / 边缘处理
        tmpQ_spec = fddsWiAlias(tmpQ_spec, filter_len / ifftSizeRx_Q)
        tmpPT_spec = fddsWiAlias(tmpPT_spec, filter_len / ifftSizeRx_Q)

        # 4. IFFT (降采样)
        tmpQ_time = ifft(tmpQ_spec, n=ifftSizeRx_Q) * np.sqrt(ifftSizeRx_Q)
        tmpPT_time = ifft(tmpPT_spec, n=ifftSizeRx_Q) * np.sqrt(ifftSizeRx_Q)

        # 5. 相位补偿 (Frequency Shift Compensation)
        # Q 信号通常需要补偿（取决于 frequency_shift 是残差还是中频），这里保持不变
        tmpQ_time = tmpQ_time * np.exp(-1j * 2 * np.pi * lofo_phaseRx_Q)

        # [修改处]：Pilot Tone 不需要相位补偿，因为频域提取已经完成了下变频到 DC 的工作
        # 如果加上下面这行，会把频率重新加上去，导致变成圆环
        # tmpPT_time = tmpPT_time * np.exp(-1j * 2 * np.pi * lofo_phaseRx_PT)

        lofo_phaseRx_Q += frqShiftRx_Q / fftSizeRx * pldRx
        lofo_phaseRx_PT += frqShiftRx_PT / fftSizeRx * pldRx # <--- 注释掉

        # 6. 存入 Buffer
        idx_out = np.arange(ipldRx_Q) + nblk * ipldRx_Q
        valid_len = min(len(idx_out), len(rxSym_Q) - idx_out[0])

        if valid_len > 0:
            start_idx = iolpRx_Q // 2
            rxSym_Q[idx_out[:valid_len]] = tmpQ_time[start_idx: start_idx + valid_len]
            rxSym_PT[idx_out[:valid_len]] = tmpPT_time[start_idx: start_idx + valid_len]

    # 截断头部无效数据
    valid_start = (olpTx_Q + iolpRx_Q) // 2
    useful_symbol = rxSym_Q[valid_start:]
    useful_PT = rxSym_PT[valid_start:]

    # 调试绘图：现在幅值应该是平稳的
    # plt.plot(np.abs(useful_PT))
    # plt.title("Downsampled Pilot Amplitude")
    # plt.show()

    return useful_symbol, useful_PT


def lineareq(signal_EN, data_sequence, fftsize, sps, adc_rate, symbol_rate, roll_off, frequency_shift):
    """
    线性均衡函数：使用重叠FFT方法进行匹配滤波和下采样

    实现RRC匹配滤波器和下采样，将信号从ADC采样率下采样到符号速率。
    使用重叠FFT方法提高处理效率。

    Args:
        signal_EN: 信号模式标志（1=信号，0=噪声）
        data_sequence: 输入数据序列（复数）
        fftsize: FFT大小
        sps: 采样点数（samples per symbol）
        adc_rate: ADC采样率(Hz)
        symbol_rate: 符号速率(Hz)
        roll_off: RRC滤波器滚降因子
        frequency_shift: 频移(Hz)

    Returns:
        useful_symbol: 匹配滤波和下采样后的符号序列
    """
    ratioFFT = 1
    downsample0 = int(adc_rate / symbol_rate)
    sps = int(adc_rate / symbol_rate)
    buswidth = int(fftsize / 2)
    pldTx_Q = buswidth
    olpTx_Q = buswidth
    fftSizeTx_Q = pldTx_Q + olpTx_Q

    upsample = int(adc_rate / symbol_rate)
    ipldTx = pldTx_Q * upsample
    iolpTx = olpTx_Q * upsample
    ifftSizeTx = ipldTx + iolpTx

    fftSizeRx = ratioFFT * ifftSizeTx
    pldRx = int(fftSizeRx / 2)

    ifftSizeRx_Q = int(fftSizeTx_Q * ratioFFT)
    ipldRx_Q = int(ifftSizeRx_Q / 2)
    iolpRx_Q = ifftSizeRx_Q - ipldRx_Q
    HsrrcRx_Q = filters.FilterSRRC(ifftSizeRx_Q * sps * ratioFFT, sps, roll_off).H

    HsrrcRx_Q = HsrrcRx_Q[np.where(abs(HsrrcRx_Q) > 1e-8)[0]]

    frqShiftTx_Q = int(frequency_shift / adc_rate * ifftSizeTx)
    frqShiftRx_Q = int(frqShiftTx_Q * ratioFFT)

    demusPos_Q = np.hstack((np.arange(len(HsrrcRx_Q) // 2), np.arange(fftSizeRx - len(HsrrcRx_Q) // 2, fftSizeRx)))

    demusPos_Q = np.mod(demusPos_Q + frqShiftRx_Q, fftSizeRx)

    NblkRx = int(len(data_sequence) / pldRx)
    fftBufRx = np.zeros(fftSizeRx, dtype=complex)

    rxSym_Q = np.zeros(int(len(data_sequence) / downsample0), dtype=complex)
    lofo_phaseRx_Q = 0

    # tr = TR(fftsize, 10)
    # FBRT = fbrt(fftsize * 10)

    for nblk in range(NblkRx):
        idxIn = np.arange(pldRx) + nblk * pldRx
        fftBufRx = np.hstack((fftBufRx[pldRx:], data_sequence[idxIn]))

        # fig, (ax1, ax2) = plt.subplots(2, 1, layout='constrained')
        # ax1.psd(downfreq_electronic_shot_sequence[idxIn], 512, 5e9, color='k', linewidth=2)
        # ax1.psd(fftBufRx_shot, 512, 5e9, color='r', linewidth=2)
        # ax2.psd(downfreq_electronic_sequence[idxIn], 512, 5e9, color='k', linewidth=2)
        # ax2.psd(fftBufRx_ele, 512, 5e9, color='r', linewidth=2)
        # ax1.set_ylim(-140, -120)
        # ax2.set_ylim(-140, -120)
        # plt.show()
        tmp_data = fft(fftBufRx) / np.sqrt(fftSizeRx)

        # tr=TR()
        # fdOut=tr.fracDelayComp_TED(tmp_data)
        # fdOut = tr.godard_TED(tmp_data)

        # tmp_data=fdOut
        # 补偿fbrt.frac_delay_comp_rx(TMPSignal, trtao[i])
        # tmp_data = FBRT.frac_delay_comp_TX(tmp_data, tr.tr_tao)

        tmpQ = tmp_data[demusPos_Q] * HsrrcRx_Q

        # if signal_EN==1:
        #     tr.run(tmpQ, 0, 0)

        tmpQ = fddsWiAlias(tmpQ, len(HsrrcRx_Q) / ifftSizeRx_Q)
        # plt.plot(tmpQ)
        # plt.show()
        # tr

        tmpQ = ifft(tmpQ) * np.sqrt(ifftSizeRx_Q) * np.exp(-1j * 2 * np.pi * lofo_phaseRx_Q)

        lofo_phaseRx_Q = lofo_phaseRx_Q + frqShiftRx_Q / fftSizeRx * pldRx

        rxSym_Q[np.arange(ipldRx_Q) + nblk * ipldRx_Q] = tmpQ[np.arange(ipldRx_Q) + iolpRx_Q // 2]

    # plt.plot(tr.ted_imag_tes)
    # plt.show()
    useful_symbol = rxSym_Q[(olpTx_Q + iolpRx_Q) // 2:]
    return useful_symbol
def fddsWiAlias(fdIn,dnSps):
    if dnSps>2:
        raise ValueError('Error')

    shape=list(fdIn.shape)
    if len(shape)>1:
        hNin=int(shape[1]/2)
        shape[1]=int(shape[1]/dnSps)
        fdUsb=np.zeros(shape,dtype=complex)
        fdLsb=fdUsb.copy()

        fdUsb[:,:hNin]=fdIn[:,:hNin]
        fdLsb[:,-hNin:]=fdIn[:,-hNin:]
        fdOut=fdLsb+fdUsb
    if len(shape)==1:
        hNin=int(len(fdIn)/2)
        fdUsb=np.zeros(int(len(fdIn)/dnSps),dtype=complex)
        fdLsb=fdUsb.copy()

        fdUsb[:hNin]=fdIn[:hNin]
        fdLsb[-hNin:]=fdIn[-hNin:]
        fdOut=fdUsb+fdLsb
    return fdOut

def find_global_angle(
    received_data: np.ndarray, sent_data: np.ndarray, precision: float = 0.001
) -> Tuple[float, float]:
    """
    Find global angle between received and sent data by exhaustive search.

    The best angle is found when the real part of the covariance is the highset
    between the two sets.
    A certain number of angles will be tested to statisfy the required precision.
    In fact the number of tested points will ceil(2*pi/precision) with an actual
    precision of 2*pi/(number of points) with a precision lower or equal to the
    targeted precision.

    The returned value is an angle in radian, between -pi and pi.

    Args:
        received_data (np.ndarray): the symbols received by Bob after the DSP.
        sent_data (np.ndarray): the send symbols by Alice.
        precision (float, optional): the precision wanted on the angle, in radians. Defaults to 0.001.

    Returns:
        Tuple[float,float]: the angle that maximises the covariance, in radians, and the maximal covariance.
    """
    number_of_points = int(np.ceil(2 * np.pi / precision))
    angles = np.linspace(-np.pi, np.pi, number_of_points)

    logger.debug(
        "Finding global angle with step of %f rad (targeted presicision %f rad).",
        angles[1] - angles[0],
        precision,
    )

    max_angle = 0
    max_cov = 0
    for angle in angles:
        stack = np.stack((sent_data, received_data * np.exp(1j * angle)), axis=0)
        cov = np.cov(stack)
        if cov[0][1].real > max_cov:
            max_angle = angle
            max_cov = cov[0][1].real

    logger.debug(
        "Global angle found : %.2f rad with covariance : %.2f", max_angle, max_cov
    )
    return max_angle, max_cov


def special_dsp(
    elec_noise_data: List[np.ndarray],
    elec_shot_noise_data: List[np.ndarray],
    params: SpecialDSPParams,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Special DSP to apply on the electronic and electronic and shot noises.

    Args:
        elec_noise_data (List[np.ndarray]): list of arrays (for each channel) of electronic noise data.
        elec_shot_noise_data (List[np.ndarray]): list of arrays (for each channel) of electronic and shot noise data.
        params (SpecialDSPParams): the dictionnary returned by the DSP containing the required parameters.

    Returns:
        Tuple[np.ndarray, np.ndarray]: the electronic symbols and electronic and shot symbols.
    """
    logger.info("Preparing special DSP with following paramaters: %s", str(params))
    return _special_dsp_params(
        elec_noise_data[0],
        elec_shot_noise_data[0],
        params.symbol_rate,
        params.adc_rate,
        params.roll_off,
        params.frequency_shift,
        params.schema,
    )


def _special_dsp_params(
    elec_noise_data: np.ndarray,
    elec_shot_noise_data: np.ndarray,
    symbol_rate: float,
    adc_rate: float,
    roll_off: float,
    frequency_shift: float,
    _schema: DetectionSchema,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Special DSP to apply the electronic and electronic and shot noises
    taking the parameters.

    Args:
        elec_noise_data (np.ndarray): array of the electronic noise.
        elec_shot_noise_data (np.ndarray): array of the electronic and shot noise.
        symbol_rate (float): symbol rate of the quantum symbols, in Symbols per second.
        adc_rate (float): ADC rate, in Hz.
        roll_off (float): roll-off factor of the RRC filter.
        frequency_shift (float): frequency shift of the quantum data, in Hz.
        schema (DetectionSchema): schema to know how to interpret the data.

    Returns:
        Tuple[np.ndarray, np.ndarray]: the electronic symbols and electronic and shot symbols.
    """
    logger.info("Starting DSP on elec and elec+shot noise.")

    sps = adc_rate / symbol_rate
    _, filtre = root_raised_cosine_filter(
        int(10 * sps + 2),
        roll_off,
        1 / symbol_rate,
        adc_rate,
    )

    logger.info("Starting DSP on elec noise.")
    elec_noise_bb = elec_noise_data * np.exp(
        -1j
        * 2
        * np.pi
        * np.arange(len(elec_noise_data))
        * frequency_shift
        / adc_rate
    )

    # RRC filter
    elec_noise_filtered = (
        1 / np.sqrt(sps) * np.convolve(elec_noise_bb, filtre[1:], "same")
    )

    elec_symbols = downsample(elec_noise_filtered, 0, sps)

    logger.info("Starting DSP on elec+shot noise.")

    elec_shot_noise_bb = elec_shot_noise_data * np.exp(
        -1j
        * 2
        * np.pi
        * np.arange(len(elec_noise_data))
        * frequency_shift
        / adc_rate
    )

    # RRC filter
    elec_shot_noise_filtered = (
        1 / np.sqrt(sps) * np.convolve(elec_shot_noise_bb, filtre[1:], "same")
    )
    elec_shot_symbols = downsample(elec_shot_noise_filtered, 0, sps)

    logger.info("DSP on elec and elec+shot noise finished.")
    return elec_symbols, elec_shot_symbols


def downfreq(data:np.ndarray,
             rate:float,
             f_center:float,
             f_filter:float,
             fir_size:int,
             tone_filtering_cutoff:float,)-> Tuple[np.ndarray]:
    """
        下采样恢复IQ信号

        Args:
            data (np.ndarray): array to be downfreq shifted.
            rate (float): symbol rate, in Symbols per second.
            f_center (float): center freqency rate, in Hz.
            fir_size (float): FIR size. Defaults to 500.
            tone_filtering_cutoff: cutoff for the FIR filter for the signal filtering, in Hz..

        Returns:
            Tuple[np.ndarray]: the Data after downconversion.
        """
    # f_center=f_center-1.4e9
    Idata = np.real(
        np.exp(1j * 2 * np.pi * f_center * np.arange(0, len(data)) / rate)) * data
    # Idata = 1 / 2 * recover_tone(
    #     Idata0,
    #     0,
    #     rate,
    #     fir_size,
    #     cutoff=tone_filtering_cutoff,
    # )
    Qdata =np.imag(
        np.exp(1j * 2 * np.pi * f_center * np.arange(0, len(data)) / rate) * data)
    # Qdata = 1 / 2 * recover_tone(
    #     Idata0, *np.exp(-1j * 2 * np.pi * 2*(f_center-1.4e9) * np.arange(0, len(data)) / rate)
    #     0,
    #     rate,
    #     fir_size,
    #     cutoff=tone_filtering_cutoff,
    # )
    aa=np.sum(Idata**2)
    bb=np.sum(Qdata**2)
    # x_b = Idata
    # p_b = Qdata
    # pho = np.mean(x_b * p_b)
    # P_x = np.mean(x_b ** 2)
    # P_p = np.mean(p_b ** 2)
    # p_b0 = p_b - x_b * pho / P_x
    # downsample_data = x_b + 1j * p_b0
    # downfreq_after_data = (Idata + 1j * Qdata)
    # downfreq_after_data = (Idata +1j * Qdata)
    downfreq_after_data = (Idata + 1j * Qdata)
    # fig, (ax1, ax2) = plt.subplots(2, 1, layout='constrained')
    # ax1.psd(downfreq_after_data, 512, 5e9, color='r', linewidth=2)
    # ax1.set_ylim(-140, -90)
    # plt.show()

    # downfreq_after_data=downsample_data
    downfreq_data = recover_tone(
        downfreq_after_data,
        f_filter,
        rate,
        fir_size,
        cutoff=tone_filtering_cutoff,
    )
    return downfreq_data

def downfreq_Q(data:np.ndarray,
             rate:float,
             f_center:float,
             f_filter:float,
             fir_size:int,
             tone_filtering_cutoff:float,)-> Tuple[np.ndarray]:
    """
        下采样恢复IQ信号

        Args:
            data (np.ndarray): array to be downfreq shifted.
            rate (float): symbol rate, in Symbols per second.
            f_center (float): center freqency rate, in Hz.
            fir_size (float): FIR size. Defaults to 500.
            tone_filtering_cutoff: cutoff for the FIR filter for the signal filtering, in Hz..

        Returns:
            Tuple[np.ndarray]: the Data after downconversion.
        """
    # f_center=f_center-1.4e9
    Idata = np.real(
        np.exp(1j * 2 * np.pi * f_center * np.arange(0, len(data)) / rate)) * data
    # Idata = 1 / 2 * recover_tone(
    #     Idata0,
    #     0,
    #     rate,
    #     fir_size,
    #     cutoff=tone_filtering_cutoff,
    # )
    Qdata =np.imag(
        np.exp(1j * 2 * np.pi * f_center * np.arange(0, len(data)) / rate) * data)
    # Qdata = 1 / 2 * recover_tone(
    #     Idata0, *np.exp(-1j * 2 * np.pi * 2*(f_center-1.4e9) * np.arange(0, len(data)) / rate)
    #     0,
    #     rate,
    #     fir_size,
    #     cutoff=tone_filtering_cutoff,
    # )
    aa=np.sum(Idata**2)
    bb=np.sum(Qdata**2)
    # x_b = Idata
    # p_b = Qdata
    # pho = np.mean(x_b * p_b)
    # P_x = np.mean(x_b ** 2)
    # P_p = np.mean(p_b ** 2)
    # p_b0 = p_b - x_b * pho / P_x
    # downsample_data = x_b + 1j * p_b0
    # downfreq_after_data = (Idata + 1j * Qdata)
    downfreq_after_data = (Qdata -1j * Idata)
    # fig, (ax1, ax2) = plt.subplots(2, 1, layout='constrained')
    # ax1.psd(downfreq_after_data, 512, 5e9, color='r', linewidth=2)
    # ax1.set_ylim(-140, -90)
    # plt.show()

    # downfreq_after_data=downsample_data
    downfreq_data = recover_tone(
        downfreq_after_data,
        f_filter,
        rate,
        fir_size,
        cutoff=tone_filtering_cutoff,
    )
    return downfreq_data

def downfreq_pilot(data:np.ndarray,
             rate:float,
             f_center:float,
             f_filter:float,
             fir_size:int,
             tone_filtering_cutoff:float,)-> Tuple[np.ndarray]:
    """
        下采样恢复IQ信号

        Args:
            data (np.ndarray): array to be downfreq shifted.
            rate (float): symbol rate, in Symbols per second.
            f_center (float): center freqency rate, in Hz.
            fir_size (float): FIR size. Defaults to 500.
            tone_filtering_cutoff: cutoff for the FIR filter for the signal filtering, in Hz..

        Returns:
            Tuple[np.ndarray]: the Data after downconversion.
        """
    # f_center=f_center-1.4e9
    Idata = np.real(
        np.exp(1j * 2 * np.pi * f_center * np.arange(0, len(data)) / rate)) * data
    # Idata = 1 / 2 * recover_tone(
    #     Idata0,
    #     0,
    #     rate,
    #     fir_size,
    #     cutoff=tone_filtering_cutoff,
    # )
    Qdata =np.imag(
        np.exp(1j * 2 * np.pi * f_center * np.arange(0, len(data)) / rate) * data)
    # Qdata = 1 / 2 * recover_tone(
    #     Idata0, *np.exp(-1j * 2 * np.pi * 2*(f_center-1.4e9) * np.arange(0, len(data)) / rate)
    #     0,
    #     rate,
    #     fir_size,
    #     cutoff=tone_filtering_cutoff,
    # )
    aa=np.sum(Idata**2)
    bb=np.sum(Qdata**2)
    # x_b = Idata
    # p_b = Qdata
    # pho = np.mean(x_b * p_b)
    # P_x = np.mean(x_b ** 2)
    # P_p = np.mean(p_b ** 2)
    # p_b0 = p_b - x_b * pho / P_x
    # downsample_data = x_b + 1j * p_b0
    # downfreq_after_data = (Idata + 1j * Qdata)
    downfreq_after_data = (Idata + 1j * Qdata)

    # downfreq_after_data=downsample_data
    downfreq_data = recover_tone(
        downfreq_after_data,
        f_filter,
        rate,
        fir_size,
        cutoff=tone_filtering_cutoff,
    )
    return downfreq_data
def downfreq_FFT(data:np.ndarray,
             rate:float,
             f_center:float,
             fir_size:int,
             tone_filtering_cutoff:float,)-> Tuple[np.ndarray]:
    """
        下采样恢复IQ信号

        Args:
            data (np.ndarray): array to be downfreq shifted.
            rate (float): symbol rate, in Symbols per second.
            f_center (float): center freqency rate, in Hz.
            fir_size (float): FIR size. Defaults to 500.
            tone_filtering_cutoff: cutoff for the FIR filter for the signal filtering, in Hz..

        Returns:
            Tuple[np.ndarray]: the Data after downconversion.
        """

    Idata = np.real(
        np.exp(1j * 2 * np.pi * f_center * np.arange(0, len(data)) / rate)) * data
    # Idata = 1 / 2 * recover_tone(
    #     Idata0,
    #     0,
    #     rate,
    #     fir_size,
    #     cutoff=tone_filtering_cutoff,
    # )
    Qdata =np.imag(
        np.exp(1j * 2 * np.pi * f_center * np.arange(0, len(data)) / rate)) * data
    # Qdata = 1 / 2 * recover_tone(
    #     Idata0,
    #     0,
    #     rate,
    #     fir_size,
    #     cutoff=tone_filtering_cutoff,
    # )
    aa=np.sum(Idata**2)
    bb=np.sum(Qdata**2)
    # x_b = Idata
    # p_b = Qdata
    # pho = np.mean(x_b * p_b)
    # P_x = np.mean(x_b ** 2)
    # P_p = np.mean(p_b ** 2)
    # p_b0 = p_b - x_b * pho / P_x
    # downsample_data = x_b + 1j * p_b0
    downfreq_after_data = (Idata + 1j * Qdata)
    fig, ax1 = plt.subplots(1, 1, layout='constrained')
    ax1.psd(downfreq_data_sequence, 512, 5e9, color='r', linewidth=2)
    plt.show()

    # downfreq_after_data=downsample_data
    # downfreq_data = 1 / 2 *recover_tone(
    #     downfreq_after_data,
    #     0,
    #     rate,
    #     fir_size,
    #     cutoff=2e9,
    # )
    return downfreq_data
def downfreq_SNU(data:np.ndarray,
             rate:float,
             f_center:float,
             fir_size:int,
             Ptone_filtering_cutoff:float,)-> Tuple[np.ndarray]:
    Idata = np.real(
        np.exp(1j * 2 * np.pi * f_center * np.arange(0, len(data)) / rate)) * data

    Qdata =np.imag(
        np.exp(1j * 2 * np.pi * f_center * np.arange(0, len(data)) / rate)) * data

    downfreq_after_data = (Idata + 1j * Qdata)
    downfreq_data = 1 / 2 * recover_tone(
        downfreq_after_data,
        0,
        rate,
        fir_size,
        cutoff=Ptone_filtering_cutoff,
    )
    return downfreq_data


# ============================================================
# PLL 测试专用函数（复制自 lineareq_QP_DualPol，修改 TR 部分）
# _tr_2nd_en 默认 False（只开一阶锁相环）
# _tr_test_offset 可配置测试相位偏移
# ============================================================
def lineareq_QP_DualPol_PLL(signal_EN, data_sequence, fftsize, sps, adc_rate, symbol_rate, roll_off,
                            frequency_shift, PT_frequency_shift,
                            _freq_out=None,
                            _tr_2nd_en=False,
                            _tr_test_offset=0,
                            _tr_kp=None):
    # --- 1. 数据形状标准化 ---
    if data_sequence.ndim == 1:
        data_sequence = data_sequence.reshape(1, -1)

    num_pols = data_sequence.shape[0]

    # --- 2. 参数设置 ---
    tr_weights = np.array([1.0, 0.0])

    pt_freq_offset = 200e3
    ratioFFT = 1
    downsample0 = int(adc_rate / symbol_rate)

    # --- 尺寸计算 ---
    buswidth = int(fftsize / 2)
    pldTx_Q = buswidth
    olpTx_Q = buswidth
    fftSizeTx_Q = pldTx_Q + olpTx_Q

    upsample = int(adc_rate / symbol_rate)
    ipldTx = pldTx_Q * upsample
    iolpTx = olpTx_Q * upsample
    ifftSizeTx = ipldTx + iolpTx

    fftSizeRx = ratioFFT * ifftSizeTx
    pldRx = int(fftSizeRx / 2)

    ifftSizeRx_Q = int(fftSizeTx_Q * ratioFFT)
    ipldRx_Q = int(ifftSizeRx_Q / 2)
    iolpRx_Q = ifftSizeRx_Q - ipldRx_Q

    # ================= 滤波器设计 =================
    HsrrcRx_Q_full = filters.FilterSRRC(ifftSizeRx_Q * sps * ratioFFT, sps, roll_off).H
    valid_indices = np.where(abs(HsrrcRx_Q_full) > 1e-8)[0]
    HsrrcRx_Q = HsrrcRx_Q_full[valid_indices]
    filter_len = len(HsrrcRx_Q)

    H_Rx_PT = np.zeros(filter_len, dtype=complex)
    freq_res_local = adc_rate / fftSizeRx
    bins_keep = int(pt_freq_offset / freq_res_local) + 2
    H_Rx_PT[:bins_keep] = 1.0
    H_Rx_PT[-bins_keep:] = 1.0

    # ================= 频率提取索引 =================
    base_indices = np.hstack((np.arange(filter_len // 2), np.arange(fftSizeRx - filter_len // 2, fftSizeRx)))

    frqShiftTx_Q = int(frequency_shift / adc_rate * ifftSizeTx)
    frqShiftRx_Q = int(frqShiftTx_Q * ratioFFT)
    frqShiftRx_PT = int(PT_frequency_shift / adc_rate * ifftSizeTx * ratioFFT)

    demusPos_Q = np.mod(base_indices + frqShiftRx_Q, fftSizeRx)
    demusPos_PT = np.mod(base_indices + frqShiftRx_PT, fftSizeRx)

    # ================= 初始化状态变量 =================

    NblkRx = int(data_sequence.shape[1] / pldRx)
    fftBufRx = np.zeros((num_pols, fftSizeRx), dtype=complex)

    out_len = int(data_sequence.shape[1] / downsample0)
    rxSym_Q = np.zeros((num_pols, out_len), dtype=complex)
    rxSym_PT = np.zeros((num_pols, out_len), dtype=complex)

    lofo_phaseRx_Q = 0

    # 扩展tr数量
    tr_size = 512 * 8 * 10 // (2 * 2 * 2 * 2 * 2)
    fftBufTr = np.zeros((2, tr_size), dtype=complex)
    pldtr = tr_size // 2
    TRblk = data_sequence.shape[1] // pldtr
    # 初始化
    tem_tao = 0
    fbrt_tr = fbrt0(tr_size)
    tr_estimator = TR_godard(tr_size, downsample0)
    tr_estimator.tr_2nd_en = int(_tr_2nd_en)
    if _tr_kp is not None:
        tr_estimator.phi_kp_n = _tr_kp
        tr_estimator.phi_kp_w = _tr_kp * 2
    # 日志
    trtao_log = np.zeros(TRblk)
    ted_real_log = np.zeros(TRblk)
    ted_imag_log = np.zeros(TRblk)
    ted_imag_ui_log = np.zeros(TRblk)
    lck_log = np.zeros(TRblk, dtype=int)

    # 开始tr
    for trblk in range(TRblk):
        idxTr = np.arange(pldtr) + trblk * pldtr
        fftBufTr = np.hstack((fftBufTr[:, pldtr:], data_sequence[:, idxTr]))
        tr_data = fft(fftBufTr, axis=1) / np.sqrt(tr_size)

        compensated_tr = np.zeros_like(tr_data)

        # ★ 可配置的测试偏移（替换原硬编码 -1）
        tr_data[0, :] = fbrt_tr.frac_delay_comp_rx(tr_data[0, :], _tr_test_offset)
        tr_data[1, :] = fbrt_tr.frac_delay_comp_rx(tr_data[1, :], _tr_test_offset)

        compensated_tr[0, :] = fbrt_tr.frac_delay_comp_rx(tr_data[0, :], tem_tao)
        compensated_tr[1, :] = fbrt_tr.frac_delay_comp_rx(tr_data[1, :], tem_tao)

        signal_tr = (tr_weights[0] * compensated_tr[0, :] + tr_weights[1] * compensated_tr[1, :])
        new_tao, ted_real, ted_imag, ted_imag_ui = tr_estimator.run(signal_tr, 0, 0)

        tem_tao = new_tao

        trtao_log[trblk] = new_tao
        ted_real_log[trblk] = ted_real
        ted_imag_log[trblk] = ted_imag
        ted_imag_ui_log[trblk] = ted_imag_ui
        lck_val = tr_estimator.ted_lck_ind_latch
        lck_log[trblk] = int(lck_val.item() if hasattr(lck_val, 'item') else lck_val)

        td_data = ifft(compensated_tr) * np.sqrt(tr_size)

        data_sequence[:, idxTr] = td_data[:, pldtr:]

    # ================= 主循环 =================
    for nblk in range(NblkRx):
        idxIn = np.arange(pldRx) + nblk * pldRx
        if idxIn[-1] >= data_sequence.shape[1]:
            break

        fftBufRx = np.hstack((fftBufRx[:, pldRx:], data_sequence[:, idxIn]))
        tmp_data = fft(fftBufRx, axis=1) / np.sqrt(fftSizeRx)

        compensated_data = tmp_data

        tmpQ_spec = compensated_data[:, demusPos_Q] * HsrrcRx_Q
        tmpPT_spec = compensated_data[:, demusPos_PT] * H_Rx_PT

        tmpQ_spec_list = []
        tmpPT_spec_list = []
        for pol in range(num_pols):
            tmpQ_spec_list.append(fddsWiAlias(tmpQ_spec[pol], filter_len / ifftSizeRx_Q))
            tmpPT_spec_list.append(fddsWiAlias(tmpPT_spec[pol], filter_len / ifftSizeRx_Q))
        tmpQ_spec = np.array(tmpQ_spec_list)
        tmpPT_spec = np.array(tmpPT_spec_list)

        tmpQ_time = ifft(tmpQ_spec, n=ifftSizeRx_Q, axis=1) * np.sqrt(ifftSizeRx_Q)
        tmpPT_time = ifft(tmpPT_spec, n=ifftSizeRx_Q, axis=1) * np.sqrt(ifftSizeRx_Q)

        phase_corr = np.exp(-1j * 2 * np.pi * lofo_phaseRx_Q)
        tmpQ_time = tmpQ_time * phase_corr

        lofo_phaseRx_Q += frqShiftRx_Q / fftSizeRx * pldRx

        idx_out = np.arange(ipldRx_Q) + nblk * ipldRx_Q
        valid_len = min(len(idx_out), rxSym_Q.shape[1] - idx_out[0])

        if valid_len > 0:
            start_idx = iolpRx_Q // 2
            rxSym_Q[:, idx_out[:valid_len]] = tmpQ_time[:, start_idx: start_idx + valid_len]
            rxSym_PT[:, idx_out[:valid_len]] = tmpPT_time[:, start_idx: start_idx + valid_len]

    # 频偏估计输出
    if _freq_out is not None:
        _freq_out["delta_f"] = tr_estimator.freq_loop_acc0

    # 截断
    valid_start = (olpTx_Q + iolpRx_Q) // 2
    tr_logs = {'trtao': trtao_log, 'ted_imag': ted_imag_log, 'lck': lck_log}
    return rxSym_Q[:, valid_start:], rxSym_PT[:, valid_start:], tr_logs

def snr(data:np.ndarray,
             symbol:np.ndarray,
             )-> Tuple[float,np.array]:
    cov_data = np.cov(symbol,data)[0][1]
    # compute <x,x>
    auto_data = np.cov(symbol, symbol)[0][0]
    #  t=<x,y>/<x,x>
    t_data = (cov_data * np.conj(auto_data)) / (auto_data * np.conj(auto_data))
    # t_data=1
    # z=y-tx
    z_data = data - t_data * symbol
    # snr=10lg(P(y-z)/P(z))
    snr = 10 * np.log10(np.var(np.sqrt(2)*(data - z_data))  / np.var(z_data) )

    nom_data=(data*np.conj(t_data))/(t_data*np.conj(t_data))
    return snr


def upsample(sequence: np.ndarray, upsample_ratio: int, max_t:int) -> np.ndarray:
    """
    Upsample sequence by upsample_ratio.

    Args:
        sequence (np.ndarray): sequence to be upsampled.
        upsample_ratio (int): upsample ratio.

    Returns:
        np.ndarray: the upsampled sequence.
    """
    logger.info("Upsampling sequence with factor %i", upsample_ratio)
    upsampled_sequence = np.zeros(len(sequence) * upsample_ratio, dtype=complex)
    upsampled_sequence[int(max_t) :: upsample_ratio] = sequence
    return upsampled_sequence

def complex_to_real(input_data: np.ndarray) -> np.ndarray:
    """
    Transform the input data of a complex np array of size n
    to a real np array of size 2n such that if the input data is
    [a_1+i*b_1, a_2+i*b_2, ..., a_n+i*b_n] then the output array
    is [a_1, b_1, a_2, b_2, ..., a_n, b_n].

    Args:
        input_data (np.ndarray): the input complex array of size n.

    Returns:
        np.ndarray: the output real array of size 2n.
    """
    out = np.zeros(2 * len(input_data))
    out[::2] = input_data.real
    out[1::2] = input_data.imag
    return out

def shift_sequence(
    sequence: np.ndarray, frequency_shift_value: float, sampling_rate: float
) -> np.ndarray:
    """
    Shift the sequence by frequency_shit_value.

    Args:
        sequence (np.ndarray): the sequence to be shifted.
        frequency_shift_value (float): the shift to apply in Hz.
        sampling_rate (float): the sampling rate in Hz.

    Returns:
        np.ndarray: shifted sequence.
    """
    logging.info("Shifting sequence with shift %f", frequency_shift_value * 1e-6)
    return sequence * np.exp(
        1j
        * 2
        * np.pi
        * np.arange(sequence.shape[0])
        * frequency_shift_value
        / sampling_rate
    )


def dual_dsp_bob_shared_clock_unshared_lo_sig_modified_PLL(

        sequence: np.ndarray,
        useful_data: np.ndarray,
        pilot_sequence: np.ndarray,
        train_sequence: np.ndarray,
        symbol: np.ndarray,
        symbol_rate: float,
        C_DSP_symbols: np.ndarray,
        C_symbol_rate: float,
        C_roll_off: float,
        C_frequencies: float,
        alice_photon_number: float,
        dac_rate: float,
        adc_rate: float,
        data_num_symbols: int,
        train_num_symbols: int,
        iter: int,
        roll_off: float,
        frequency_shift: float,
        zc_length: int,
        zc_root: int,
        zc_rate: float,
        Qtone_filtering_cutoff: float,
        Ctone_filtering_cutoff: float,
        Ptone_filtering_cutoff: float,
        process_subframes: bool,
        subframe_length: int,
        fir_size: int,
        excl=None,
        pilot_phase_filtering_size: int = 0,
        schema: DetectionSchema = SINGLE_POLARISATION_RF_HETERODYNE,
        debug: bool = False,
        electronic_sequence: Optional[np.ndarray] = None,
        electronic_shot_sequence: Optional[np.ndarray] = None,
        _freq_out=None,
        _freq_only=False,
        _tr_2nd_en=False,
        _tr_test_offset=0,
        _tr_kp=None,
) -> Tuple[Optional[List[np.ndarray]], Optional[List[np.ndarray]], Optional[List[np.ndarray]], Optional[float]]:
    """
    DSP in the case of a shared clock and an unshared local oscillator.

    This simplifies the DSP, since there is no clock difference.

    Args:
        data (np.ndarray): data after the QKD system on which to apply the DSP.
        pilot_sequence(np.ndarray): pilot data after the QKD system.
        train_sequence(np.ndarray): train sequence after the Txdsp.
        symbol(np.ndarray): Original quantum symbol,it is only used to calculate the signal-to-noise ratio, not for the RxDSP process.
        symbol_rate (float): symbol rate in Symbols per second.
        alice_photon_number (float): Alice average photon number.
        dac_rate (float): DAC rate in Hz.
        adc_rate (float): ADC rate in Hz.
        data_num_symbols (int): number of sent symbols per group.
        train_num_symbols: number of train data to generate per group.
        iter(int): The number of groups.
        roll_off (float): roll off value for the RRC filter
        frequency_shift (float): frequency shift of the quantum data in Hz.
        zc_length (int): length of the Zadoff-Chu sequence.
        zc_root (int): root of the Zadoff-Chu sequence.
        zc_rate (float): rate of the Zadoff-Chu sequence.
        Qtone_filtering_cutoff (float): cutoff for the FIR filter for the quantum signal filtering, in Hz.
        Ptone_filtering_cutoff (float): cutoff for the FIR filter for the pilot filtering, in Hz.
        process_subframes (bool, optional): if the data should be processed at subframes. Defaults to False.
        subframe_length (int, optional): if the previous parameter is True, the length, in samples, of the subframe. Defaults to 0.
        fir_size (int, optional): FIR size. Defaults to 500.
        excl (Optional[List[Tuple[float, float]]], optional): exclusion zones for the research of pilots (i.e. frequencies where we are sure the pilots are not), given as a list of tuples of float, each elements defining excluded segment (start frequency, stop frequency).
        pilot_phase_filtering_size (int, optional): Size of the uniformed filter to apply to the phase of the recovered pilots for correction. Defaults to 0.
        schema (DetectionSchema, optional): detection schema to use for the DSP. Defaults to qosst_core.schema.emission.SINGLE_POLARISATION_RF_HETERODYNE.
        debug (bool, optional): wether to return a debug dict. Defaults to False.
        electronic_sequence (bool, optional): electronic noise sequence. Defaults to none.
        electronic_shot_sequence(bool, optional): totol noise sequence. Defaults to none.
    Returns:
        Tuple[Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray]]: array of symbols, electronic_DSP_symbols,electronic_shot_DSP_symbols.
    """
    logger.warning("Using untested DSP.")
    logger.info("Starting DSP with shared clock and unshared local oscillator.")
    logger.warning("This is specialized DSP that was less tested than the general DSP.")

    if schema != SINGLE_POLARISATION_RF_HETERODYNE:
        logging.critical(
            "This specialized DSP was not intended for another schema than SINGLE_POLARISATION_RF_HETERODYNE. Aborting."
        )
        return None, None, None

    if debug:
        logger.info("Debug mode is on.")
        dsp_debug = DSPDebug()
    else:
        dsp_debug = None
    # fig, (ax1, ax2) = plt.subplots(2, 1, layout='constrained')
    # ax1.psd(useful_data, 512, adc_rate, color='red')
    # ax1.set_ylabel("quantum")
    # # ax2.psd(electronic_sequence, 512, adc_rate, color='red')
    # # ax2.set_ylabel("electronic")
    # # ax3.psd(electronic_shot_sequence, 512, adc_rate, color='red')
    # # ax3.set_ylabel("totol")
    # ax2.psd(pilot_sequence, 512, adc_rate, color='red')
    # ax2.set_ylabel("pilot")
    # ax1.set_ylim(-140, -110)
    # ax2.set_ylim(-140, -90)
    # # ax3.set_ylim(-200, -90)
    # # ax4.set_ylim(-200, -90)
    # plt.show()
    # plt.figure()
    # plt.scatter(np.real(pilot_sequence), np.imag(pilot_sequence))
    # plt.ylabel('p')
    # plt.xlabel('x')
    # # plt.ylim(-2, 2)
    # # plt.xlim(-2, 2)
    # plt.title('Constellation of pilot with fast-fading phase')
    # plt.show()
    # fig, ax1 = plt.subplots(1, 1, layout='constrained')
    # ax1.psd(useful_data, 512, 5e9, color='r', linewidth=2)
    # plt.show()

    # 将DSP数据映射到IQ调制器上
    # symbol = complex_to_real(symbol)
    # aa = np.sqrt(2 * alice_photon_number / np.var(np.real(symbol))) * np.real(symbol)
    # alice_IQ_symbols = complex_to_real(np.sqrt(2 * alice_photon_number / np.var(symbol)) * symbol)

    P_fre_min =1.7e9
    P_fre_max = 2.1e9
    # 找pilot的中心频率
    f_pilot_center = find_center_freq(pilot_sequence, adc_rate, P_fre_min, P_fre_max, excl, PQ=True)

    # 将pilot中频调制恢复到基频
    useful_data_ori=useful_data
    downfreq_Xdata_sequence = downfreq(useful_data_ori, adc_rate, f_pilot_center, int(frequency_shift),fir_size, symbol_rate*(1+roll_off)*1)
    downfreq_XPT_sequence = downfreq(useful_data_ori, adc_rate, f_pilot_center, int(0), fir_size,
                                     Ptone_filtering_cutoff)
    downfreq_Ydata_sequence = downfreq(pilot_sequence, adc_rate, f_pilot_center,
                                       int(frequency_shift), fir_size, symbol_rate*(1+roll_off)*1)
    # downfreq_data_sequence = downfreq(useful_data_ori, adc_rate, f_pilot_center,
    #                                   int( frequency_shift), fir_size, 0.7e9)
    downfreq_pilot_sequence = downfreq_pilot(pilot_sequence, adc_rate, f_pilot_center,0, fir_size, Ptone_filtering_cutoff)
    downfreq_zc_sequence= downfreq(useful_data, adc_rate, f_pilot_center-1.7e9, 0,fir_size, 0.3e9)
    # downfreq_pilot_sequence=downfreq_XPT_sequence
    # fig, (ax1,ax2) = plt.subplots(2, 1, layout='constrained')
    # ax1.psd(downfreq_pilot_sequence, 512, 5e9, color='r', linewidth=2)
    # ax2.psd(downfreq_zc_sequence, 512, 5e9, color='r', linewidth=2)
    # ax1.set_ylim(-170, -90)
    # ax2.set_ylim(-170, -90)
    # plt.show()
    # # 信号找头
    downsample0 = adc_rate / symbol_rate
    # # 下采样前zc找头

    # plt.scatter(np.real(downfreq_pilot_sequence[0:int(len(downfreq_pilot_sequence)/2)]), np.imag(downfreq_pilot_sequence[0:int(len(downfreq_pilot_sequence)/2)]))
    # plt.ylabel('p')
    # plt.xlabel('x')
    # # plt.ylim(-2, 2)
    # # plt.xlim(-2, 2)
    # plt.title('Constellation of sended QAM Symbols')
    # plt.show()
    # 所需要的量子信号的总数量812319 -0.039
    # snr_Q
    downfreq_data_sequence0 = downfreq_zc_sequence[0:int(1e7)]
    # plt.plot(downfreq_data_sequence0)
    # plt.show()
    downfreq_data_sequence0=np.concatenate((np.zeros(200000),downfreq_data_sequence0))
    NUM_up = int(data_num_symbols * iter + train_num_symbols * (iter )) * downsample0
    if zc_rate == 0:
        zc_rate = dac_rate
    # 通过zc找到头尾
    begin_zc, end_zc = synchronisation_zc(
        downfreq_data_sequence0,
        zc_root,
        zc_length,
        resample=adc_rate / zc_rate,
    )

    # end_zc=1248211
    # zc的尾是信号的头
    begin_data = int(end_zc)
    # begin_data = int(end_zc - 400000)
    # begin_data = int(end_zc + 400000)
    # begin_data = int(end_zc + 400000)
    end_data = int(begin_data + NUM_up)
    # aa=electronic_sequence[0:int(15e6)]
    downfreq_electronic_sequence = downfreq(electronic_sequence[-len(electronic_shot_sequence):], adc_rate,f_pilot_center,frequency_shift, fir_size,
                                            symbol_rate*(1+roll_off)*1)
    downfreq_electronic_shot_sequence = downfreq(electronic_shot_sequence, adc_rate, f_pilot_center,frequency_shift, fir_size,
                                                 symbol_rate*(1+roll_off)*1)



    # downfreq_data_sequence = downfreq(useful_data, adc_rate, f_pilot_center-frequency_shift, fir_size, 2e9)
    downfreq_Xdata_sequence = downfreq_Xdata_sequence[begin_data:end_data]
    downfreq_XPT_sequence=downfreq_XPT_sequence[begin_data:end_data]
    downfreq_Ydata_sequence = downfreq_Ydata_sequence[begin_data:end_data]
    downfreq_electronic_sequence = downfreq_electronic_sequence[begin_data:end_data]
    downfreq_pilot_sequence = downfreq_pilot_sequence[begin_data:end_data]
    downfreq_electronic_shot_sequence = downfreq_electronic_shot_sequence[begin_data:end_data]
    # data0 = np.var(downfreq_data_sequence)
    # sequence=sequence[1+end_zc-begin_zc+200000:len(sequence)-1]-np.sqrt(4) * np.exp(
    #         1j * 2 * np.pi * np.arange(sequence[1+end_zc-begin_zc+200000:len(sequence)-1].shape[0]) * 0.3e9 / adc_rate)
    # sequence = sequence[1 + end_zc - begin_zc + 200000:len(sequence) - 1]
    # fig, (ax1,ax2) = plt.subplots(2, 1, layout='constrained')
    # ax1.psd(downfreq_pilot_sequence, 512, 5e9, color='r', linewidth=2)
    # ax2.psd(downfreq_Xdata_sequence, 512, 5e9, color='r', linewidth=2)
    # ax1.set_ylim(-200, -90)
    # ax2.set_ylim(-200, -90)
    # plt.show()
    # plt.scatter(np.real(downfreq_pilot_sequence[0:int(len(downfreq_pilot_sequence) / 2)]),
    #             np.imag(downfreq_pilot_sequence[0:int(len(downfreq_pilot_sequence) / 2)]))
    # plt.ylabel('p')
    # plt.xlabel('x')
    # # plt.ylim(-2, 2)
    # # plt.xlim(-2, 2)
    # plt.title('Constellation of sended QAM Symbols')
    # plt.show()


    # 补快变相位噪声
    subframe_XIdata = np.real(downfreq_Xdata_sequence)
    subframe_XQdata = np.imag(downfreq_Xdata_sequence)
    pilot_Idata = np.real(downfreq_pilot_sequence)
    pilot_Qdata = np.imag(downfreq_pilot_sequence)

    subframe_after_XIdata = (subframe_XIdata * pilot_Idata + subframe_XQdata * pilot_Qdata) / (np.abs(downfreq_pilot_sequence))
    subframe_after_XQdata = (subframe_XIdata * pilot_Qdata - subframe_XQdata * pilot_Idata) / (np.abs(downfreq_pilot_sequence))
    subframe_after_Xdata = subframe_after_XIdata -1j * subframe_after_XQdata

    subframe_YIdata = np.real(downfreq_Ydata_sequence)
    subframe_YQdata = np.imag(downfreq_Ydata_sequence)
    pilot_Idata = np.real(downfreq_pilot_sequence)
    pilot_Qdata = np.imag(downfreq_pilot_sequence)

    subframe_after_YIdata = (subframe_YIdata * pilot_Idata + subframe_YQdata * pilot_Qdata) / (
        np.abs(downfreq_pilot_sequence))
    subframe_after_YQdata = (subframe_YIdata * pilot_Qdata - subframe_YQdata * pilot_Idata) / (
        np.abs(downfreq_pilot_sequence))
    subframe_after_Ydata = subframe_after_YIdata - 1j * subframe_after_YQdata
    # pilot_after_Idata = (subframe_Idata * pilot_Idata + subframe_Qdata * pilot_Qdata) / (np.abs(downfreq_data_sequence))
    # pilot_after_Qdata = (subframe_Qdata * pilot_Idata - subframe_Idata * pilot_Qdata) / (np.abs(downfreq_data_sequence)) *8
    # pilot_after_data = pilot_after_Idata - 1j * pilot_after_Qdata
    downfreq_Xdata_sequence=subframe_after_Xdata
    downfreq_Ydata_sequence = subframe_after_Ydata

    ratioFFT = 1
    sps = 4
    fftsize = 512 * 8
    signal_EN = 1
    pt_frequency_shift = 0e9



    useful_symbol, PT_symbol, tr_logs = lineareq_QP_DualPol_PLL(signal_EN, np.vstack((downfreq_Xdata_sequence,downfreq_Ydata_sequence)), fftsize, sps, adc_rate, symbol_rate,
                                             roll_off, frequency_shift, pt_frequency_shift, _freq_out=_freq_out,
                                             _tr_2nd_en=_tr_2nd_en, _tr_test_offset=_tr_test_offset,
                                             _tr_kp=_tr_kp)

    if _freq_only:
        return None

    useful_Xsymbol=useful_symbol[0,:]
    useful_Ysymbol = useful_symbol[1, :]

    # useful_Xsymbol = lineareq(signal_EN,
    #                                                downfreq_Xdata_sequence,
    #                                                fftsize, sps, adc_rate, symbol_rate,
    #                                                roll_off, frequency_shift)
    # useful_Ysymbol = lineareq(signal_EN,
    #                                                downfreq_Ydata_sequence,
    #                                                fftsize, sps, adc_rate, symbol_rate,
    #                                                roll_off, frequency_shift)
    # useful_Xsymbol, PT_Xsymbol = lineareq_QP(signal_EN,
    #                                                downfreq_Xdata_sequence,
    #                                                fftsize, sps, adc_rate, symbol_rate,
    #                                                roll_off, frequency_shift, pt_frequency_shift)
    # useful_Ysymbol, PT_Ysymbol = lineareq_QP(signal_EN,
    #                                          downfreq_Ydata_sequence,
    #                                          fftsize, sps, adc_rate, symbol_rate,
    #                                          roll_off, frequency_shift, pt_frequency_shift)

    signal_EN = 0
    useful_shot_symbolX = lineareq(signal_EN, downfreq_electronic_shot_sequence, fftsize, sps, adc_rate, symbol_rate,
                                   roll_off, frequency_shift)
    useful_ele_symbolX = lineareq(signal_EN, downfreq_electronic_sequence, fftsize, sps, adc_rate, symbol_rate,
                                  roll_off, frequency_shift)


    interval = data_num_symbols + train_num_symbols
    useful_Xsymbol = useful_Xsymbol[:int(np.floor(len(useful_Xsymbol) // interval) * interval)]
    useful_Ysymbol = useful_Ysymbol[:int(np.floor(len(useful_Ysymbol) // interval) * interval)]
    useful_ele_symbol = useful_ele_symbolX[:len(useful_Xsymbol)]
    useful_shot_symbol = useful_shot_symbolX[:len(useful_Xsymbol)]
    DSP_symbols0 = symbol[:int(len(useful_Xsymbol) *(data_num_symbols/(data_num_symbols+train_num_symbols)))]
    train_sequence =train_sequence[:int(len(useful_Xsymbol) *(train_num_symbols/(data_num_symbols+train_num_symbols)))]

    DSP_symbols=np.vstack((DSP_symbols0, np.zeros(len(DSP_symbols0))))
    train_sequence=np.vstack((train_sequence, np.zeros(len(train_sequence))))

    # 预先计算所有需要的索引
    total_symbols = len(DSP_symbols[0, :])
    iter = total_symbols // data_num_symbols
    block_size = data_num_symbols + train_num_symbols

    # 预先计算所有块的起始和结束索引
    all_num1 = (np.arange(iter + 1) * block_size).astype(int)
    all_num2 = all_num1 + train_num_symbols
    all_num3 = all_num2 + data_num_symbols

    # 处理边界情况，确保不越界
    all_num2 = np.minimum(all_num2, len(useful_Xsymbol))
    all_num3 = np.minimum(all_num3, len(useful_Xsymbol))

    # 收集所有切片索引
    qpsk_slices = []
    data_slices = []

    for i in range(iter ):
        if all_num1[i] < all_num2[i]:  # 确保有QPSK数据
            qpsk_slices.append(slice(all_num1[i], all_num2[i]))
        if all_num2[i] < all_num3[i]:  # 确保有数据
            data_slices.append(slice(all_num2[i], all_num3[i]))

    # 一次性连接所有切片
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

    # 优化 vstack 操作 - 使用预先分配的方式
    def optimized_vstack(arr1, arr2):
        """优化的垂直堆叠函数"""
        if len(arr1) == 0 or len(arr2) == 0:
            return np.array([])

        result = np.empty((2, max(len(arr1), len(arr2))), dtype=arr1.dtype)
        result[0, :len(arr1)] = arr1
        result[1, :len(arr2)] = arr2
        return result

    # 创建最终结果

    useful_data0 = complex_to_real((useful_Xdata))
    symbol = complex_to_real((DSP_symbols[0, :]))
    cov_data = np.cov(symbol, useful_data0)[0][1]
    # compute <x,x>
    auto_data = np.cov(symbol, symbol)[0][0]
    #  t=<x,y>/<x,x>
    t_data = (cov_data * np.conj(auto_data)) / (auto_data * np.conj(auto_data))
    # t_data=1
    # z=y-tx
    z_data = useful_data0 - t_data * symbol
    snr_Ps0 = 10 * np.log10(np.var(np.sqrt(2) * (useful_data0 - z_data)) / np.var(z_data))
    aa = np.sum(np.abs(useful_Xdata))

    shot_X = np.var(complex_to_real(useful_shot_symbolX)) - np.var(complex_to_real(useful_ele_symbolX))
    shot_Y=shot_X
    # shot_Y = np.var(complex_to_real(useful_shot_symbolY)) - np.var(complex_to_real(useful_ele_symbolY))
    vel_X = np.var(complex_to_real(useful_ele_symbolX)) / shot_X
    # vel_Y = np.var(complex_to_real(useful_ele_symbolY)) / shot_Y
    vel_Y = vel_X
    vel = np.vstack((vel_X, vel_Y))
    useful_Xdata = real_to_complex(complex_to_real(useful_Xdata) / np.sqrt(shot_X))
    useful_Ydata = real_to_complex(complex_to_real(useful_Ydata) / np.sqrt(shot_Y))
    useful_XQPSK = real_to_complex(complex_to_real(useful_XQPSK) / np.sqrt(shot_X))
    useful_YQPSK = real_to_complex(complex_to_real(useful_YQPSK) / np.sqrt(shot_Y))

    useful_QPSK = optimized_vstack(useful_XQPSK, useful_YQPSK)
    useful_data = optimized_vstack(useful_Xdata, useful_Ydata)


    # ========== 2026/05/14 注释掉 MIMO 算法，改用纯 TR 输出 ==========
    tdeq = TDEQ(10, np.var(useful_shot_symbolX), np.var(useful_ele_symbolX))  # 时域均衡器
    pscr = PSCR(10)  # 相位恢复器
    equalized_data = np.empty((2, 0))  # 均衡后的数据
    del_DSP_symbols = np.empty((2, 0))  # 对应的发送符号
    equalized_ts = np.empty((2, 0))  # 均衡后的数据
    del_ts_symbols = np.empty((2, 0))
    # 功率统计（用于调试）
    # for n in range(0, int(iter) - 1):
    #     MIMO_data=useful_data[:, n * data_num_symbols: (n + 1) * data_num_symbols]
    #     MIMO_QPSK=useful_QPSK[:, n * train_num_symbols: (n + 1) * train_num_symbols]
    #     MIMO_train=train_sequence[:, n * train_num_symbols: (n + 1) * train_num_symbols]
    #     rxTD_split, rxTs_split = tdeq.run(MIMO_data, MIMO_QPSK)
    #     # rxTD_split, rxTs_split, deRot, deRot_old, phiErr = pscr.run(rxTD_split, rxTs_split, MIMO_train)
    #     tdeq.Wupd(MIMO_train, rxTs_split,MIMO_QPSK, np.zeros(2), np.zeros(2))
    #     equalized_data=np.hstack((equalized_data, rxTD_split))
    #     del_DSP_symbols=np.hstack((del_DSP_symbols, DSP_symbols[:,n * data_num_symbols: (n + 1) * data_num_symbols]))
    W_history_X = np.vstack((np.array([], dtype=complex), np.array([], dtype=complex))).T
    W_history_Y = np.vstack((np.array([], dtype=complex), np.array([], dtype=complex))).T
    W_ts_X=np.vstack((np.array([], dtype=complex), np.array([], dtype=complex))).T
    W_ts_Y=np.vstack((np.array([], dtype=complex), np.array([], dtype=complex))).T
    CR_Err=np.vstack((np.array([], dtype=complex), np.array([], dtype=complex))).T
    for n in range(0, int(iter) - 1):
        MIMO_data = useful_data[:, n * data_num_symbols: (n + 1) * data_num_symbols]
        MIMO_QPSK = useful_QPSK[:, n * train_num_symbols: (n + 1) * train_num_symbols]
        MIMO_train = train_sequence[:, n * train_num_symbols: (n + 1) * train_num_symbols]
        MIMO_train[1, :] = 0
        #
        # 1. 时域均衡：补偿信道失真
        # 注意：这里的 rxTs_split 是原始输出，我们叫它 original_eq_out
        rxTD_split_eq, original_eq_out, bb = tdeq.run(MIMO_data, MIMO_QPSK, MIMO_QPSK)

        # rxTD_split_eq=MIMO_data
        # original_eq_out=MIMO_QPSK
        # 2. MIMO更新：使用原始输出计算误差并更新均衡器系数
        #    注意：这里 poErr 和 phiErr 应该是0，因为相位问题由PSCR独立处理
        # tdeq.Wupd(MIMO_train, original_eq_out, MIMO_QPSK, np.zeros(2), np.zeros(2))

        # 3. 相位恢复：将原始均衡输出送入PSCR进行相位校正
        #    pscr.run 会就地修改它的输入，所以我们传递一个副本以保持 original_eq_out 不变
        #    或者，让 pscr.run 返回一个新数组而不是就地修改
        #    这里我们假设它返回新数组，这是更好的实践
        corrected_td, corrected_ts, deRot, deRot_old, phiErr = pscr.run(rxTD_split_eq.copy(), original_eq_out.copy(),
                                                                        MIMO_train)
        # deRot_old=np.zeros(2)
        # 4. 更新均衡器：使用相位恢复后的误差更新均衡器系数
        tdeq.Wupd_modified(MIMO_train, corrected_ts, MIMO_QPSK, deRot_old, np.zeros(2))
        # corrected_td=rxTD_split_eq
        # 5. 最终输出：这一轮的最终输出是经过相位校正的信号
        #    在你的代码中，用于拼接的应该是经过所有处理的最终信号
        #    你的 hstack 应该使用 corrected_td

        equalized_data = np.hstack((equalized_data, corrected_td))
        del_DSP_symbols = np.hstack((del_DSP_symbols, DSP_symbols[:, n * data_num_symbols: (n + 1) * data_num_symbols]))
        equalized_ts = np.hstack((equalized_ts, corrected_ts))
        del_ts_symbols = np.hstack((del_ts_symbols, train_sequence[:, n * train_num_symbols: (n + 1) * train_num_symbols]))
        W_history_X=np.vstack((W_history_X, np.vstack((tdeq.CoeQKD[0,:],tdeq.CoeQKD[1,:])).T))
        W_history_Y = np.vstack((W_history_Y, np.vstack((tdeq.CoeQKD[2,:],tdeq.CoeQKD[3,:])).T))
        W_ts_X = np.vstack((W_ts_X, np.vstack((tdeq.Coe[0, :], tdeq.Coe[1, :])).T))
        W_ts_Y = np.vstack((W_ts_Y, np.vstack((tdeq.Coe[2, :], tdeq.Coe[3, :])).T))
        # CR_Err=np.vstack((CR_Err, phiErr))
    equalized_data_x = equalized_data[0, :]
    del_DSP_symbols_x = del_DSP_symbols[0, :]
    # ========== 2026/05/14 MIMO 注释结束 ==========

    # ========== 2026/05/14 新增：直接使用 TR 输出，跳过 MIMO ==========
    # num_data = useful_data.shape[1]
    # equalized_data = useful_data
    # del_DSP_symbols = DSP_symbols[:, :num_data]
    # equalized_data_x = equalized_data[0, :]
    # del_DSP_symbols_x = del_DSP_symbols[0, :]
    # ========== 2026/05/14 新增结束 ==========
    # smoothed_mse = np.convolve(np.array(CR_Err.T[0, :]), np.ones(100) / 100, mode='valid')
    #
    # plt.plot(np.abs(smoothed_mse))
    # plt.plot(np.abs(CR_Err.T[1, :]))
    # plt.plot(np.abs(W_ts_X.T[0, :]))
    # plt.plot(np.abs(W_ts_X.T[1, :]))
    # plt.show()
    # plt.plot(np.abs(W_ts_Y.T[0, :]))
    # plt.plot(np.abs(W_ts_Y.T[1, :]))
    # plt.show()
    # plt.plot(np.abs(W_history_X.T[0,:]))
    # plt.plot(np.abs(W_history_X.T[1, :]))
    # # plt.plot(np.abs(W_history_Y.T[0, :]))
    # # plt.plot(np.abs(W_history_Y.T[1, :]))
    # plt.show()



    # equalized_data_x = correct_noise_data(
    #     useful_Xdata,
    #     train_sequence[0,:],
    #     # np.tile(train_sequence,  int(iter+1)),
    #     useful_XQPSK,
    #     0,
    #     adc_rate,
    #     filter_size=pilot_phase_filtering_size,
    #     interval=iter,
    #     DSP_data=train_sequence
    # )
    # del_DSP_symbols_x = DSP_symbols[0]

    # ========== 2026/05/14 注释掉：snr_ts 计算依赖 MIMO 中间变量 equalized_ts/del_ts_symbols，MIMO 已关闭 ==========
    # useful_data = complex_to_real((equalized_ts[0,:]))
    # symbol = complex_to_real((del_ts_symbols[0,:]))
    # cov_data = np.cov(symbol, useful_data)[0][1]
    # # compute <x,x>
    # auto_data = np.cov(symbol, symbol)[0][0]
    # #  t=<x,y>/<x,x>
    # t_data = (cov_data * np.conj(auto_data)) / (auto_data * np.conj(auto_data))
    # # t_data=1
    # # z=y-tx
    # z_data = useful_data - t_data * symbol
    # snr_ts = 10 * np.log10(np.var(np.sqrt(2) * (useful_data - z_data)) / np.var(z_data))
    # ========== 2026/05/14 注释结束 ==========
    snr_ts = 0

    useful_data = complex_to_real((equalized_data_x))
    symbol = complex_to_real((del_DSP_symbols_x))
    cov_data = np.cov(symbol, useful_data)[0][1]
    # compute <x,x>
    auto_data = np.cov(symbol, symbol)[0][0]
    #  t=<x,y>/<x,x>
    t_data = (cov_data * np.conj(auto_data)) / (auto_data * np.conj(auto_data))
    # t_data=1
    # z=y-tx
    z_data = useful_data - t_data * symbol
    snr_Q = 10 * np.log10(np.var(np.sqrt(2) * (useful_data - z_data)) / np.var(z_data))
    aa = 5
    equalized_data = process_2d_array_loop(equalized_data, data_num_symbols, aa)
    del_DSP_symbols = process_2d_array_loop(del_DSP_symbols, data_num_symbols, aa)
    if _freq_out is not None:
        _freq_out["delta_f"] = 0.0
    return equalized_data, del_DSP_symbols, vel, tr_logs, snr_Ps0
