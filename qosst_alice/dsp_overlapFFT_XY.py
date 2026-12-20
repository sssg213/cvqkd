# qosst-alice - Alice module of the Quantum Open Software for Secure Transmissions.
# Author: Lu Fan
# Date: 2025/4/29



import logging
from typing import Tuple, Type
import numpy as np
from numpy.fft import fft,ifft
from scipy import signal
from qosst_core.utils import QOSSTPath
from qosst_core.modulation.modulation import Modulation
from qosst_core.comm.zc import zcsequence
from qosst_core.comm.filters import root_raised_cosine_filter, rect_filter
import qosst_core.comm.filters_FFT as filters
from qosst_bob.dsp.zc import synchronisation_zc
import matplotlib.pyplot as plt
import scipy.signal as signal
from matplotlib.ticker import MultipleLocator
# from qosst_bob.dsp.pilots import (
#     recover_tone,
#     find_one_pilot,
#     find_two_pilots,
#     correct_noise,
#     equivalent_adc_rate_one_pilot,
# )

logger = logging.getLogger(__name__)

def dsp_alice_params_QC(
    data_variance: float,
    data_modulation_size:int,
    data_modulation_cls:Type[Modulation],
    data_num_symbols:int,
    iter:int,
    train_variance:float,
    train_modulation_size:int,
    train_modulation_cls:Type[Modulation] ,
    train_num_symbols:int,
    pilots_frequencies:np.ndarray,
    pilots_amplitudes:np.ndarray,
    C_variance:float,
    C_frequencies:float,
    C_modulation_cls:Type[Modulation] ,
    C_symbol_rate: float,
    C_roll_off: float,
    symbol_rate: float,
    roll_off: float,
    frequency_shift: float,
    zc_length: int,
    zc_root: int,
    zc_rate: float,
zc_freq:float,
    num_zeros_start: int,
    num_zeros_end: int,
    dac_rate: float,
    pulsed: bool = False,
    load_final_sequence: bool = False,
    save_final_sequence: bool = False,
    final_sequence_path: QOSSTPath = "",
    save_quantum_sequence: bool = False,
    quantum_sequence_path: QOSSTPath = "",
    load_symbols: bool = False,
    save_symbols: bool = False,
    symbols_path: QOSSTPath = "",
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Use the DSP of Alice to generate the sequence to the DAC using parameters.

    Args:
        data_variance (float): variance of the modulation to generate.
        data_modulation_size (int): modulation size in case of a finite modulation. Must be a power of 2. Must be a square for QAM. Set any value for Gaussian.
        data_modulation_cls (Type[Modulation]): modulation class to generate the symbols.
        data_num_symbols (int): number of symbols to generate per group.
        iter(int): The number of groups.
        train_variance(float): variance of the train data to generate.
        train_modulation_size(int): modulation size in case of a finite modulation of the train data. Must be a power of 2. Must be a square for QAM. Set any value for Gaussian.
        train_modulation_cls(Type[Modulation]): modulation class to generate the train data.
        train_num_symbols: number of train data to generate per group.
        symbol_rate (float): symbol rate of quantum data. Must be less than the dac rate.
        roll_off (float): roll off. Must be between 0 and 1.
        frequency_shift (float): frequency shift of the sequence to send.
        zc_length (int): length of the Zadoff-Chu sequence. Must be coprime with the root.
        zc_root (int): root of the Zadoff-Chu sequence. Must be coprime with the length.
        zc_rate (float): rate of the Zadoff-Chu sequence. Must be less than the DAC rate. If 0 is given, the DAC rate is used.
        num_zeros_start (int): number of zeros to pad before the Zadoff-Chu sequence.
        num_zeros_end (int): number of zeros to pad after the end of the sequence.
        dac_rate (float): dac rate.
        pulsed (bool, optional): if False, raised cosine filtering is used. If True, rectangular filtering is used. Defaults to False.
        load_final_sequence (bool, optional): load the final sequence instead of generating it if True. Defaults to False.
        save_final_sequence (bool, optional): save the final sequence if True. Defaults to False.
        final_sequence_path (QOSSTPath, optional): path to load or save the final sequence. Defaults to "".
        save_quantum_sequence (bool, optional): save the quantum sequence if True. Defaults to False.
        quantum_sequence_path (QOSSTPath, optional): path to save the quantum sequence. Defaults to "".
        load_symbols (bool, optional): load the symbols instead of generating them if True. Defaults to False.
        save_symbols (bool, optional): save the symbols if True. Defaults to False.
        symbols_path (QOSSTPath, optional): path to load or save the quantum symbols. Defaults to "".

    Returns:
        Tuple[np.ndarray, np.ndarray, np.ndarray]: sequence to send, train sequence, symbols.
    """

    if load_final_sequence:
        logger.info(
            "Loading final sequence is on. Loading final sequence from %s, quantum sequence from %s and symbols from %s. Bypassing DSP.",
            final_sequence_path,
            quantum_sequence_path,
            symbols_path,
        )
        try:
            res = (
                np.load(final_sequence_path),
                np.load(quantum_sequence_path),
                np.load(symbols_path),
            )
        except FileNotFoundError:
            logger.critical("Loading files from config failed.")
            res = (None, None, None)
        return res
    logger.info(" DSP.")
    # Get modulation and generate a baseband data sequence
    data_sequenceX = generate_baseband_sequence(
        modulation_cls=data_modulation_cls,
        variance=data_variance,
        modulation_size=data_modulation_size,
        num_symbols=data_num_symbols*iter,
        load_symbols=load_symbols,
        load_symbols_path=symbols_path,
        save_symbols=save_symbols,
        save_symbols_path=symbols_path,
    )
    data_sequenceY = generate_baseband_sequence(
        modulation_cls=data_modulation_cls,
        variance=data_variance,
        modulation_size=data_modulation_size,
        num_symbols=data_num_symbols * iter,
        load_symbols=load_symbols,
        load_symbols_path=symbols_path,
        save_symbols=save_symbols,
        save_symbols_path=symbols_path,
    )
    # data_sequenceY=np.zeros_like(data_sequenceY)
    symbols = np.copy(np.vstack((data_sequenceX, (data_sequenceY))).T)
    # plt.figure()
    # plt.scatter(np.real(symbols), np.imag(symbols))
    # plt.ylabel('p')
    # plt.xlabel('x')
    # # plt.ylim(-4, 4)
    # # plt.xlim(-4, 4)
    # plt.title('Constellation of sended Gaussian Symbols with 95.5% range')
    # plt.show()
    # plt.plot(np.abs(symbols))
    # plt.show()
    # Get modulation and generate a baseband train sequence

    train_sequence_X = generate_baseband_sequence(
        modulation_cls=train_modulation_cls,
        variance=train_variance,
        modulation_size=train_modulation_size,
        num_symbols=train_num_symbols*(iter+1) ,
        load_symbols=load_symbols,
        load_symbols_path=symbols_path,
        save_symbols=save_symbols,
        save_symbols_path=symbols_path,
    )
    # train_sequence_X=np.tile(train_sequence_X, iter+1)
    train_sequence_Y = generate_baseband_sequence(
        modulation_cls=train_modulation_cls,
        variance=train_variance,
        modulation_size=train_modulation_size,
        num_symbols=train_num_symbols *(iter+1) ,
        load_symbols=load_symbols,
        load_symbols_path=symbols_path,
        save_symbols=save_symbols,
        save_symbols_path=symbols_path,
    )
    # train_sequence_Y = np.tile(train_sequence_Y, iter + 1)
    # train_sequence_Y=np.zeros_like(train_sequence_Y)
    # Add train sequence to the quantum sequence
    sequence_withtrainX= add_train(data_sequenceX, train_sequence_X, data_num_symbols,train_num_symbols,iter)
    sequence_withtrainY = add_train(data_sequenceY, train_sequence_Y, data_num_symbols, train_num_symbols, iter)

    # Cdata_sequence=sequence_withtrain
    #DSP of Q
    C2Q_pr=-1000
    # sps0 = 4
    fftsize=512*8
    buswidth=int(fftsize/2)
    pldTx_Q=buswidth
    olpTx_Q=buswidth
    fftSizeTx_Q=pldTx_Q+olpTx_Q


    sps0=int(dac_rate / symbol_rate)

    ipldTx=pldTx_Q*sps0
    iolpTx=olpTx_Q*sps0
    ifftSizeTx=ipldTx+iolpTx

    HsrrcTx_Q=filters.FilterSRRC(fftSizeTx_Q*sps0,sps0,roll_off).H


    hsrrcPos_Q=np.where(abs(HsrrcTx_Q)>1e-8)[0]

    frqShiftTx_Q=int(frequency_shift/dac_rate*ifftSizeTx)


    muxPos_Q=np.hstack((np.arange(len(hsrrcPos_Q)//2),np.arange(ifftSizeTx-len(hsrrcPos_Q)//2,ifftSizeTx)))


    muxPos_Q=np.mod(muxPos_Q+frqShiftTx_Q,ifftSizeTx)


    lofo_phaseTx_Q=0
    lofo_phaseTx_C = 0

    NblkTx=int(np.floor(len(sequence_withtrainX)/pldTx_Q))
    txsigX=np.zeros(ipldTx*NblkTx,dtype=complex)
    txsigY = np.zeros(ipldTx * NblkTx, dtype=complex)

    fftBufTx_Q_X=np.zeros(fftSizeTx_Q,dtype=complex)
    fftBufTx_Q_Y = np.zeros(fftSizeTx_Q, dtype=complex)

    for nblk in range(NblkTx):
        idxIn_Q=np.arange(pldTx_Q)+nblk*pldTx_Q
        idxOut=np.arange(ipldTx) + nblk * ipldTx

        fftBufTx_Q_X=np.hstack((fftBufTx_Q_X[pldTx_Q:],sequence_withtrainX[idxIn_Q]))
        fftBufTx_Q_Y = np.hstack((fftBufTx_Q_Y[pldTx_Q:], sequence_withtrainY[idxIn_Q]))
        tmpQ_X=fft(fftBufTx_Q_X)/np.sqrt(fftSizeTx_Q)
        tmpQ_Y = fft(fftBufTx_Q_Y) / np.sqrt(fftSizeTx_Q)

        tmpQ_X=fdus(tmpQ_X,1,sps0)*HsrrcTx_Q
        tmpQ_Y = fdus(tmpQ_Y, 1, sps0) * HsrrcTx_Q
        tmp_X=np.zeros(ifftSizeTx,dtype=complex)+1e-14
        tmp_X[muxPos_Q]=tmpQ_X[hsrrcPos_Q]*np.exp(1j*2*np.pi*lofo_phaseTx_Q)
        tmp_Y = np.zeros(ifftSizeTx, dtype=complex) + 1e-14
        tmp_Y[muxPos_Q] = tmpQ_Y[hsrrcPos_Q] * np.exp(1j * 2 * np.pi * lofo_phaseTx_Q)

        lofo_phaseTx_Q=lofo_phaseTx_Q+frqShiftTx_Q/ifftSizeTx*ipldTx

        tmp_X=ifft(tmp_X)*np.sqrt(ifftSizeTx)
        tmp_Y = ifft(tmp_Y) * np.sqrt(ifftSizeTx)
        txsigX[idxOut]=tmp_X[np.arange(ipldTx)+iolpTx//2]
        txsigY[idxOut] = tmp_Y[np.arange(ipldTx) + iolpTx // 2]
    txsigX,pilot_sequence_X = add_frequency_multiplexed_pilots(
        txsigX,
        pilots_frequencies,
        pilots_amplitudes,
        dac_rate,
    )
    txsigY,pilot_sequence_Y= add_frequency_multiplexed_pilots(
        txsigY,
        pilots_frequencies,
        pilots_amplitudes,
        dac_rate,
    )
    # Add Zadoff-Chu sequence
    zc_frequency=1.7e9
    if zc_rate == 0:
        repeat = 1
    else:
        repeat = int(dac_rate / zc_rate)
    # sequence_withzc = add_zc(
    #     txsigX,
    #     zc_root,
    #     zc_length,
    #     repeat=repeat,
    # )
    # zc_length=int(zc_length)
    # aa=train_sequence[:zc_length].shape[0]
    # sequence_withzc=np.concatenate((np.concatenate((8*pulsed_QPSK_sequence* np.exp(1j * 2 * np.pi * np.arange(pulsed_QPSK_sequence.shape[0]) * 1.7e9 / 5e9),np.zeros(400000))),txsig))
    # sequence_withzc=txsig
    # sequence_withzeros = add_zeros(sequence_withzc, num_zeros_start, num_zeros_end)
    sequence_withzerosX = add_zeros( add_zc(
        txsigX,
        zc_root,
        zc_length,zc_freq,dac_rate,
        repeat=repeat,
    ), num_zeros_start, num_zeros_end)
    sequence_withzerosY = add_zeros( add_zc(
        txsigY,
        zc_root,
        zc_length,zc_freq,dac_rate,
        repeat=repeat,
    ), num_zeros_start, num_zeros_end)
    sequence=np.vstack((sequence_withzerosX, sequence_withzerosY)).T
    # plt.plot(sequence_withzeros[0:int(10e5)])
    # plt.show()

    # begin_zc, end_zc = synchronisation_zc(
    #     sequence_withzeros[0:int(10e5)],
    #     zc_root,
    #     zc_length,
    #     resample=dac_rate / zc_rate,
    # )

    if save_quantum_sequence:
        logger.info(
            "Saving quantum sequence at %s",
            quantum_sequence_path,
        )
        np.save(quantum_sequence_path, sequence)
    # return sequence, np.vstack((train_sequence_X, train_sequence_Y)).T, np.vstack((data_sequenceX, data_sequenceY)).T,pilot_sequence_X,sequence_withtrainX
    return sequence, np.vstack((train_sequence_X, train_sequence_Y)).T, np.vstack((data_sequenceX, data_sequenceY)).T
def fdus(fdIn,fsInit,fsUp):
    upSps=fsUp/fsInit
    Nin=fdIn.shape[-1]
    Nout=int(np.round(Nin*upSps))
    if (Nin*upSps)%1!=0:
        raise ValueError("Error!")
    sps=int(np.ceil(upSps))
    fdData=np.tile(fdIn,sps)
    fdOut=np.zeros(Nout,dtype=complex)
    fdOut[:Nout//2]=fdData[:Nout//2]
    fdOut[-Nout//2:]=fdData[-Nout//2:]
    return fdOut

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
def analyze_sequence(sequence):
    """
    分析给定序列的最大值、最小值、唯一值个数，并绘制其概率分布。

    参数:
    sequence (array-like): 输入的序列，要求是一个一维数组或列表。

    返回:
    dict: 包含最大值、最小值、唯一值个数的字典。
    """
    # 1. 找到序列的最大值和最小值
    sequence_max = np.max(sequence)
    sequence_min = np.min(sequence)

    # 2. 绘制序列的概率分布（直方图）
    plt.figure(figsize=(10, 6))
    plt.hist(sequence, bins=500, color='b', alpha=0.7, density=True)
    plt.title("Probability Distribution of Sequence")
    plt.xlabel("Value")
    plt.ylabel("Density")
    plt.xlim(-3.5, 3.5)
    plt.show()

    # 3. 找到序列中不同幅值的个数（即唯一值的个数）
    unique_values = np.unique(sequence)
    num_unique_values = len(unique_values)
    return {
        "max_value": sequence_max,
        "min_value": sequence_min,
        "num_unique_values": num_unique_values
    }


def uniform_quantize_signal(signal, n_bits):
    """
    对连续信号进行均匀量化，量化区间的最大值为信号的最大值减去步长的一半。

    参数:
    signal (array-like): 输入的信号数组。
    n_bits (int): 量化位数，默认为4位。

    返回:
    quantized_signal (array-like): 量化后的信号。
    """
    # 1. 计算信号的最大值和最小值
    signal_min = np.min(signal)
    signal_max = np.max(signal)

    # 2. 计算量化级数
    n_levels = 2 ** n_bits  # 4位量化有16个级别

    # 3. 计算步长
    step_size = (signal_max - signal_min) / (n_levels)

    # 4. 确定量化区间的最大值为信号最大值减去步长的一半
    max_quantize_value = signal_max - step_size / 2
    min_quantize_value = signal_min+ step_size / 2

    # 5. 将信号归一化到量化区间 [0, 1]，而不是原始信号的区间
    normalized_signal = (signal - min_quantize_value) / (max_quantize_value - min_quantize_value)

    # 6. 将信号量化到指定级别
    quantized_signal = np.round(normalized_signal * (n_levels - 1)) / (n_levels - 1)

    # 7. 恢复量化后的信号到新的量化区间
    quantized_signal = quantized_signal * (max_quantize_value - min_quantize_value) + min_quantize_value

    return quantized_signal

def rectangular_bandpass_filter(sampling_rate, bandwidth=0.7e9, num_taps=101):
    """
    使用窗函数设计一个矩形带通滤波器（中心频率为 0）并展示其频率响应和时域响应。

    Parameters:
    - sampling_rate: 采样率 (Hz)
    - bandwidth: 带宽 (Hz)
    - num_taps: 滤波器的抽头数（滤波器长度）
    """
    nyquist_rate = sampling_rate / 2  # 奈奎斯特频率
    normalized_bandwidth = bandwidth / nyquist_rate  # 归一化带宽

    # 使用窗函数设计矩形带通滤波器（以 0 为中心）
    taps = signal.firwin(num_taps, [0, normalized_bandwidth], pass_zero=False, window='hamming')

    # 计算滤波器的频率响应
    w, h = signal.freqz(taps, worN=8000)
    frequencies = w * nyquist_rate / np.pi  # 转换为实际频率

    # 画出滤波器的频率响应
    plt.figure(figsize=(12, 8))

    plt.subplot(2, 1, 1)
    plt.plot(frequencies, 20 * np.log10(abs(h)), label='Rectangular Band-pass Filter (Center Frequency = 0)')
    plt.title('Rectangular Band-pass Filter Frequency Response')
    plt.xlabel('Frequency (Hz)')
    plt.ylabel('Magnitude (dB)')
    plt.grid()
    plt.legend()

    # 测试信号
    n_samples = 1024
    t = np.arange(n_samples) / sampling_rate  # 时间轴
    test_signal = np.sin(2 * np.pi * 0.1e9 * t) + np.sin(2 * np.pi * 0.8e9 * t)  # 包含多种频率

    # 通过带通滤波器
    filtered_signal = signal.lfilter(taps, 1.0, test_signal)

    # 画出时域响应
    plt.subplot(2, 1, 2)
    plt.plot(t[:200], test_signal[:200], label='Original Signal')
    plt.plot(t[:200], filtered_signal[:200], label='Filtered Signal')
    plt.title('Time-domain Signal Response')
    plt.xlabel('Time (s)')
    plt.ylabel('Amplitude')
    plt.legend()
    plt.grid()

    plt.tight_layout()
    plt.show()

    # 返回频率响应和时域信号
    return frequencies, h, t, test_signal, filtered_signal



# pylint: disable=too-many-arguments
def generate_baseband_sequence(
    modulation_cls: Type[Modulation],
    variance: float,
    modulation_size: int,
    num_symbols: int,
    load_symbols: bool = False,
    load_symbols_path: QOSSTPath = "",
    save_symbols: bool = False,
    save_symbols_path: QOSSTPath = "",
) -> np.ndarray:
    """
    Generate symbols for modulation, variance, modulation size and number of symbols.

    Args:
        modulation_cls (Type[Modulation]): modulation class.
        variance (float): variance.
        modulation_size (int): size of the modulation.
        num_symbols (int): number of symbols to generate.
        load_symbols (bool, optional): load the symbols instead of generating them if True. Defaults to False.
        load_symbols_path (QOSSTPath, optional): path to load the quantum symbols. Defaults to "".
        save_symbols (bool, optional): save the symbols if True. Defaults to False.
        save_symbols_path (QOSSTPath, optional): path to save the quantum symbols. Defaults to "".


    Returns:
        np.ndarray: array of the symbols.
    """
    if load_symbols:
        logger.info("Loading symbols from %s", load_symbols_path)
        return np.load(load_symbols_path)

    logger.info(
        "Generating symbol with modulation %s variance %f size %i",
        str(modulation_cls),
        variance,
        modulation_size,
    )
    symbols: np.ndarray = modulation_cls.modulate(size=num_symbols)

    if save_symbols:
        logger.info("Saving symbols to %s", save_symbols_path)
        np.save(save_symbols_path, symbols)
    return symbols


def upsample(sequence: np.ndarray, upsample_ratio: int) -> np.ndarray:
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
    upsampled_sequence[int(upsample_ratio / 2) :: upsample_ratio] = sequence
    return upsampled_sequence


def apply_rrc_filter(
    sequence: np.ndarray,
    length: int,
    roll_off: float,
    symbol_period: float,
    sampling_rate: float,
) -> np.ndarray:
    """
    Filter sequence with a Root Raised Cosine filter.

    Args:
        sequence (np.ndarray): sequence to be filter.
        length (int): length of the RRC filter.
        roll_off (float): roll off of the RRC filter.
        symbol_period (float): sampling period, in seconds.
        sampling_rate (float): sampling rate in Hz.

    Returns:
        np.ndarray: filtered sequence.
    """
    logger.info("Applying RRC filter with length %i and roll_off %f", length, roll_off)
    _, filtre = root_raised_cosine_filter(
        length, roll_off, symbol_period, sampling_rate
    )
    filtre = filtre[1:]
    norm = np.sqrt(symbol_period * sampling_rate)
    # plt.plot(filtre,marker='o')
    # plt.grid()
    # plt.xlabel("number")
    # plt.ylabel("Amplitude")
    # plt.title("a=0.3,sps=20")
    # plt.show()
    return 1 / norm * signal.fftconvolve(sequence, filtre, "same")


def apply_rectangular_filter(
    sequence: np.ndarray,
    length: int,
    cyclic_ratio: float,
    symbol_period: float,
    sampling_rate: float,
) -> np.ndarray:
    """
    Filter sequence with rectangular filter.

    Args:
        sequence (np.ndarray): sequence to be filter.
        length (int): length of the rectangular filter.
        cyclic_ratio (float): cyclic ratio of the rectangular filter.
        symbol_period (float): sampling period, in seconds.
        sampling_rate (float): sampling rate in Hz.

    Returns:
        np.ndarray: filtered sequence
    """
    logger.info(
        "Applying rectangular filter with length %i and cyclir ratio %f",
        length,
        cyclic_ratio,
    )
    _, filtre = rect_filter(
        length,
        cyclic_ratio * symbol_period,
        sampling_rate,
    )
    filtre = filtre[1:]
    return signal.fftconvolve(sequence, filtre, "same")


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


def add_frequency_multiplexed_pilots(
    sequence: np.ndarray,
    pilots_frequencies: np.ndarray,
    pilots_amplitudes: np.ndarray,
    sampling_rate: float,
) -> np.ndarray:
    """
    Add pilots to the sequence, multiplexed in frequency.

    Args:
        sequence (np.ndarray): sequence to which add the pilots to.
        pilots_frequencies (np.ndarray): list of pilots frequencies, in Hz.
        pilots_amplitudes (np.ndarray): list of pilots amplitudes.
        sampling_rate (float): sampling rate, in Hz.

    Returns:
        np.ndarray: sequence with pilots added.
    """
    pilot_sequence = np.zeros(sequence.shape[0], dtype=complex)
    for i, frequency in enumerate(pilots_frequencies):
        logger.info(
            "Adding pilot with amplitude %f and frequency %f",
            pilots_amplitudes[i],
            frequency * 1e-6,
        )
        pilot_sequence += pilots_amplitudes[i] * np.exp(
            1j * 2 * np.pi * np.arange(sequence.shape[0]) * frequency / sampling_rate
        )
    return sequence + pilot_sequence,pilot_sequence


def add_zc(sequence: np.ndarray, root: int, length: int, zc_freq:float,dac_rate:float,repeat: int = 1) -> np.ndarray:
    """
    Add Zadoff-Chu sequence at the beginning of the sequence.

    Args:
        sequence (np.ndarray): sequence to which add the Zadoff-Chu sequence to.
        root (int): root of the Zadoff-Chu sequence.
        length (int): length of the Zadoff-Chu sequence.
        repeat (int, optional): repeat each element by this amount, useful to change the rate. Default to 1.

    Returns:
        np.ndarray: sequence with the Zadoff-Chu sequence added.
    """
    logger.info("Adding Zadoff-Chu with length %i and root %i", length, root)
    zadoff_chu = (zcsequence(root, length))


    if repeat > 1:
        logger.info("Repeating Zadoff-Chu with repeat=%i", repeat)
        zadoff_chu0 = np.repeat(zadoff_chu, repeat)
        zadoff_chu = zadoff_chu0 * np.exp(1j * 2 * np.pi * np.arange(zadoff_chu0.shape[0]) * zc_freq / (dac_rate))
    return np.concatenate((add_zeros(zadoff_chu,0,200000), sequence))


def add_zeros(
    sequence: np.ndarray, num_zeros_start: int, num_zeros_end: int
) -> np.ndarray:
    """
    Add zeros at the beginning and end of the sequence.

    It adds num_zeros_start ad the beginning
    and num_zeros_end at then end.

    Args:
        sequence (np.ndarray): sequence to which add the zeros to.
        num_zeros_start (int): number of zeros in the beginning.
        num_zeros_end (int): number of zeros at the end.

    Returns:
        np.ndarray: sequence with padded zeros.
    """
    logger.info(
        "Adding %i zeros at the start and %i zeros at the end",
        num_zeros_start,
        num_zeros_end,
    )
    zeros_begin = np.zeros(num_zeros_start)
    zeros_end = np.zeros(num_zeros_end)
    return np.concatenate((zeros_begin, sequence, zeros_end))

def add_QPSKs(
    sequence: np.ndarray, QPSK_sequence: np.ndarray, interval: int
) -> np.ndarray:
    logger.info(
        "The QPSK is inserted at every %i intervals",
        interval,
    )
    a=0
    sequence_withQPSK=[]
    for i in np.arange(0, len(sequence)/interval+1):
        if i != len(sequence) / interval:
            sequence_withQPSK=np.concatenate((sequence_withQPSK,QPSK_sequence[int(i):int(i+1)], sequence[int(i*interval):int((i+1)*interval)]))
        if i==len(sequence)/interval:
            aa=np.arange(0, 1)
            aa[0]=QPSK_sequence[int(i)]
            sequence_withQPSK = np.concatenate((sequence_withQPSK, aa))
            a=a+1
        i=i+1
    return sequence_withQPSK


def add_train(
    sequence: np.ndarray, train_sequence: np.ndarray,data_num_symbols:int, train_num_symbols:int,iter: int
) -> np.ndarray:
    """
        Insert train sequence in the quantum sequence at every %i intervals.

        Args:
            sequence (np.ndarray): sequence to which insert the train sequence to.
            ntrain_sequence (np.ndarray): The train sequence to insert.
            data_num_symbols (int): number of quantum symbol per group.
            iter (int): The number of groups.
        Returns:
            np.ndarray: sequence with train sequence.
        """

    logger.info(
        "The train sequence is inserted at every %i intervals",
        data_num_symbols,
    )
    a=0
    sequence_withtrain=[]
    for i in np.arange(0, iter+1):
        # if i != iter:
        #     sequence_withtrain=np.concatenate((sequence_withtrain,train_sequence[int(i*train_num_symbols):int((i+1)*train_num_symbols)], [0],sequence[int(i*data_num_symbols):int((i+1)*data_num_symbols)],[0]))
        if i != iter:
            sequence_withtrain = np.concatenate((sequence_withtrain, train_sequence[int(i * train_num_symbols):int(
                (i + 1) * train_num_symbols)], [], sequence[int(i * data_num_symbols):int((i + 1) * data_num_symbols)],
                                                 []))
        if i==iter:
            sequence_withtrain = np.concatenate((sequence_withtrain, train_sequence[int(i*train_num_symbols):int((i+1)*train_num_symbols)]))
        i=i+1
    return sequence_withtrain



def QPSK_RRC(
    dac_rate:float, symbol_rate:float,roll_off:float, QPSK_sequence: np.ndarray
) -> np.ndarray:

        # Upsample sequence
    sps = int(dac_rate / symbol_rate)
    logger.info("Upsampling with factor %i.", sps)
    QPSK_sequence = upsample(QPSK_sequence, sps)

        # Apply filter
    sequence = apply_rrc_filter(
                QPSK_sequence,
                10 * sps + 2,
                roll_off,
                1 / symbol_rate,
                dac_rate,)
    return sequence