# qosst-bob - Bob module of the Quantum Open Software for Secure Transmissions.
# Copyright (C) 2021-2024 Yoann Piétri

# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.

# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.

# You should have received a copy of the GNU General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.

"""
Pilots processing and related functions.
"""
import logging
from typing import Tuple, List, Optional

import numpy
import numpy as np
from scipy import signal
from scipy.fft import fft, fftfreq
from scipy.ndimage import uniform_filter1d

from .resample import downsample
import matplotlib.pyplot as plt
logger = logging.getLogger(__name__)


def recover_tones(
    data: np.ndarray,
    frequencies: List[float],
    rate: float,
    fir_size: int,
    cutoff: float = 10e6,
) -> List[np.ndarray]:
    """
    Recover all the tones within data given the list of frequencies of the tones.

    This will get the tones by applying a FIR of size fir_size and cut-off cutoff on the data.

    Args:
        data (np.ndarray): data on which the tones should be recovered.
        frequencies (List[float]): list of the frequencies of the tones.
        rate (float): rate of the data, in Samples per second.
        fir_size (int): the size of the FIR.
        cutoff (float, optional): the cut-off frequency of the filter, in Hz. Defaults to 10e6.

    Returns:
        List[np.ndarray]: the list of received tones.
    """
    logger.debug(
        "Recovering the tones with frequencies %s MHz (frequency width : %f MHz)",
        str([freq * 1e-6 for freq in frequencies]),
        cutoff * 1e-6,
    )
    return [
        recover_tone(data, frequency, rate, fir_size, cutoff)
        for frequency in frequencies
    ]


def recover_tone(
    data: np.ndarray,
    frequency: float,
    rate: float,
    fir_size: int,
    cutoff: float,
) -> np.ndarray:
    """
    Recover the tone within data given the frequency of the tone.

    This will get the tones by applying a FIR of size fir_size and cut-off cutoff on the data.

    Args:
        data (np.ndarray): the data on which the tones should be recovered.
        frequencies (float): the frequency of the tone.
        rate (float): the rate of the data.
        fir_size (int): the size of the FIR.
        cutoff (float, optional): the cut-off frequency of the filter. Defaults to 10e6.

    Returns:
        np.ndarray: the received tone.
    """
    logger.debug(
        "Recovering tone with frequency %f MHz (frequency width : %f MHz)",
        frequency * 1e-6,
        cutoff * 1e-6,
    )
    fir = signal.firwin(fir_size, cutoff / rate) * np.exp(
        1j * 2 * np.pi * (np.arange(fir_size)+1) * frequency / rate
    )
    return signal.fftconvolve(data, fir, mode="same")


def find_one_pilot(
    data: np.ndarray, rate: float, excl: Optional[List[Tuple[float, float]]] = None
) -> float:
    """
    Find the frequency of one pilot by looking at maximums in the FFT.

    Args:
        data (np.ndarray): the data to analyze.
        rate (float): the sampling rate, in Samples per second.
        excl (Optional[List[Tuple[float, float]]], optional): List of exclusion zones. Each tuple will be considered as (beginning of exclusion zone in Hz, end of exclusion zone in Hz). Defaults to None.

    Returns:
        float: frequency of the pilot, in Hz.
    """
    logger.debug("Finding one tone by maximal peak in fft")

    if excl is None:
        excl = []

    data_fft = fft(data)
    data_fftfreq = fftfreq(len(data), 1 / rate)

    mask_exclusion_zone = data_fftfreq > 0

    for excl_zone in excl:
        mask_exclusion_zone = mask_exclusion_zone & (
            (data_fftfreq < excl_zone[0]) | (data_fftfreq > excl_zone[1])
        )

    mask_exclusion_zone = np.where(mask_exclusion_zone)[0]

    # Find maximum in the remaining data
    freq = data_fftfreq[mask_exclusion_zone][
        np.argmax(np.abs(data_fft[mask_exclusion_zone]))
    ]
    logger.debug("Tone found at %.6f MHz", freq * 1e-6)
    return freq


def find_two_pilots(
    data: np.ndarray,
    rate: float,
    tone_excl: float = 5e6,
    excl: Optional[List[Tuple[float, float]]] = None,
) -> Tuple[float, float]:
    """
    Find the frequency of two pilots by looking at maximums in the FFT.

    Args:
        data (np.ndarray): the data to analyze.
        rate (float): the sampling rate, in Samples per second.
        tone_excl (float, optional): exclusion zone after first pilot is found (f_pilot1 - tone_excl, f_pilot1 + tone_excl). Defaults to 5e6.
        excl (List[Tuple[float, float]], optional): List of exclusion zones. Each tuple will be considered as (beginning of exclusion zone in Hz, end of exclusion zone in Hz). Defaults to None.

    Returns:
        Tuple[float, float]: frequency of the first pilot and frequency of the second pilot, in Hz. freq1 < freq2.
    """
    logger.debug("Finding two tones by maximal peak in fft")
    logger.debug("Finding first tone by maximal peak in fft")

    if excl is None:
        excl = []
    data_fft = fft(data)
    data_fftfreq = fftfreq(len(data), 1 / rate)

    mask_exclusion_zone = data_fftfreq > 0

    for excl_zone in excl:
        mask_exclusion_zone = mask_exclusion_zone & (
            (data_fftfreq < excl_zone[0]) | (data_fftfreq > excl_zone[1])
        )

    mask_exclusion_zone = np.where(mask_exclusion_zone)[0]

    # Find maximum in the remaining data
    freq_1 = data_fftfreq[mask_exclusion_zone][
        np.argmax(np.abs(data_fft[mask_exclusion_zone]))
    ]
    logger.debug("Tone found at %.6f MHz", freq_1 * 1e-6)

    # Exclud area around first tone
    logger.debug("Finding second tone by maximal peak in fft")
    logger.debug(
        "Area at +/- %.2f MHz of first tone at %.2f MHz is excluded",
        tone_excl * 1e-6,
        freq_1 * 1e-6,
    )

    mask_exclusion_zone = (data_fftfreq > 0) & (
        (data_fftfreq < (freq_1 - tone_excl)) | (data_fftfreq > (freq_1 + tone_excl))
    )

    for excl_zone in excl:
        mask_exclusion_zone = mask_exclusion_zone & (
            (data_fftfreq < excl_zone[0]) | (data_fftfreq > excl_zone[1])
        )

    mask_exclusion_zone = np.where(mask_exclusion_zone)[0]

    # Find maximum in the remaining data
    freq_2 = data_fftfreq[mask_exclusion_zone][
        np.argmax(np.abs(data_fft[mask_exclusion_zone]))
    ]
    logger.debug("Tone found at %.6f MHz", freq_2 * 1e-6)

    if freq_1 > freq_2:
        freq_1, freq_2 = freq_2, freq_1
    return (freq_1, freq_2)

def find_center_freq(
    data: np.ndarray, rate: float, fre_min:float,fre_max:float,excl: Optional[List[Tuple[float, float]]] = None,PQ:bool=False,
) -> float:
    """
    Find the frequency of one pilot by looking at center freq in the FFT.

    Args:
        data (np.ndarray): the data to analyze.
        rate (float): the sampling rate, in Samples per second.
        fre_min(float): The minimum possible value of the center frequency.
        fre_max(float): The max possible value of the center frequency.
        excl (Optional[List[Tuple[float, float]]], optional): List of exclusion zones. Each tuple will be considered as (beginning of exclusion zone in Hz, end of exclusion zone in Hz). Defaults to None.
        PQ(Optional[bool] ): whether the signal is quantum or pilot.
    Returns:
        float: frequency of the pilot, in Hz.
    """
    logger.debug("Finding one tone by maximal peak in fft")

    if excl is None:
        excl = []
    # data=data[0:10000]
    # fig, (ax1) = plt.subplots(1, 1, layout='constrained')
    # ax1.psd(data, 512, 5e9, color='red')
    # ax1.set_ylabel("pilot")
    # ax1.set_xlim(0, 5e9)
    # plt.show()
    data_fft = fft(data)
    data_fftfreq = fftfreq(len(data), 1 / (rate))
    # plt.plot(data_fftfreq,np.abs(data_fft))
    # plt.show()
    zone_min=int(fre_min*len(data)/rate)
    zone_max = int(fre_max*len(data)/rate)
    mean=np.mean(np.abs(data_fft[zone_min:zone_max]))
    if PQ==True:
        mean=100*mean
    zone_min_0=np.where(np.abs(data_fft[zone_min:zone_max])>=mean)[0][0]
    zone_max_0=np.where(np.abs(data_fft[zone_min:zone_max])>=mean)[0][-1]
    aa=sum(np.abs(data_fft[zone_min:zone_max][zone_min_0:zone_max_0]))
    freq = sum(np.abs(data_fft[zone_min:zone_max][zone_min_0:zone_max_0]) * data_fftfreq[zone_min:zone_max][zone_min_0:zone_max_0]) / sum(np.abs(data_fft[zone_min:zone_max][zone_min_0:zone_max_0]))
    logger.debug("Tone found at %.6f MHz", freq * 1e-6)
    return freq




def equivalent_adc_rate_one_pilot(
    data: np.ndarray,
    frequency: float,
    rate: float,
    fir_size: int,
    cutoff: float = 10e6,
) -> float:
    """
    Find the equivalent ADC rate with a linear fit on the angle difference
    of the received tone.

    Args:
        data (np.ndarray): the received data.
        frequencies (float): the frequency of the pilot tone.
        rate (float): the rate of the ADC in Hz.
        fir_size (int): the fir size of the filters for the tone recovery.
        cutoff (float, optional): the cut-off frequency of the filter. Defaults to 10e6.

    Returns:
        float: the equivalent ADC rate in Hz.
    """
    tones = recover_tone(data, frequency, rate, fir_size, cutoff)

    # For now we only take the first tone

    expected_tone = np.exp(1j * 2 * np.pi * np.arange(tones[0].size) * frequency / rate)

    angle_diff = np.angle(tones[0]) - np.angle(expected_tone)

    linear_fit, _ = np.polyfit(
        np.arange(angle_diff.size) / rate,
        np.unwrap((angle_diff + np.pi) % (2 * np.pi) - np.pi),
        1,
    )

    delta_f = linear_fit / (2 * np.pi)
    conversion_factor = (frequency + delta_f) / frequency

    return 1 / conversion_factor * rate


def phase_noise_correction(
    received_tone: np.ndarray, frequency: float, rate: float
) -> np.ndarray:
    """Return the phase difference to apply to correct the relative phase noise.

    The phase noise is computed as the difference between the received tone and the expected tone.

    Args:
        received_tone (np.ndarray): the received tone.
        frequency (float): the frequency of the received tone, in Hz.
        rate (float): the rate of the data, in Samples per second.

    Returns:
        np.ndarray: the array of phase difference.
    """
    expected_tone = np.exp(
        1j * 2 * np.pi * np.arange(received_tone.size) * frequency / rate
    )
    return np.angle(received_tone) - np.angle(expected_tone)


# pylint: disable=too-many-arguments
def correct_noise(
    data: np.ndarray,
    sampling_point: int,
    sps: float,
    received_tone: np.ndarray,
    frequency: float,
    rate: float,
    filter_size: int = 0,
) -> np.ndarray:
    """
    Correct phase noise using phase reference.

    Args:
        data (np.ndarray): data to correct.
        sampling_point (int): the best sampling point found.
        sps (float): the value of samples per symbol.
        received_tone (np.ndarray): the data for the received tone.
        frequency (float): the frequency of this received tone, in Hz.
        rate (float): the sampling rate, in Samples per second.
        filter_size (int, optional): size of the uniform1d filter to apply to the phase. Defaults to 0.

    Returns:
        np.ndarray: the corrected data.
    """
    angle_diff = np.unwrap(phase_noise_correction(received_tone, frequency, rate))
    if filter_size:
        # Filter the angle diff
        logger.debug(
            "Filtering angle diff with uniform filter 1D of size %i", filter_size
        )
        angle_diff = uniform_filter1d(np.unwrap(angle_diff), filter_size)
    return data * np.exp(-1j * downsample(angle_diff, sampling_point, sps)[: len(data)])


def correct_noise_data(
    data: np.ndarray,
    original_tone: np.ndarray,
    received_tone: np.ndarray,
    frequency: float,
    rate: float,
    filter_size: int = 0,
    interval:int=500,
    DSP_data:np.ndarray=[0],
) -> np.ndarray:
    """
    Correct phase noise using phase reference.

    Args:
        data (np.ndarray): data to correct.
        sampling_point (int): the best sampling point found.
        sps (float): the value of samples per symbol.
        received_tone (np.ndarray): the data for the received tone.
        frequency (float): the frequency of this received tone, in Hz.
        rate (float): the sampling rate, in Samples per second.
        filter_size (int, optional): size of the uniform1d filter to apply to the phase. Defaults to 0.

    Returns:
        np.ndarray: the corrected data.
    """
    # original_tone0=original_tone
    # original_tone = np.tile(original_tone0,  int(interval+1))
    expected_tone = original_tone * np.exp(
        -1j * 2 * np.pi * np.arange(received_tone.size) * frequency / rate)
    angle_diff = np.unwrap(np.angle(received_tone) - np.angle(expected_tone))
    # angle_diff2 = np.unwrap(np.angle(data) - np.angle(DSP_data))
    # cc=np.mean(angle_diff[-128:])
    # dd=np.mean(angle_diff2[-128:])
    # aa=np.exp(1j*angle_diff)
    # bb = np.exp(1j * angle_diff2)
    # plt.figure()
    #
    # plt.scatter(np.real(bb[0:128]), np.imag(bb[0:128]))
    # plt.scatter(np.real(aa[0:128]), np.imag(aa[0:128]))
    # plt.ylabel('p')
    # plt.xlabel('x')
    # # plt.ylim(-2, 2)
    # # plt.xlim(-2, 2)
    # plt.title('Constellation of Recovered Symbols')
    # plt.show()
    cc2 = np.exp(-1j * angle_diff)

    recoverd_data = []
    for i in np.arange(0, interval):
        i=int(i)
        avg=[np.mean(np.real(cc2[int(i*(len(original_tone)/(interval+1))):int((i+2)*(len(original_tone)/(interval+1)))]))+1j*np.mean(np.imag(cc2[int(i*(len(original_tone)/(interval+1))):int((i+2)*(len(original_tone)/(interval+1)))]))]
        avg=avg/np.abs(avg)

        recoverd_data=np.concatenate((recoverd_data,data[int(i*(len(data)/interval)):int((i+1)*(len(data)/interval))]* avg))
    return recoverd_data




def correct_noise_train(
    data: np.ndarray,
    original_tone: np.ndarray,
    received_tone: np.ndarray,
    frequency: float,
    rate: float,
    filter_size: int = 0,
    interval:int=500,
) -> np.ndarray:
    """
    Correct phase noise using phase reference.

    Args:
        data (np.ndarray): data to correct.
        sampling_point (int): the best sampling point found.
        sps (float): the value of samples per symbol.
        received_tone (np.ndarray): the data for the received tone.
        frequency (float): the frequency of this received tone, in Hz.
        rate (float): the sampling rate, in Samples per second.
        filter_size (int, optional): size of the uniform1d filter to apply to the phase. Defaults to 0.

    Returns:
        np.ndarray: the corrected data.
    """
    original_toneQ=[]
    original_toneI=[]
    received_toneQ=[]
    received_toneI=[]
    original_tone0=original_tone
    original_tone = np.tile(original_tone0,  int(interval))
    # for i in np.arange(0, len(original_tone)):
    #     if np.abs(np.imag(original_tone[i]))>=np.abs(np.real(original_tone[i])):
    #         original_tone1=[original_tone[i]]
    #         received_tone1 = [received_tone[i]]
    #         original_toneQ=numpy.concatenate((original_toneQ,original_tone1))
    #         received_toneQ = numpy.concatenate((received_toneQ, received_tone1))
    #     elif np.abs(np.real(original_tone[i]))>=np.abs(np.imag(original_tone[i])):
    #         original_tone2 = [original_tone[i]]
    #         received_tone2 = [received_tone[i]]
    #         original_toneI = numpy.concatenate((original_toneI, original_tone2))
    #         received_toneI = numpy.concatenate((received_toneI, received_tone2))
    #     i=i+1
    # expected_toneQ =original_toneQ*np.exp(
    #     -1j * 2 * np.pi * np.arange(received_toneQ.size) * frequency / rate)
    # expected_toneI = original_toneI * np.exp(
    #     -1j * 2 * np.pi * np.arange(received_toneI.size) * frequency / rate)

    expected_tone = original_tone * np.exp(
        -1j * 2 * np.pi * np.arange(received_tone.size) * frequency / rate)
    angle_diff = np.unwrap(np.angle(received_tone) - np.angle(expected_tone))
    aa = np.unwrap(np.angle(received_tone,deg=True)-np.angle(expected_tone,deg=True))
    bb=np.angle(expected_tone,deg=True)
    # angle_diff1=angle_diff
    cc2 = np.exp(-1j * angle_diff)

    mm=np.angle(original_tone) / np.pi * 180
    ccc1 = (np.angle(received_tone) + np.angle(original_tone)) / np.pi * 180

    recoverd_data = []
    AVG=[]
    # avgQ=[]
    for i in np.arange(0, (interval)):
        i=int(i)

        avg=[np.mean(cc2[i*len(original_tone0):(i+1)*len(original_tone0)])]
        # avg = cc2[(i) * len(original_tone0)]
        # AVG=np.concatenate((AVG,avg))
        aa=np.abs(avg)
        recoverd_data=np.concatenate((recoverd_data,data[int(i*(len(data)/(interval))):int((i+1)*(len(data)/(interval)))]* avg))
        # recoverd_data=np.concatenate((recoverd_data,aa))
        i=i+1

    return recoverd_data


def correct_noise_train0(
    data: np.ndarray,
    original_tone: np.ndarray,
    received_tone: np.ndarray,
    frequency: float,
    rate: float,
    filter_size: int = 0,
    interval:int=500,
) -> np.ndarray:
    """
    Correct phase noise using phase reference.

    Args:
        data (np.ndarray): data to correct.
        sampling_point (int): the best sampling point found.
        sps (float): the value of samples per symbol.
        received_tone (np.ndarray): the data for the received tone.
        frequency (float): the frequency of this received tone, in Hz.
        rate (float): the sampling rate, in Samples per second.
        filter_size (int, optional): size of the uniform1d filter to apply to the phase. Defaults to 0.

    Returns:
        np.ndarray: the corrected data.
    """
    original_toneQ=[]
    original_toneI=[]
    received_toneQ=[]
    received_toneI=[]
    original_tone0=original_tone
    original_tone = np.tile(original_tone0,  int(interval+1))
    # for i in np.arange(0, len(original_tone)):
    #     if np.abs(np.imag(original_tone[i]))>=np.abs(np.real(original_tone[i])):
    #         original_tone1=[original_tone[i]]
    #         received_tone1 = [received_tone[i]]
    #         original_toneQ=numpy.concatenate((original_toneQ,original_tone1))
    #         received_toneQ = numpy.concatenate((received_toneQ, received_tone1))
    #     elif np.abs(np.real(original_tone[i]))>=np.abs(np.imag(original_tone[i])):
    #         original_tone2 = [original_tone[i]]
    #         received_tone2 = [received_tone[i]]
    #         original_toneI = numpy.concatenate((original_toneI, original_tone2))
    #         received_toneI = numpy.concatenate((received_toneI, received_tone2))
    #     i=i+1
    # expected_toneQ =original_toneQ*np.exp(
    #     -1j * 2 * np.pi * np.arange(received_toneQ.size) * frequency / rate)
    # expected_toneI = original_toneI * np.exp(
    #     -1j * 2 * np.pi * np.arange(received_toneI.size) * frequency / rate)

    expected_tone = original_tone * np.exp(
        -1j * 2 * np.pi * np.arange(received_tone.size) * frequency / rate)
    angle_diff = np.unwrap(np.angle(received_tone) - np.angle(expected_tone))
    aa = np.unwrap(np.angle(received_tone,deg=True)-np.angle(expected_tone,deg=True))
    bb=np.angle(expected_tone,deg=True)
    # angle_diff1=angle_diff
    cc2 = np.exp(-1j * angle_diff)

    mm=np.angle(original_tone) / np.pi * 180
    ccc1 = (np.angle(received_tone) + np.angle(original_tone)) / np.pi * 180

    recoverd_data = []
    AVG=[]
    # avgQ=[]
    for i in np.arange(0, (interval+1)):
        i=int(i)

        avg=[np.mean(cc2[i*len(original_tone0):(i+1)*len(original_tone0)])]
        # avg = cc2[(i) * len(original_tone0)]
        # AVG=np.concatenate((AVG,avg))
        aa=np.abs(avg)
        recoverd_data=np.concatenate((recoverd_data,data[int(i*(len(data)/(interval+1))):int((i+1)*(len(data)/(interval+1)))]* avg))
        # recoverd_data=np.concatenate((recoverd_data,aa))
        i=i+1

    return recoverd_data


def correct_noise_QPSK_IQconstant(
    data: np.ndarray,
    original_tone: np.ndarray,
    received_tone: np.ndarray,
    frequency: float,
    rate: float,
    filter_size: int = 0,
    interval:int=500,
) -> np.ndarray:
    """
    Correct phase noise using phase reference.

    Args:
        data (np.ndarray): data to correct.
        sampling_point (int): the best sampling point found.
        sps (float): the value of samples per symbol.
        received_tone (np.ndarray): the data for the received tone.
        frequency (float): the frequency of this received tone, in Hz.
        rate (float): the sampling rate, in Samples per second.
        filter_size (int, optional): size of the uniform1d filter to apply to the phase. Defaults to 0.

    Returns:
        np.ndarray: the corrected data.
    """
    original_tone = np.tile(original_tone, int(len(received_tone) / interval))
    expected_tone =original_tone*np.exp(
        -1j * 2 * np.pi * np.arange(received_tone.size) * frequency / rate)
    # expected_toneI = original_tone * np.exp(
    #     -1j * 2 * np.pi * np.arange(received_tone.size) * frequency / rate)
    # angle_diff = np.unwrap(np.angle(received_tone) - np.angle(expected_tone))

    # angle_diffI = np.unwrap(np.angle(received_tone) - np.angle(expected_toneI))
    # angle_diffQ = np.unwrap(np.angle(received_tone*np.exp(-1j*np.pi))) - np.angle(expected_tone*np.exp(-1j*np.pi))
    angle_diff = np.unwrap(np.angle(received_tone) - np.angle(expected_tone))
    # aaa = np.exp(-1j * angle_diffI)
    # bbb = np.exp(-1j * angle_diffQ)
    # ccc = np.mean(np.sin(angle_diffI))*np.mean(np.cos(angle_diffQ))-np.mean(np.sin(angle_diffQ))*np.mean(np.cos(angle_diffI))
    # plt.figure()
    # plt.scatter(np.real(bbb), np.imag(bbb))
    # plt.scatter(np.real(aaa), np.imag(aaa))
    # plt.ylabel('p')
    # plt.xlabel('x')
    # # plt.ylim(-2, 2)
    # # plt.xlim(-2, 2)
    # plt.title('Constellation of Recovered Symbols')
    # plt.show()

    # recover_dataI=np.exp(-1j * angle_diffI_avg)*dataI
    # recover_dataQ = np.exp(-1j * angle_diffQ_avg) * dataQ
    # recoverd_data=recover_dataI+1j*recover_dataQ
    for i in np.arange(0, len(data) / interval):
        i=int(i)
        # aa=np.mean(angle_diff[int(i*200):int((i+2)*200)])
        # angle_diff_es[int(i)]=np.mean(angle_diff[int(i*200):int((i+2)*200)])
        aa=data[int(i*interval):int((i+1)*interval)]* np.exp(-1j*angle_diff[i+1])
        recoverd_data=np.concatenate((recoverd_data,aa))
        # recoverd_data=np.concatenate((recoverd_data,aa))
        i=i+1
    return recoverd_data


def correct_noise_QPSKsequence(
    data: np.ndarray,
    original_tone: np.ndarray,
    received_tone: np.ndarray,
    frequency: float,
    rate: float,
    filter_size: int = 0,
    interval:int=2000,
) -> np.ndarray:
    """
    Correct phase noise using phase reference.

    Args:
        data (np.ndarray): data to correct.
        sampling_point (int): the best sampling point found.
        sps (float): the value of samples per symbol.
        received_tone (np.ndarray): the data for the received tone.
        frequency (float): the frequency of this received tone, in Hz.
        rate (float): the sampling rate, in Samples per second.
        filter_size (int, optional): size of the uniform1d filter to apply to the phase. Defaults to 0.

    Returns:
        np.ndarray: the corrected data.
    """
    original_tone = np.tile(original_tone, int(len(received_tone) / interval ))
    expected_tone =original_tone*np.exp(
        -1j * 2 * np.pi * np.arange(received_tone.size) * frequency / rate)
    angle_diff = np.unwrap(np.angle(received_tone) - np.angle(expected_tone))
    aa=np.exp(-1j*angle_diff)
    # plt.plot(aa[0:100])
    # plt.show()
    # plt.figure()
    # plt.scatter(np.real(aa[0:512]), np.imag(aa[0:512]))
    # plt.ylabel('p')
    # plt.xlabel('x')
    # # plt.ylim(-2, 2)
    # # plt.xlim(-2, 2)
    # plt.title('Constellation of Recovered Symbols')
    # plt.show()
    # angle_diff = np.angle(received_tone) - np.angle(expected_tone)
    if filter_size:
        # Filter the angle diff
        logger.debug(
            "Filtering angle diff with uniform filter 1D of size %i", filter_size
        )
        angle_diff = uniform_filter1d(np.unwrap(angle_diff), filter_size)
    recoverd_data=np.arange(0, len(data) / 1)
    recoverd_data=recoverd_data+1j*recoverd_data
    aa=len(data) / interval
    # angle_diff = np.mean(np.exp(-1j * angle_diff))
    # recoverd_data = data *
    for i in np.arange(0, len(data) / 1):
        # a=data[0]*np.exp(-1j*angle_diff[0])
        recoverd_data[int(i)]=data[int(i)]*np.exp(-1j*angle_diff[int(i)])
        i=i+1
    # recoverd_data=data*np.exp(-1j*angle_diff)
    return recoverd_data



def correct_noise_QAMsequence(
    data: np.ndarray,
    original_tone: np.ndarray,
    received_tone: np.ndarray,
    frequency: float,
    rate: float,
    filter_size: int = 0,
    interval:int=2000,
) -> np.ndarray:
    """
    Correct phase noise using phase reference.

    Args:
        data (np.ndarray): data to correct.
        sampling_point (int): the best sampling point found.
        sps (float): the value of samples per symbol.
        received_tone (np.ndarray): the data for the received tone.
        frequency (float): the frequency of this received tone, in Hz.
        rate (float): the sampling rate, in Samples per second.
        filter_size (int, optional): size of the uniform1d filter to apply to the phase. Defaults to 0.

    Returns:
        np.ndarray: the corrected data.
    """
    # original_tone = np.tile(original_tone, int(len(received_tone) / interval ))
    expected_tone =original_tone*np.exp(
        -1j * 2 * np.pi * np.arange(received_tone.size) * frequency / rate)
    # aa0=np.unwrap(np.angle(received_tone))/np.pi*180
    # aa1=np.unwrap(np.angle(expected_tone))/np.pi*180
    # aa0 = np.abs(received_tone)
    # aa1 = np.abs(expected_tone)
    angle_diff = np.unwrap(np.angle(received_tone) - np.angle(expected_tone))
    aa=np.exp(-1j*angle_diff)
    # aa3 = np.exp(-1j * (aa0-aa1))
    # plt.figure()
    # plt.scatter(np.real(aa[0:1024]), np.imag(aa[0:1024]))
    # plt.ylabel('p')
    # plt.xlabel('x')
    # # plt.ylim(-2, 2)
    # # plt.xlim(-2, 2)
    # plt.title('Constellation of Recovered Symbols')
    # plt.show()
    # angle_diff = np.angle(received_tone) - np.angle(expected_tone)
    if filter_size:
        # Filter the angle diff
        logger.debug(
            "Filtering angle diff with uniform filter 1D of size %i", filter_size
        )
        angle_diff = uniform_filter1d(np.unwrap(angle_diff), filter_size)
    recoverd_data=np.arange(0, len(data) / 1)
    recoverd_data=recoverd_data+1j*recoverd_data
    aa=len(data) / interval
    # angle_diff = np.mean(np.exp(-1j * angle_diff))
    # recoverd_data = data *
    for i in np.arange(0, len(data) / 1):
        # a=data[0]*np.exp(-1j*angle_diff[0])
        recoverd_data[int(i)]=data[int(i)]*np.exp(-1j*angle_diff[int(i)])
        i=i+1
    # recoverd_data=data*np.exp(-1j*angle_diff)
    return recoverd_data