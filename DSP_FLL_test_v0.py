import time
from typing import List
import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import interp1d

import qosst_alice.dsp_overlapFFT_XY as Txdsp
import qosst_bob.dsp.rxdsp_overlapFFT as Rxdsp
from qosst_core.modulation.modulation import Modulation
from qosst_core.modulation.gaussian import GaussianModulation
from qosst_core.modulation.qam import QAMModulation
from qosst_core.modulation.pcsqam import PCSQAMModulation
from qosst_core.modulation.psk import PSKModulation
from qosst_core.schema.detection import (
    DetectionSchema,
    SINGLE_POLARISATION_RF_HETERODYNE,
)
from qosst_alice.tools.Alice_normalized import Equivalence
from qosst_bob.parameters_estimation.base import DefaultEstimator
from qosst_skr.gaussian_trusted_heterodyne_asymptotic import GaussianTrustedHeterodyneAsymptotic
from scipy.io import savemat
import scipy.io as scio
import numpy.fft as fft
from matplotlib.pyplot import MultipleLocator
from matplotlib import rcParams
from scipy.io import loadmat
import os
from datetime import datetime
from qosst_core.data_analysis.save_load import FileHandler
import os
import pandas as pd
from scipy.io import loadmat
from openpyxl import Workbook
from scipy.linalg import expm
import h5py












# # The energy of a single photon
# hv=1.2821e-19
# # Variance of TxDSP data
# DSP_data_variance = int(4)
# # Order of TxDSP data
# data_modulation_size = int(16)
# # pcs parameter
# # nu=1/(2*11)
# # nu = 0.129
# # Modulation format of TxDSP data
# data_modulation_cls = GaussianModulation(DSP_data_variance)
# type="Gaussian"
# # data_modulation_cls = PCSQAMModulation(DSP_data_variance,data_modulation_size,nu)
# # data_modulation_cls = QAMModulation(DSP_data_variance,data_modulation_size)
# # The number of quantum data per group
# data_num_symbols = int(3072/2/4)
# # The number of groups
# iter = 512*2
# # Variance of train data *8
# train_variance = int(8)
# # Order of train data
# train_modulation_size = 4
# # Modulation format of train data
# train_modulation_cls = QAMModulation(train_variance, train_modulation_size)
# # The number of train data per group
# train_num_symbols = int(data_num_symbols/3)
# C_variance = 0*(DSP_data_variance)
#         # (DSP_data_variance)
# C_modulation_size=train_modulation_size
# C_frequencies=-0.7e9
# # C_frequencies=0.9e9
# C_modulation_cls = QAMModulation(C_variance, C_modulation_size)
# C_symbol_rate=1e9
# C_roll_off=0.2
# # pilots_frequencies=[0.7e9]
# pilots_frequencies=[0.5e9]
# pilots_amplitudes=[0]
# # Repetition rate
# symbol_rate = 0.1e9
# # Roll-off factor of RRC filter
# roll_off = 0.2
# # Signal mid-frequency frequency
# # frequency_shift =2.3e9
# frequency_shift =1e9
# # ZC sequence length
# zc_length = 3989
# # ZC sequence roots
# zc_root = 5
# # ZC symbol rate
# zc_rate =0.1e9
# # The length of the nipple zero sequence
# num_zeros_start =500000
# # The length of the tail zero sequence
# num_zeros_end = 100000
# # DAC rate
# dac_rate = 5e9

# P_out = 1.29e-10










# The energy of a single photon
hv=1.2821e-19
# Variance of TxDSP data
DSP_data_variance = int(4)
# Order of TxDSP data
data_modulation_size = int(4)
# pcs parameter
# nu=1/(2*11)
# nu = 0.129
# Modulation format of TxDSP data
# data_modulation_cls = GaussianModulation(DSP_data_variance)
type="Gaussian"
# data_modulation_cls = PCSQAMModulation(DSP_data_variance,data_modulation_size,nu)
# data_modulation_cls = QAMModulation(DSP_data_variance,data_modulation_size)
# The number of quantum data per group
# data_num_symbols = int(15)
data_num_symbols = int(32*7)
# The number of groups
# iter = 512*2*5*10
# iter = 512
iter = 512*20
# Variance of train data *8
train_variance = DSP_data_variance*100
# Order of train data
train_modulation_size = 4
# Modulation format of train data
data_modulation_cls = GaussianModulation(DSP_data_variance)
train_modulation_cls = QAMModulation(train_variance, train_modulation_size)
# The number of train data per group
train_num_symbols = int(32)
# C_variance = 100*(DSP_data_variance)
#         # (DSP_data_variance)
# C_modulation_size=train_modulation_size
# C_frequencies=0.6e9
# # C_frequencies=0.9e9
# C_modulation_cls = QAMModulation(C_variance, C_modulation_size)
# C_symbol_rate=0.5e9
# C_roll_off=0.1

# pilots_frequencies=[0.7e9]
pilots_frequencies=[0.3e9]
pilots_amplitudes=[np.sqrt(0*(DSP_data_variance))]
# Repetition rate
symbol_rate = 0.5e9
# Roll-off factor of RRC filter 100*C_symbol_rate/symbol_rate
roll_off = 0.3

C_symbol_rate=0.1e9
C_variance =0*(DSP_data_variance)
C_frequencies=0.6e9
C_modulation_cls = QAMModulation(C_variance, train_modulation_size)

C_roll_off=0.2

# Signal mid-frequency frequency
# frequency_shift =2.3e9
frequency_shift =1e9
# ZC sequence length
# zc_length = 3989
zc_length = 3989
# ZC sequence roots
zc_root = 5
# ZC symbol rate
zc_rate =0.1e9
zc_freq=1.7e9
# The length of the nipple zero sequence
num_zeros_start =1
# The length of the tail zero sequence
num_zeros_end = 1
# DAC rate
dac_rate = 5e9

# # P_out = 1.29e-10
# # P_out = P_out*3.999/0.985588 *P_sequence_quantum/P_sequence
# # average photon number P_out / (hv * symbol_rate)
# alice_photon_number = P_out / (hv * symbol_rate)

"""
optional parameters:
pulsed (bool, optional): if False, raised cosine filtering is used. If True, rectangular filtering is used. Defaults to False.
load_final_sequence (bool, optional): load the final sequence instead of generating it if True. Defaults to False.
save_final_sequence (bool, optional): save the final sequence if True. Defaults to False.
final_sequence_path (QOSSTPath, optional): path to load or save the final sequence. Defaults to "".
save_quantum_sequence (bool, optional): save the quantum sequence if True. Defaults to False.
quantum_sequence_path (QOSSTPath, optional): path to save the quantum sequence. Defaults to "".
load_symbols (bool, optional): load the symbols instead of generating them if True. Defaults to False.
save_symbols (bool, optional): save the symbols if True. Defaults to False.
symbols_path (QOSSTPath, optional): path to load or save the quantum symbols. Defaults to "".
"""
pulsed=False
load_final_sequence = False
save_final_sequence = False
final_sequence_path = ""
save_quantum_sequence = False
quantum_sequence_path = ""
load_symbols = False
save_symbols = False
# data_path = f"0425_{type}_{symbol_rate / 1e9}G_frqshift_1.4G_Q+1C_0.5G_modified"
# data_path = f"1014_dual_XY_64Ps_90_500M_4096_onetime"

data_path = f"26"
# data_path = f"1020_dual_XY_64Ps_90_500M_4096_MIMO_1026"
# data_path = f"0913_single_pilot2"

# Required parameters G_zc_2_roll=0.2_Vtrain=16 _frqshift_{frequency_shift / 1e9}G  +C_1
# ADC rate
adc_rate = 5e9
# cutoff for the FIR filter for the quantum signal filtering, in Hz.
Qtone_filtering_cutoff = symbol_rate * (1 + roll_off)
# cutoff for the FIR filter for the pilot signal filtering, in Hz.
Ptone_filtering_cutoff = 200e3
Ctone_filtering_cutoff= C_symbol_rate * (1 + C_roll_off)
# Optional parameters
# if the clock is shared between Alice and Bob. Defaults to False.
shared_clock = True
# if the local oscillator is shared between Alice and Bob. Defaults to False.
shared_lo = False
# if the data should be processed at subframes. Defaults to False.
process_subframes = False
# if the previous parameter is True, the length, in samples, of the subframe. Defaults to 0.
subframe_length = 100
# FIR size. Defaults to 500.
fir_size = int(500)
# Maximal mismatch allowed by the clock recovery algorithm before aborting. If 0, the algorithm never aborts. Defaults to 0.
abort_clock_recovery = 0
# exclusion zones for the research of pilots (i.e. frequencies where we are sure the pilots are not), given as a list of tuples of float, each elements defining excluded segment (start frequency, stop frequency).
excl = None
# Size of the uniformed filter to apply to the phase of the recovered pilots for correction. Defaults to 0.
pilot_phase_filtering_size = 0
# number of samples to estimate the beat frequency between the two lasers. Defaults to 100000.
num_samples_fbeat_estimation = 100000
# detection schema to use for the DSP. Defaults to qosst_core.schema.emission.SINGLE_POLARISATION_RF_HETERODYNE.
schema = SINGLE_POLARISATION_RF_HETERODYNE
# whether to return a debug dict. Defaults to False.
debug = False
def main():
    # TxDSP_results= Txdsp.dsp_alice_params_QC(DSP_data_variance,data_modulation_size,data_modulation_cls
    #                                                                                       , data_num_symbols,iter,train_variance,train_modulation_size,train_modulation_cls ,train_num_symbols,pilots_frequencies, pilots_amplitudes,C_variance,C_frequencies,C_modulation_cls,C_symbol_rate,C_roll_off,
    #                                                                                       symbol_rate, roll_off,
    #                                                                                       frequency_shift,
    #                                                                                       zc_length,
    #                                                                                       zc_root,
    #                                                                                       zc_rate,
    #                                          zc_freq,
    #                                                                                       num_zeros_start,
    #                                                                                       num_zeros_end,
    #                                                                                       dac_rate,
    #                                                                                       pulsed,
    #                                                                                       load_final_sequence,
    #                                                                                       save_final_sequence,
    #                                                                                       final_sequence_path,
    #                                                                                       save_quantum_sequence,
    #                                                                                       quantum_sequence_path,
    #                                                                                       load_symbols,
    #                                                                                       save_symbols,
    #                                                                                       data_path)
    # aa=TxDSP_results[0][:,0]
    # # fig, (ax1) = plt.subplots(1, 1, layout='constrained')
    # # ax1.psd(aa, 512, dac_rate, color='red')
    # # ax1.set_ylabel("sequence")
    # # plt.show()
    # #
    # #
    # sps = int(dac_rate/symbol_rate)
    # E_sequence_quantum = np.sum(np.abs(TxDSP_results[2][:,0]) ** 2)
    # P_sequence_quantum = np.sum(np.real(TxDSP_results[2][:,0]) ** 2/ sps / (len(TxDSP_results[2][:,0])))
    # # P_sequence_Trainquantum = np.sum(np.real(TxDSP_results[4]) ** 2 / sps / (len(TxDSP_results[4])))
    # # P_sequence_PT = np.sum(np.real(TxDSP_results[3]) ** 2 / (len(TxDSP_results[3])))
    # E_sequence = np.sum(np.abs(TxDSP_results[0][:,0]) ** 2)
    # #
    # P_sequence = np.sum(np.real(TxDSP_results[0][:,0]) ** 2 / sps / (len(TxDSP_results[0]) / sps))
    # P_out_S_VM4 = (hv * symbol_rate) * 4/ 2 * P_sequence / P_sequence_quantum
    # P_out_S_VM8 = (hv * symbol_rate) * 8 / 2 * P_sequence / P_sequence_quantum
    # P_out_S_dBm = 10 * np.log10(P_out_S_VM4 * 1000)
    # P_out_S_dBm_VM8 = 10 * np.log10(P_out_S_VM8 * 1000)
    # sps = int(dac_rate / symbol_rate)
    # E_sequence_quantum = np.sum(np.abs(TxDSP_results[2][:,0]) ** 2)
    # P_sequence_quantum = np.sum(np.real(TxDSP_results[2][:,0]) ** 2 / sps / (len(TxDSP_results[2])))
    # E_sequence = np.sum(np.abs(TxDSP_results[0][:,0]) ** 2)
    # #
    # P_sequence = np.sum(np.real(TxDSP_results[0][:,0]) ** 2 / sps / (len(TxDSP_results[0]) / sps))
    # P_out_S_VM4 = (hv * symbol_rate) * 4 / 2 * P_sequence / P_sequence_quantum
    # P_out_S_VM8 = (hv * symbol_rate) * 8 / 2 * P_sequence / P_sequence_quantum
    # P_out_S_dBm = 10 * np.log10(P_out_S_VM4 * 1000)
    # P_out_S_dBm_VM8 = 10 * np.log10(P_out_S_VM8 * 1000)
    # P_out_C_dBm = 10 * np.log10(P_out_S_VM4 * 1000)
    #
    # if not os.path.exists(data_path):
    #     os.makedirs(data_path)
    # param1_filename = os.path.join(data_path, f"I_Xdata.txt")
    # param2_filename = os.path.join(data_path, f"Q_Xdata.txt")
    # param3_filename = os.path.join(data_path, f"train.mat")
    # param4_filename = os.path.join(data_path, f"symbol.mat")
    # # param5_filename = os.path.join(data_path, f"Csymbol.mat")
    # param6_filename = os.path.join(data_path, f"I_Ydata.txt")
    # param7_filename = os.path.join(data_path, f"Q_Ydata.txt")
    # aa = max(TxDSP_results[0][:,0])
    # bb=max(TxDSP_results[0][:,1])
    # np.savetxt(param1_filename, np.real(TxDSP_results[0][:,0]))
    # np.savetxt(param2_filename, np.imag(TxDSP_results[0][:,0]))
    # np.savetxt(param6_filename, np.real(TxDSP_results[0][:, 1]))
    # np.savetxt(param7_filename, np.imag(TxDSP_results[0][:, 1]))
    # savemat(param3_filename, {'train': [TxDSP_results[1]]})
    # savemat(param4_filename, {'symbol': [TxDSP_results[2]]})
    # # savemat(param5_filename, {'symbol': [TxDSP_results[3]]})
    # print(f"参数已保存: {param1_filename}, {param2_filename}, {param3_filename}, {param4_filename}")
    #
    # #
    # # sampling_rate = adc_rate
    # # pmd_coeff = 0.3
    # # DSP_symbol = TxDSP_results[0]
    # # DSP_symbol_XY = np.vstack((DSP_symbol, (DSP_symbol[::-1]))).T
    # #
    # #
    # #
    # # T_pmd = create_pmd_channel(50, pmd_coeff, 10, len(DSP_symbol), sampling_rate)
    # #
    # # E_in_freq = np.fft.fft(DSP_symbol_XY, axis=0)
    # # # 矩阵乘法
    # # E_out_freq = np.einsum('fij,fj->fi', T_pmd, E_in_freq)
    # # # 变换回时域
    # # E_out_time = np.fft.ifft(E_out_freq, axis=0)*10**(-(0.2*100)/20)
    # #
    # # # PMD_X=E_out_time[:,0]
    # # aa = Rxdsp.QC_dsp_bob(TxDSP_results[0],
    # #                       TxDSP_results[1],
    # #                       TxDSP_results[2],
    # #                       symbol_rate,
    # #                       TxDSP_results[3],
    # #                       C_symbol_rate,
    # #                       C_roll_off,
    # #                       C_frequencies,
    # #                       dac_rate,
    # #                       adc_rate,
    # #                       data_num_symbols,
    # #                       train_num_symbols,
    # #                       iter,
    # #                       roll_off,
    # #                       frequency_shift,
    # #                       zc_length,
    # #                       zc_root,
    # #                       zc_rate,
    # #                       Qtone_filtering_cutoff,
    # #                       Ctone_filtering_cutoff,
    # #                       Ptone_filtering_cutoff,
    # #                       process_subframes,
    # #                       subframe_length,
    # #                       fir_size,
    # #                       excl,
    # #                       pilot_phase_filtering_size,
    # #                       schema,
    # #                       debug,
    # #                       )
    # fig, (ax1) = plt.subplots(1, 1, layout='constrained')
    # ax1.psd(TxDSP_results[0][0:int(5e6), 1], 512, dac_rate, color='red')
    # ax1.set_ylabel("sequence")
    # plt.show()
    # #
    # plt.figure()
    # plt.plot(np.imag(TxDSP_results[0][0:int(5e6), 1]))
    # plt.title('The sended Quantum Sequence')
    # plt.show()
    #
    # plt.figure()
    # plt.scatter(np.real(TxDSP_results[2][:, 1]), np.imag(TxDSP_results[2][:, 1]))
    # plt.ylabel('p')
    # plt.xlabel('x')
    # # plt.ylim(-2, 2)
    # # plt.xlim(-2, 2)
    # plt.title('Constellation of sended QAM Symbols')
    # plt.show()
    # plt.figure()
    # plt.scatter(np.real(TxDSP_results[1][:, 1]), np.imag(TxDSP_results[1][:, 1]))
    # plt.ylabel('p')
    # plt.xlabel('x')
    # # plt.ylim(-2, 2)
    # # plt.xlim(-2, 2)
    # plt.title('Constellation of sended QPSK Symbols')
    # plt.show()
    # aa=1


    # rcParams['font.family'] = 'Times New Roman'
    # rcParams['axes.labelsize'] = 20
    # rcParams['axes.labelweight'] = 'bold'
    # rcParams['axes.linewidth'] = 2
    # fig, (ax1) = plt.subplots(1, 1, layout='constrained')
    #
    # ax1.psd((1000*data), 1024*16, 5e9, color='r',linewidth=3,label="Quantum signal in 25km")
    # ax1.psd((1000 * pilot_sequence), 1024*16 , 5e9, color='cornflowerblue', linewidth=3, label="Pilot")
    #
    # ax1.legend(fontsize=16)
    # ax1.set_ylabel("psd")
    # ax1.set_xlim(0, 2.5e9)
    # ax1.set_ylim(-120, -20)
    # ax1.grid(False)
    # ax1.set_xticks([0, 0.5e9, 1e9, 1.5e9, 2e9,2.5e9])
    # # 设置主刻度的标签， 带入主刻度旋转角度和字体大小参数
    # ax1.set_xticklabels(['0', '0.5', '1', '1.5', '1', '2.5'])
    # ax1.yaxis.set_major_locator(MultipleLocator(20))
    # ax1.tick_params(labelsize=14)
    # ax1.set_ylabel("Power(dBm)",fontsize=16)
    # ax1.set_xlabel("Frequency(GHz)",fontsize=16)
    # # 以下程序在验证导入光路数据正确性时使用
    # # fig, (ax1, ax2,ax3, ax4) = plt.subplots(4, 1, layout='constrained')
    # # ax1.psd(pilot_sequence, 512, 5e9, color='red')
    # # ax1.set_ylabel("pilot")
    # # ax2.psd(data, 512, 5e9, color='red')
    # # ax2.set_ylabel("quantum")
    # # ax3.psd(electronic_sequence, 512, 5e9, color='red')
    # # ax3.set_ylabel("electronic")
    # # ax4.psd(electronic_shot_sequence, 512, 5e9, color='red')
    # # ax4.set_ylabel("totol")
    # # ax1.set_xlim(0, 3e9)
    # # ax2.set_xlim(0, 3e9)
    # # ax3.set_xlim(0, 3e9)
    # # ax4.set_xlim(0, 3e9)
    # # ax1.set_ylim(-200, -90)
    # # ax2.set_ylim(-200, -90)
    # # ax3.set_ylim(-200, -90)
    # # ax4.set_ylim(-200, -90)
    # fig.savefig('PSD.png')
    # fig.savefig('PSD.eps', dpi=1000)
    # plt.show()
    # plt.plot(data)
    # plt.title("Received quantum sequence")
    # plt.show()
    # plt.plot(data5)
    # plt.title("Received quantum sequence5")
    # plt.show()
    #
    # plt.plot(pilot_sequence)
    # plt.title("Received pilot sequence")
    # plt.show()
    #
    # plt.plot(electronic_sequence)
    # plt.title("Received electronic noise")
    # plt.show()
    #
    # plt.plot(electronic_shot_sequence)
    # plt.title("Received totol noise")
    # plt.show()
#
#     # 定义要读取的文件夹路径
    sequenceI = np.loadtxt(os.path.join(data_path, 'I_Xdata.txt'))
    sequenceQ = np.loadtxt(os.path.join(data_path, 'I_Ydata.txt'))
    sequence_X = sequenceI + 1j * sequenceQ
    # sequenceI = np.loadtxt(os.path.join(data_path, 'I_Ydata.txt'))
    # sequenceQ = np.loadtxt(os.path.join(data_path, 'Q_Ydata.txt'))
    # sequence_Y = sequenceI + 1j * sequenceQ
    f =loadmat(os.path.join(data_path,'train.mat'))
    intData = f['train']
    train_sequence = intData[0][:,0]
    # train_sequence = np.real(intData[0][:, 0])+1j*np.real(intData[0][:, 1])
    f = scio.loadmat(os.path.join(data_path,'symbol.mat'))
    intData = f['symbol']
    DSP_symbols = intData[0][:,0]
    # DSP_symbols = np.real(intData[0][:, 0])+1j*np.real(intData[0][:, 1])

    # sequenceI = np.loadtxt(os.path.join(data_path, 'Idata.txt'))
    # sequenceQ = np.loadtxt(os.path.join(data_path, 'Qdata.txt'))
    # sequence_X = sequenceI + 1j * sequenceQ
    # f = loadmat(os.path.join(data_path, 'train.mat'))
    # intData = f['train']
    # train_sequence = intData[0]
    # f = scio.loadmat(os.path.join(data_path, 'symbol.mat'))
    # intData = f['symbol']
    # DSP_symbols = intData[0]

    # f = scio.loadmat(os.path.join(data_path, 'Csymbol.mat'))
    # intData = f['symbol']
    # C_DSP_symbols = intData[0]
    # DSP_symbols =C_DSP_symbols
    # train= max(train_sequence)
    # DSP = np.max(DSP_symbols)
    # sequence_max = max(np.abs(sequence))
    # fig, (ax1) = plt.subplots(1, 1, layout='constrained')
    # ax1.psd(sequence_Y, 512, dac_rate, color='red')
    # ax1.set_ylabel("sequence")
    # plt.show()
    # plt.figure()
    # plt.plot((sequence_X))
    # plt.title("TxDSP quantum sequence")
    # plt.show()
#     fig, (ax1) = plt.subplots(1, 1, layout='constrained')
#     ax1.psd((sequence_X), 512, dac_rate, color='red')
#     ax1.set_ylabel("TxDSP sequence")
#     ax1.set_ylim(-120, -60)
#     ax1.set_xlim(0, 2.5e9)
#     ax1.yaxis.set_major_locator(MultipleLocator(10))
#     plt.show()
#     #
#     #
#     aa=Rxdsp.QC_dsp_bob(sequence_X,
#         train_sequence,
#         DSP_symbols,
#         symbol_rate,
#         DSP_symbols,
#         C_symbol_rate,
#         C_roll_off,
#         C_frequencies,
#         dac_rate,
#         adc_rate,
#         data_num_symbols,
#         train_num_symbols,
#         iter,
#         roll_off,
#         frequency_shift,
#         zc_length,
#         zc_root,
#         zc_rate,
#         Qtone_filtering_cutoff,
#         Ctone_filtering_cutoff,
#         Ptone_filtering_cutoff,
#         process_subframes,
#         subframe_length,
#         fir_size,
#         excl,
#         pilot_phase_filtering_size,
#         schema,
#         debug,
# )
#     DSP_symbols=C_DSP_symbols
    sps = int(dac_rate / symbol_rate)
    E_sequence_quantum = np.sum(np.abs(DSP_symbols) ** 2)
    # P_sequence_quantum = np.sum(np.abs(DSP_symbols[:,0]) ** 2 )/ sps / (len(DSP_symbols[:,0]))
    P_sequence_quantum = np.sum(np.abs(DSP_symbols) ** 2) / sps / (len(DSP_symbols))
    # P_sequence_C=np.sum(np.abs(C_DSP_symbols) ** 2 )/ sps / (len(C_DSP_symbols))
    E_sequence = np.sum(np.abs(sequence_X) ** 2)
    P_sequence = np.sum(np.abs(sequence_X) ** 2 )/ sps / (len(sequence_X) / sps)
    P_out_S_VM4= (hv * symbol_rate) * 4 / 2 * P_sequence / P_sequence_quantum
    P_out_S_VM8 = (hv * symbol_rate) * 8 / 2 * P_sequence / P_sequence_quantum
    P_out_S_dBm = 10 * np.log10(P_out_S_VM4 * 1000)
    # P_out = 3.85195708555397e-10*0.346*(4/2.1829306)*0.419*1.491    # V_mod=2.18293*(4/2.1829306) = 4
    # P_out =5.333348954876203e-9
    P_out=2.92e-9
    # alice_photon_number = 20
    P_out = P_out * P_sequence_quantum / P_sequence
    # average photon number P_out / (hv * symbol_rate) 1.570362
    alice_photon_number = P_out / (hv * symbol_rate)
    # P_out_C = P_out * P_sequence_C / P_sequence
    # alice_photon_number_C= P_out_C / (hv * symbol_rate)
    # alice_photon_number=2
    # Vmod = 4

    # alice_photon_number = Vmod/2
    f2 = scio.loadmat(os.path.join(data_path,'spne102_ch1.mat'))
    electronic_sequence = f2['channel1_volts'][0]

    f4 = scio.loadmat(os.path.join(data_path,'spnt102_ch1.mat'))
    electronic_shot_sequence = f4['channel1_volts'][0]
    elec_raw = electronic_sequence.copy()
    shot_raw = electronic_shot_sequence.copy()
    # aa = np.var(electronic_sequence)
    # shot = np.var(electronic_shot_sequence) - np.var(electronic_sequence)
    # vel = np.var(electronic_sequence) / shot
    # file_path1 = os.path.join(data_path, f'spne101_ch3.mat')
    # electronic_sequence = read_mat_v73(file_path1, 'channel3_volts')[int(0e7):int(10e7):,0]
    # file_path1 = os.path.join(data_path, f'spnt101_ch3.mat')
    # electronic_shot_sequence = read_mat_v73(file_path1, 'channel3_volts')[int(0e7):int(10e7):,0]
        # 初始化一个空的数据框，用于存储输出
    results = pd.DataFrame(columns=['SNR', '\u03B7', 'v_{el}', 'transmittance', 'ksi_{alice}', 'SKR', 'snr_tr'])
    Bob_DSP_symbols_tol=[]
    DSP_symbols_tol=[]

    # 遍历文件夹，查找特定命名的文件
    for i in range(1,2):
        filename1 = f'sp1{ f"{i:02d}"}_ch1.mat'
        file_path1 = os .path.join(data_path, filename1)

        filename2 = f'sp1{ f"{i:02d}"}_ch2.mat'
        file_path2 = os.path.join(data_path, filename2)
        # 确保文件存在
        if os.path.isfile(file_path1) and os.path.isfile(file_path2):

            # ===== 加载原始数据（只一次）=====
            data_raw = scio.loadmat(file_path1)['channel1_volts'][0]
            pilot_raw = scio.loadmat(file_path2)['channel2_volts'][0]
            # 添加测试频差
            inidx = np.arange(len(data_raw))
            deltaidx = 1.0 / (1.0 + (0) * 1e-6)
            outidx = deltaidx * np.arange(len(data_raw))
            data_raw = interp1d(inidx, data_raw, kind='cubic')(outidx)
            pilot_raw = interp1d(inidx, pilot_raw, kind='cubic')(outidx)



            # ===== 频偏补偿反馈环 =====
            num_raw = len(data_raw)
            delta_f_total = 0.0

            print(f"\n===== [{filename1}] 开始频差反馈补偿 =====")

            while True:
                # ① interp1d 补偿（信号+噪声用同一公式）
                if abs(delta_f_total) < 1e-12:
                    data = data_raw
                    pilot_sequence = pilot_raw
                    electronic_sequence = elec_raw
                    electronic_shot_sequence = shot_raw
                else:
                    inidx = np.arange(num_raw)
                    deltaidx = 1.0 / (1.0 - delta_f_total)
                    outidx = deltaidx * np.arange(num_raw-5000)
                    data = interp1d(inidx, data_raw, kind='cubic')(outidx)
                    pilot_sequence = interp1d(inidx, pilot_raw, kind='cubic')(outidx)
                    # 噪声也同步补偿
                    elec_inidx = np.arange(len(elec_raw))
                    elec_outidx = deltaidx * np.arange(len(elec_raw)-4000)
                    electronic_sequence = interp1d(elec_inidx, elec_raw, kind='cubic')(elec_outidx)
                    shot_inidx = np.arange(len(shot_raw))
                    shot_outidx = deltaidx * np.arange(len(shot_raw)-4000)
                    electronic_shot_sequence = interp1d(shot_inidx, shot_raw, kind='cubic')(shot_outidx)

                # ② 跑轻量 DSP（只到 TR 拿频偏）
                freq_info = {}
                Rxdsp.dual_dsp_bob_shared_clock_unshared_lo_sig_modified(sequence_X, data,
                                                                          pilot_sequence,
                                                                          train_sequence,
                                                                          DSP_symbols,
                                                                          symbol_rate, DSP_symbols,
                                                                          C_symbol_rate,
                                                                          C_roll_off,
                                                                          C_frequencies,
                                                                          alice_photon_number,
                                                                          dac_rate,
                                                                          adc_rate,
                                                                          data_num_symbols,
                                                                          train_num_symbols,
                                                                          iter,
                                                                          roll_off,
                                                                          frequency_shift=frequency_shift,
                                                                          zc_length=3989,
                                                                          zc_root=5,
                                                                          zc_rate=zc_rate,
                                                                          Qtone_filtering_cutoff=Qtone_filtering_cutoff,
                                                                          Ctone_filtering_cutoff=Ctone_filtering_cutoff,
                                                                          Ptone_filtering_cutoff=Ptone_filtering_cutoff,
                                                                          process_subframes=process_subframes,
                                                                          subframe_length=subframe_length,
                                                                          fir_size=fir_size,
                                                                          excl=excl,
                                                                          pilot_phase_filtering_size=pilot_phase_filtering_size,
                                                                          schema=schema,
                                                                          debug=debug,
                                                                          electronic_sequence=electronic_sequence,
                                                                          electronic_shot_sequence=electronic_shot_sequence,
                                                                          _freq_out=freq_info,
                                                                          _freq_only=True)

                new_delta = freq_info["delta_f"]
                delta_f_ppm = new_delta * 1e6
                print(f"  [{filename1}] delta={delta_f_ppm:.4f}ppm  sum={delta_f_total*1e6:.4f}")

                # ③ 收敛判定：|delta_f| < 0.01 ppm
                if abs(delta_f_ppm) < 0.0005:
                    delta_f_total += new_delta
                    print(f"  [{filename1}] 频偏收敛，累计补偿 {delta_f_total * 1e6:.4f} ppm")
                    if abs(delta_f_total) >= 1e-12:
                        inidx = np.arange(num_raw)
                        deltaidx = 1.0 / (1.0 - delta_f_total)
                        outidx = deltaidx * np.arange(num_raw - 5000)
                        data = interp1d(inidx, data_raw, kind='cubic')(outidx)
                        pilot_sequence = interp1d(inidx, pilot_raw, kind='cubic')(outidx)
                        elec_outidx = deltaidx * np.arange(len(elec_raw)-4000)
                        electronic_sequence = interp1d(np.arange(len(elec_raw)), elec_raw, kind='cubic')(elec_outidx)
                        shot_outidx = deltaidx * np.arange(len(shot_raw)-4000)
                        electronic_shot_sequence = interp1d(np.arange(len(shot_raw)), shot_raw, kind='cubic')(shot_outidx)
                    break

                delta_f_total += new_delta

            # ===== 频偏收敛后，跑完整 DSP =====

            RxDSP_results = Rxdsp.dual_dsp_bob_shared_clock_unshared_lo_sig_modified(sequence_X, data,
                                                                                     pilot_sequence,
                                                                                     train_sequence,
                                                                                     DSP_symbols,
                                                                                     symbol_rate, DSP_symbols,
                                                                                     C_symbol_rate,
                                                                                     C_roll_off,
                                                                                     C_frequencies,
                                                                                     alice_photon_number,
                                                                                     dac_rate,
                                                                                     adc_rate,
                                                                                     data_num_symbols,
                                                                                     train_num_symbols,
                                                                                     iter,
                                                                                     roll_off,
                                                                                     frequency_shift=frequency_shift,
                                                                                     # frequency_shift,
                                                                                     zc_length=3989,
                                                                                     zc_root=5,
                                                                                     zc_rate=zc_rate,
                                                                                     Qtone_filtering_cutoff=Qtone_filtering_cutoff,
                                                                                     Ctone_filtering_cutoff=Ctone_filtering_cutoff,
                                                                                     Ptone_filtering_cutoff=Ptone_filtering_cutoff,
                                                                                     process_subframes=process_subframes,
                                                                                     subframe_length=subframe_length,
                                                                                     fir_size=fir_size,
                                                                                     excl=excl,
                                                                                     pilot_phase_filtering_size=pilot_phase_filtering_size,
                                                                                     schema=schema,
                                                                                     debug=debug,
                                                                                     electronic_sequence=electronic_sequence,
                                                                                     electronic_shot_sequence=electronic_shot_sequence,
                                                                                     _tr_2nd_en=False)

            [snrX, etaX, velX, transmittanceX, excess_noise_aliceX, skrX] = DefaultEstimator.estimate_noshot(
            RxDSP_results[1][0, :], RxDSP_results[0][0, :], alice_photon_number, RxDSP_results[2][0, :])

            aa=1
            print(f'\n--sp1{ f"{i:02d}"}_ch1.mat:')
            print(transmittanceX)
            print(excess_noise_aliceX)
            print(skrX)
            new_row = pd.DataFrame(
                {'数据5120': filename1, 'SNR': snrX, '\u03B7': etaX, 'v_{el}': velX, 'transmittance': transmittanceX,
                 'ksi_{alice}': excess_noise_aliceX, 'SKR': skrX, 'snr_tr': RxDSP_results[3]}, index=[0])
            results = pd.concat([results, new_row], ignore_index=True)
        else:
            print(f"文件 {filename1} 或 {filename2} 不存在。")
    excel_file_path = os.path.join(data_path, f"26km_{type}_{symbol_rate / 1e9}G_useful.xlsx")
    # 检查 Excel 文件是否存在，不存在则创建一个新的
    if not os.path.exists(excel_file_path):
        # 创建一个新的 Excel 工作簿
        with pd.ExcelWriter(excel_file_path, engine='openpyxl') as writer:
            pd.DataFrame().to_excel(writer, index=False, header=False)
    # 将结果写入 Excel 文件
    with pd.ExcelWriter(excel_file_path, mode='a', engine='openpyxl', if_sheet_exists='overlay') as writer:
        start_row = writer.sheets['Sheet1'].max_row
        # 合并单元格并写入题头
        worksheet = writer.sheets['Sheet1']
        worksheet.merge_cells(start_row=start_row + 1, start_column=1, end_row=start_row + 1, end_column=3)
        worksheet.cell(row=start_row + 1, column=1, value='数据文件名')
        # 写入列名
        worksheet.cell(row=start_row + 2, column=1, value='SNR')
        worksheet.cell(row=start_row + 2, column=2, value='\u03B7')
        worksheet.cell(row=start_row + 2, column=3, value='v_{el}')  # 可以保留此格式
        worksheet.cell(row=start_row + 2, column=4, value='transmittance')
        worksheet.cell(row=start_row + 2, column=5, value='ksi_{alice}')
        worksheet.cell(row=start_row + 2, column=6, value='SKR')  # 可以保留此格式
        worksheet.cell(row=start_row + 2, column=7, value='snr_tr')
        # 将数据写入 Excel
        results.to_excel(writer, index=False, header=False, startrow=start_row + 3, sheet_name='Sheet1')

    # [snr_tol, eta_tol, vel_tol, transmittance_tol, excess_noise_alice_tol, skr_tol] = DefaultEstimator.estimate(
    #     DSP_symbols_tol, Bob_DSP_symbols_tol, alice_photon_number, electronic_DSP_symbols, electronic_shot_DSP_symbols)
    # tot_par=[snr_tol, eta_tol, vel_tol, transmittance_tol, excess_noise_alice_tol, skr_tol]
    aa=1


def create_pmd_channel(L, pmd_coeff, N_sections, N_samples, sampling_rate):
    """创建PMD信道的琼斯矩阵传输函数"""
    sigma_x = np.array([[0, 1], [1, 0]], dtype=complex)
    sigma_y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    sigma_z = np.array([[1, 0], [0, -1]], dtype=complex)

    mean_dgd_total = pmd_coeff * np.sqrt(L)
    dgd_per_section = (mean_dgd_total / np.sqrt(N_sections)) * 1e-12

    freq = np.fft.fftfreq(N_samples, d=1 / sampling_rate)
    omega = 2 * np.pi * freq

    T_total = np.array([np.eye(2, dtype=complex)] * len(omega))

    print(f"开始构建 {N_sections} 段的 PMD 信道...")
    for i in range(N_sections):
        rand_vec = np.random.randn(3)
        rand_vec /= np.linalg.norm(rand_vec)
        a, b, c = rand_vec
        sigma_i = a * sigma_x + b * sigma_y + c * sigma_z

        exponent = -1j * omega[:, np.newaxis, np.newaxis] * (dgd_per_section / 2) * sigma_i
        T_i = np.array([expm(exp) for exp in exponent])
        T_total = np.einsum('fij,fjk->fik', T_i, T_total)
        if (i + 1) % 20 == 0:
            print(f"  ...已完成 {i + 1}/{N_sections} 段")

    return T_total


def read_mat_v73(file_path, variable_name):
    """
    读取MATLAB v7.3格式的.mat文件

    Parameters:
    file_path: .mat文件路径
    variable_name: 要读取的变量名
    """
    try:
        with h5py.File(file_path, 'r') as f:
            # 读取数据
            data = f[variable_name][:]
            return data
    except Exception as e:
        print(f"读取文件失败: {e}")
        return None


if __name__ == "__main__":
    main()
