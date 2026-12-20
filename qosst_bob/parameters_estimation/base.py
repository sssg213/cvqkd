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
Define abstract class for estimators.
"""
import abc
import logging
from typing import Tuple
import matplotlib.pyplot as plt
import numpy as np
from qosst_skr.gaussian_trusted_heterodyne_asymptotic import GaussianTrustedHeterodyneAsymptotic

logger = logging.getLogger(__name__)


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


# pylint: disable=too-few-public-methods
class BaseEstimator(abc.ABC):
    """
    Base abstract estimator.
    """

    @staticmethod
    @abc.abstractmethod
    def estimate(
        alice_symbols: np.ndarray,
        bob_symbols: np.ndarray,
        alice_photon_number: float,
        electronic_symbols: np.ndarray,
        electronic_shot_symbols: np.ndarray,
    ) -> Tuple[float, float, float]:
        """
        Estimate the transmittance and excess noise given
        the symbols of Alice and Bob, symbols for the shot noise and
        electronic noise and the avarage photon number at Alice's output.

        Transmittance should be here understood as total transmittance hence
        eta * T.

        Args:
            alice_symbols (np.ndarray): symbols sent by Alice.
            bob_symbols (np.ndarray): symbols received by Bob, after DSP.
            alice_photon_number (float): average number of photon at Alice's output.
            electronic_symbols (np.ndarray): electronic noise data after equivalent DSP.
            electronic_shot_symbols (np.ndarray): electronic and shot noise data, after equivalent DSP.

        Returns:
            Tuple[float, float, float]: tuple containing the transmittance, the excess noise at Bob side and the electronic noise.
        """


class DefaultEstimator(BaseEstimator):
    """
    Default estimator.
    """

    @staticmethod
    def estimate(
        alice_symbols: np.ndarray,
        bob_symbols: np.ndarray,
        alice_photon_number: float,
        electronic_symbols: np.ndarray,
        electronic_shot_symbols: np.ndarray,
    ) -> Tuple[float, float, float]:
        """
        Estimate the transmittance, excess noise and electronic noise by
        using the covariance method.

        Args:
            alice_symbols (np.ndarray): symbols sent by Alice.
            bob_symbols (np.ndarray): symbols received by Bob, after DSP.
            alice_photon_number (float): average number of photon at Alice's output.
            electronic_symbols (np.ndarray): electronic noise data after equivalent DSP.
            electronic_shot_symbols (np.ndarray): electronic and shot noise data, after equivalent DSP.

        Returns:
            Tuple[float, float, float]: tuple containing the transmittance, the excess noise at Bob side and the electronic noise.
        """
        # alice_photon_number=4
        electronic_symbols = complex_to_real(electronic_symbols[4000:])
        electronic_shot_symbols = complex_to_real(electronic_shot_symbols[4000:])
        x_a = np.sqrt(2*alice_photon_number/np.var(np.real(alice_symbols)))*np.real(alice_symbols)
        p_a = np.sqrt(2*alice_photon_number/np.var(np.imag(alice_symbols)))*np.imag(alice_symbols)

        alice_symbols = complex_to_real(alice_symbols)
        aa=np.sum(np.real(bob_symbols)**2)
        bb = np.sum(np.imag(bob_symbols) ** 2)
        # x_b = np.real(downsample_data)
        # p_b = np.imag(downsample_data)
        # pho = np.mean(x_b * p_b)
        # P_x = np.mean(x_b ** 2)
        # P_p = np.mean(p_b ** 2)
        # p_b0 = p_b - x_b * pho / P_x
        # downsample_data = x_b + 1j * p_b0
        bob_symbols0=bob_symbols
        bob_symbols = complex_to_real(bob_symbols)


        conversion_factor = np.sqrt(
            alice_photon_number / np.mean(np.abs(alice_symbols) ** 2)
        )
        aa=np.var(electronic_symbols)
        shot = np.var(electronic_shot_symbols) -np.var(electronic_symbols)
        vel = np.var(electronic_symbols) / shot
        aa1 = np.sum(np.abs(bob_symbols))
        bob_symbols = bob_symbols / np.sqrt(shot)
        aa0=np.sum(np.abs(bob_symbols))
        factor = np.cov([alice_symbols, bob_symbols])[0][1].real / np.var(alice_symbols)
        transmittance = factor ** 2 / conversion_factor ** 2
        # excess_noise_bob = 2*np.var(factor * alice_symbols - bob_symbols) -1- 1 - vel
        x_bob = np.real(bob_symbols0)/  np.sqrt(shot)
        p_bob = np.imag(bob_symbols0)/ np.sqrt(shot)
        ###2024.10.18 fl
        alice_IQ_symbols=np.sqrt(2*alice_photon_number/np.var(alice_symbols))*alice_symbols
        Cov_B0_xB = np.cov(alice_IQ_symbols, bob_symbols)[0][1]
        Cov_B0_B = np.sqrt(2)*np.cov(alice_IQ_symbols, bob_symbols)[0][1]
        V_B0 = np.var(alice_IQ_symbols)
        V_B = np.var(bob_symbols)
        T_tot = 2*(Cov_B0_xB/V_B0)**2
        # T_tot = T_ch * eta_d
        ksi_tot = V_B - (T_tot/2)*V_B0
        ksi_ch_aliceB=(ksi_tot-1-vel)/(0.5*T_tot)
        ksi_ch_BobB=ksi_tot-1-vel
        # ksi_tot = ksi_ch + vel + 1
        # plt.figure()
        # plt.hist(x_bob, bins=1000, density=True, alpha=0.6)
        # # plt.plot(x, pdf, '-k', label='receiver data')
        # plt.title('receiver data')
        # plt.legend()
        # plt.show()
        #
        # plt.figure()
        # plt.hist(x_a, bins=1000, density=True, alpha=0.6)
        # # plt.plot(x, pdf, '-k', label='receiver data')
        # plt.title('send data')
        # plt.legend()
        # plt.show()
        # plt.figure()
        # plt.scatter(x_a,x_bob)
        # plt.title('x')
        # plt.xlabel('x_Alice')
        # plt.ylabel('x_Bob')
        # plt.xlim(-10,10)
        # plt.ylim(-10,10)
        # plt.show()
        # plt.figure()
        # plt.scatter(p_a, p_bob)
        # # plt.title('Histogram')
        # plt.xlabel('p_Alice')
        # plt.ylabel('p_Bob')
        # plt.title('p')
        # plt.xlim(-10, 10)
        # plt.ylim(-10, 10)
        # plt.show()
        # P_R=1.9724227361148505e-7
        # hv = 1.2821e-19
        # symbol_rate =0.5e9
        # E_R=2*P_R /((hv * symbol_rate))
        # E_R=2000
        eta = 0.44
        # eta =0.1677
        # eta = 0.63471


        cov_data = np.cov(alice_IQ_symbols, bob_symbols)[0][1]
        # compute <x,x>
        auto_data = np.cov(alice_IQ_symbols, alice_IQ_symbols)[0][0]
        t_data = (cov_data * np.conj(auto_data)) / (auto_data * np.conj(auto_data))
        z_data = (bob_symbols - t_data * alice_IQ_symbols)
        snr = 10 * np.log10((np.var(np.sqrt(2)*(bob_symbols- z_data))) / np.var(z_data))
        # transmittance=0.9*eta
        ksi_ch_bob=((transmittance * 2 * alice_photon_number / (10 ** (snr / 10))) -1-vel)
        ksi_ch_alice = ((transmittance * 2 * alice_photon_number / (10 ** (snr / 10))) -1-vel)/(0.5*transmittance)
        ksi_ch_alice0=(np.var(z_data)-vel-1)/(t_data**2)
        beta = 0.96
        transmittance_loss = transmittance / eta
        # line_loss=transmittance_loss/1.078

        # CHI_det=(2-eta+2*vel)/eta
        # CHI_trust = (2 *alice_photon_number / E_R) * CHI_det
        #
        # CHI_line=1/transmittance_loss-1+ksi_ch_alice
        # ksi_ch_alice_att0=(CHI_line-(2 * alice_photon_number / E_R)*CHI_det/transmittance_loss)+1-1/transmittance_loss
        # vel_att=(((((2 * alice_photon_number / E_R)+1)*CHI_det)*eta)+eta-2)/2
        # ksi_ch_alice_att1=((transmittance * 2 * alice_photon_number / (10 ** (snr / 10))) -1-vel_att)/(0.5*transmittance)
        #
        if ksi_ch_alice>0 and transmittance_loss<1:
            skr = GaussianTrustedHeterodyneAsymptotic()._skr(2 * alice_photon_number, transmittance_loss,
                                                         ksi_ch_alice, eta, vel, beta)
        else:
            skr =0



        # if ksi_ch_alice_att1 > 0:
        #     skr_att = GaussianTrustedHeterodyneAsymptotic()._skr(2 * alice_photon_number, transmittance_loss,
        #                                                      ksi_ch_alice_att1, eta, vel_att, beta)
        # else:
        #     skr_att = 0
        #
        # P_R2 = 1.9724227361148505e-7*10
        # hv = 1.2821e-19
        # symbol_rate = 0.5e9
        # E_R = 2 * P_R2 / ((hv * symbol_rate))
        # # E_R=2000
        # eta = 0.652
        #
        # cov_data = np.cov(alice_IQ_symbols, bob_symbols)[0][1]
        # # compute <x,x>
        # auto_data = np.cov(alice_IQ_symbols, alice_IQ_symbols)[0][0]
        # t_data = (cov_data * np.conj(auto_data)) / (auto_data * np.conj(auto_data))
        # z_data = (bob_symbols - t_data * alice_IQ_symbols)
        # snr = 10 * np.log10((np.var(np.sqrt(2) * (bob_symbols - z_data))) / np.var(z_data))
        # ksi_ch_bob = ((transmittance * 2 * alice_photon_number / (10 ** (snr / 10))) - 1 - vel)
        # ksi_ch_alice = ((transmittance * 2 * alice_photon_number / (10 ** (snr / 10))) - 1 - vel) / (
        #             0.5 * transmittance)
        # ksi_ch_alice0 = (np.var(z_data) - vel - 1) / (t_data ** 2)
        # beta = 0.96
        # transmittance_loss = transmittance / eta
        #
        # CHI_det = (2 - eta + 2 * vel) / eta
        # CHI_trust2 = (2 * alice_photon_number / E_R) * CHI_det
        #
        # CHI_line = 1 / transmittance_loss - 1 + ksi_ch_alice
        # ksi_ch_alice_att2 = (CHI_line - (
        #             2 * alice_photon_number / E_R) * CHI_det / transmittance_loss) + 1 - 1 / transmittance_loss
        # vel_att = (((((2 * alice_photon_number / E_R) + 1) * CHI_det) * eta) + eta - 2) / 2
        # ksi_ch_alice_att2 = ((transmittance * 2 * alice_photon_number / (10 ** (snr / 10))) - 1 - vel_att) / (
        #             0.5 * transmittance)
        #
        #
        # if ksi_ch_alice_att1 > 0:
        #     skr_att2 = GaussianTrustedHeterodyneAsymptotic()._skr(2 * alice_photon_number, transmittance_loss,
        #                                                          ksi_ch_alice_att1, eta, vel_att, beta)
        # else:
        #     skr_att2 = 0
        # return snr,eta,vel,transmittance_loss, ksi_ch_alice, skr
        return snr,eta,vel,transmittance_loss, ksi_ch_alice, skr


    def estimate_sta(
        alice_symbols: np.ndarray,
        bob_symbols: np.ndarray,
        alice_photon_number: float,
        electronic_symbols: np.ndarray,
        electronic_shot_symbols: np.ndarray,
    ) -> Tuple[float, float, float]:
        """
        Estimate the transmittance, excess noise and electronic noise by
        using the covariance method.

        Args:
            alice_symbols (np.ndarray): symbols sent by Alice.
            bob_symbols (np.ndarray): symbols received by Bob, after DSP.
            alice_photon_number (float): average number of photon at Alice's output.
            electronic_symbols (np.ndarray): electronic noise data after equivalent DSP.
            electronic_shot_symbols (np.ndarray): electronic and shot noise data, after equivalent DSP.

        Returns:
            Tuple[float, float, float]: tuple containing the transmittance, the excess noise at Bob side and the electronic noise.
        """
        # alice_photon_number=4
        electronic_symbols = complex_to_real(electronic_symbols[4000:])
        electronic_shot_symbols = complex_to_real(electronic_shot_symbols[4000:])
        x_a = np.sqrt(2*alice_photon_number/np.var(np.real(alice_symbols)))*np.real(alice_symbols)
        p_a = np.sqrt(2*alice_photon_number/np.var(np.imag(alice_symbols)))*np.imag(alice_symbols)

        alice_symbols = complex_to_real(alice_symbols)
        aa=np.sum(np.real(bob_symbols)**2)
        bb = np.sum(np.imag(bob_symbols) ** 2)
        # x_b = np.real(downsample_data)
        # p_b = np.imag(downsample_data)
        # pho = np.mean(x_b * p_b)
        # P_x = np.mean(x_b ** 2)
        # P_p = np.mean(p_b ** 2)
        # p_b0 = p_b - x_b * pho / P_x
        # downsample_data = x_b + 1j * p_b0
        bob_symbols0=bob_symbols
        bob_symbols = complex_to_real(bob_symbols)


        conversion_factor = np.sqrt(
            alice_photon_number / np.mean(np.abs(alice_symbols) ** 2)
        )
        aa=np.var(electronic_symbols)
        shot = np.var(electronic_shot_symbols) -np.var(electronic_symbols)
        vel = np.var(electronic_symbols) / shot
        aa1 = np.sum(np.abs(bob_symbols))
        bob_symbols = bob_symbols / np.sqrt(shot)
        aa0=np.sum(np.abs(bob_symbols))
        factor = np.cov([alice_symbols, bob_symbols])[0][1].real / np.var(alice_symbols)
        transmittance = factor ** 2 / conversion_factor ** 2
        # excess_noise_bob = 2*np.var(factor * alice_symbols - bob_symbols) -1- 1 - vel
        x_bob = np.real(bob_symbols0)/  np.sqrt(shot)
        p_bob = np.imag(bob_symbols0)/ np.sqrt(shot)
        ###2024.10.18 fl
        alice_IQ_symbols=np.sqrt(2*alice_photon_number/np.var(alice_symbols))*alice_symbols
        Cov_B0_xB = np.cov(alice_IQ_symbols, bob_symbols)[0][1]
        Cov_B0_B = np.sqrt(2)*np.cov(alice_IQ_symbols, bob_symbols)[0][1]
        V_B0 = np.var(alice_IQ_symbols)
        V_B = np.var(bob_symbols)
        T_tot = 2*(Cov_B0_xB/V_B0)**2
        # T_tot = T_ch * eta_d
        ksi_tot = V_B - (T_tot/2)*V_B0
        ksi_ch_aliceB=(ksi_tot-1-vel)/(0.5*T_tot)
        ksi_ch_BobB=ksi_tot-1-vel
        # ksi_tot = ksi_ch + vel + 1
        # plt.figure()
        # plt.hist(x_bob, bins=1000, density=True, alpha=0.6)
        # # plt.plot(x, pdf, '-k', label='receiver data')
        # plt.title('receiver data')
        # plt.legend()
        # plt.show()
        #
        # plt.figure()
        # plt.hist(x_a, bins=1000, density=True, alpha=0.6)
        # # plt.plot(x, pdf, '-k', label='receiver data')
        # plt.title('send data')
        # plt.legend()
        # plt.show()
        # plt.figure()
        # plt.scatter(x_a,x_bob)
        # plt.title('x')
        # plt.xlabel('x_Alice')
        # plt.ylabel('x_Bob')
        # plt.xlim(-10,10)
        # plt.ylim(-10,10)
        # plt.show()
        # plt.figure()
        # plt.scatter(p_a, p_bob)
        # # plt.title('Histogram')
        # plt.xlabel('p_Alice')
        # plt.ylabel('p_Bob')
        # plt.title('p')
        # plt.xlim(-10, 10)
        # plt.ylim(-10, 10)
        # plt.show()
        # P_R=1.9724227361148505e-7
        # hv = 1.2821e-19
        # symbol_rate =0.5e9
        # E_R=2*P_R /((hv * symbol_rate))
        # E_R=2000
        eta = 0.66
        # eta =0.1677
        # eta = 0.63471


        cov_data = np.cov(alice_IQ_symbols, bob_symbols)[0][1]
        # compute <x,x>
        auto_data = np.cov(alice_IQ_symbols, alice_IQ_symbols)[0][0]
        t_data = (cov_data * np.conj(auto_data)) / (auto_data * np.conj(auto_data))
        z_data = (bob_symbols - t_data * alice_IQ_symbols)
        snr = 10 * np.log10((np.var(np.sqrt(2)*(bob_symbols- z_data))) / np.var(z_data))
        # transmittance=0.9*eta
        ksi_ch_bob=((transmittance * 2 * alice_photon_number / (10 ** (snr / 10))) -1-vel)
        ksi_ch_alice = ((transmittance * 2 * alice_photon_number / (10 ** (snr / 10))) -1-vel)/(0.5*transmittance)
        ksi_ch_alice0=(np.var(z_data)-vel-1)/(t_data**2)
        beta = 0.96
        transmittance_loss = transmittance / eta
        # line_loss=transmittance_loss/1.078

        # CHI_det=(2-eta+2*vel)/eta
        # CHI_trust = (2 *alice_photon_number / E_R) * CHI_det
        #
        # CHI_line=1/transmittance_loss-1+ksi_ch_alice
        # ksi_ch_alice_att0=(CHI_line-(2 * alice_photon_number / E_R)*CHI_det/transmittance_loss)+1-1/transmittance_loss
        # vel_att=(((((2 * alice_photon_number / E_R)+1)*CHI_det)*eta)+eta-2)/2
        # ksi_ch_alice_att1=((transmittance * 2 * alice_photon_number / (10 ** (snr / 10))) -1-vel_att)/(0.5*transmittance)
        #
        if ksi_ch_alice>0 and transmittance_loss<1:
            skr = GaussianTrustedHeterodyneAsymptotic()._skr(2 * alice_photon_number, transmittance_loss,
                                                         ksi_ch_alice, eta, vel, beta)
        else:
            skr =0



        # if ksi_ch_alice_att1 > 0:
        #     skr_att = GaussianTrustedHeterodyneAsymptotic()._skr(2 * alice_photon_number, transmittance_loss,
        #                                                      ksi_ch_alice_att1, eta, vel_att, beta)
        # else:
        #     skr_att = 0
        #
        # P_R2 = 1.9724227361148505e-7*10
        # hv = 1.2821e-19
        # symbol_rate = 0.5e9
        # E_R = 2 * P_R2 / ((hv * symbol_rate))
        # # E_R=2000
        # eta = 0.652
        #
        # cov_data = np.cov(alice_IQ_symbols, bob_symbols)[0][1]
        # # compute <x,x>
        # auto_data = np.cov(alice_IQ_symbols, alice_IQ_symbols)[0][0]
        # t_data = (cov_data * np.conj(auto_data)) / (auto_data * np.conj(auto_data))
        # z_data = (bob_symbols - t_data * alice_IQ_symbols)
        # snr = 10 * np.log10((np.var(np.sqrt(2) * (bob_symbols - z_data))) / np.var(z_data))
        # ksi_ch_bob = ((transmittance * 2 * alice_photon_number / (10 ** (snr / 10))) - 1 - vel)
        # ksi_ch_alice = ((transmittance * 2 * alice_photon_number / (10 ** (snr / 10))) - 1 - vel) / (
        #             0.5 * transmittance)
        # ksi_ch_alice0 = (np.var(z_data) - vel - 1) / (t_data ** 2)
        # beta = 0.96
        # transmittance_loss = transmittance / eta
        #
        # CHI_det = (2 - eta + 2 * vel) / eta
        # CHI_trust2 = (2 * alice_photon_number / E_R) * CHI_det
        #
        # CHI_line = 1 / transmittance_loss - 1 + ksi_ch_alice
        # ksi_ch_alice_att2 = (CHI_line - (
        #             2 * alice_photon_number / E_R) * CHI_det / transmittance_loss) + 1 - 1 / transmittance_loss
        # vel_att = (((((2 * alice_photon_number / E_R) + 1) * CHI_det) * eta) + eta - 2) / 2
        # ksi_ch_alice_att2 = ((transmittance * 2 * alice_photon_number / (10 ** (snr / 10))) - 1 - vel_att) / (
        #             0.5 * transmittance)
        #
        #
        # if ksi_ch_alice_att1 > 0:
        #     skr_att2 = GaussianTrustedHeterodyneAsymptotic()._skr(2 * alice_photon_number, transmittance_loss,
        #                                                          ksi_ch_alice_att1, eta, vel_att, beta)
        # else:
        #     skr_att2 = 0
        # return snr,eta,vel,transmittance_loss, ksi_ch_alice, skr
        return snr,eta,vel,transmittance_loss, ksi_ch_alice, skr
    def estimate_onetime(
        alice_symbols: np.ndarray,
        bob_symbols: np.ndarray,
        alice_photon_number: float,
        electronic_symbols: np.ndarray,
        electronic_shot_symbols: np.ndarray,
    ) -> Tuple[float, float, float]:
        """
        Estimate the transmittance, excess noise and electronic noise by
        using the covariance method.

        Args:
            alice_symbols (np.ndarray): symbols sent by Alice.
            bob_symbols (np.ndarray): symbols received by Bob, after DSP.
            alice_photon_number (float): average number of photon at Alice's output.
            electronic_symbols (np.ndarray): electronic noise data after equivalent DSP.
            electronic_shot_symbols (np.ndarray): electronic and shot noise data, after equivalent DSP.

        Returns:
            Tuple[float, float, float]: tuple containing the transmittance, the excess noise at Bob side and the electronic noise.
        """
        # alice_photon_number=4
        electronic_symbols = complex_to_real(electronic_symbols[4000:])
        electronic_shot_symbols = complex_to_real(electronic_shot_symbols[4000:])
        x_a = np.sqrt(2*alice_photon_number/np.var(np.real(alice_symbols)))*np.real(alice_symbols)
        p_a = np.sqrt(2*alice_photon_number/np.var(np.imag(alice_symbols)))*np.imag(alice_symbols)

        alice_symbols = complex_to_real(alice_symbols)
        aa=np.sum(np.real(bob_symbols)**2)
        bb = np.sum(np.imag(bob_symbols) ** 2)
        # x_b = np.real(downsample_data)
        # p_b = np.imag(downsample_data)
        # pho = np.mean(x_b * p_b)
        # P_x = np.mean(x_b ** 2)
        # P_p = np.mean(p_b ** 2)
        # p_b0 = p_b - x_b * pho / P_x
        # downsample_data = x_b + 1j * p_b0
        bob_symbols0=bob_symbols
        bob_symbols = complex_to_real(bob_symbols)


        conversion_factor = np.sqrt(
            alice_photon_number / np.mean(np.abs(alice_symbols) ** 2)
        )
        aa=np.var(electronic_symbols)
        shot = np.var(electronic_shot_symbols)
        vel =0
        aa1 = np.sum(np.abs(bob_symbols))
        bob_symbols = bob_symbols / np.sqrt(shot)
        aa0=np.sum(np.abs(bob_symbols))
        factor = np.cov([alice_symbols, bob_symbols])[0][1].real / np.var(alice_symbols)
        transmittance = factor ** 2 / conversion_factor ** 2
        # excess_noise_bob = 2*np.var(factor * alice_symbols - bob_symbols) -1- 1 - vel
        x_bob = np.real(bob_symbols0)/  np.sqrt(shot)
        p_bob = np.imag(bob_symbols0)/ np.sqrt(shot)
        ###2024.10.18 fl
        alice_IQ_symbols=np.sqrt(2*alice_photon_number/np.var(alice_symbols))*alice_symbols
        Cov_B0_xB = np.cov(alice_IQ_symbols, bob_symbols)[0][1]
        Cov_B0_B = np.sqrt(2)*np.cov(alice_IQ_symbols, bob_symbols)[0][1]
        V_B0 = np.var(alice_IQ_symbols)
        V_B = np.var(bob_symbols)
        T_tot = 2*(Cov_B0_xB/V_B0)**2
        # T_tot = T_ch * eta_d
        ksi_tot = V_B - (T_tot/2)*V_B0
        ksi_ch_aliceB=(ksi_tot-1-vel)/(0.5*T_tot)
        ksi_ch_BobB=ksi_tot-1-vel
        # ksi_tot = ksi_ch + vel + 1
        # plt.figure()
        # plt.hist(x_bob, bins=1000, density=True, alpha=0.6)
        # # plt.plot(x, pdf, '-k', label='receiver data')
        # plt.title('receiver data')
        # plt.legend()
        # plt.show()
        #
        # plt.figure()
        # plt.hist(x_a, bins=1000, density=True, alpha=0.6)
        # # plt.plot(x, pdf, '-k', label='receiver data')
        # plt.title('send data')
        # plt.legend()
        # plt.show()
        # plt.figure()
        # plt.scatter(x_a,x_bob)
        # plt.title('x')
        # plt.xlabel('x_Alice')
        # plt.ylabel('x_Bob')
        # plt.xlim(-10,10)
        # plt.ylim(-10,10)
        # plt.show()
        # plt.figure()
        # plt.scatter(p_a, p_bob)
        # # plt.title('Histogram')
        # plt.xlabel('p_Alice')
        # plt.ylabel('p_Bob')
        # plt.title('p')
        # plt.xlim(-10, 10)
        # plt.ylim(-10, 10)
        # plt.show()
        # P_R=1.9724227361148505e-7
        # hv = 1.2821e-19
        # symbol_rate =0.5e9
        # E_R=2*P_R /((hv * symbol_rate))
        # E_R=2000
        eta = 0.2885
        # eta =0.1677
        # eta = 0.63471


        cov_data = np.cov(alice_IQ_symbols, bob_symbols)[0][1]
        # compute <x,x>
        auto_data = np.cov(alice_IQ_symbols, alice_IQ_symbols)[0][0]
        t_data = (cov_data * np.conj(auto_data)) / (auto_data * np.conj(auto_data))
        z_data = (bob_symbols - t_data * alice_IQ_symbols)
        snr = 10 * np.log10((np.var(np.sqrt(2)*(bob_symbols- z_data))) / np.var(z_data))
        # transmittance=0.9*eta
        ksi_ch_bob=((transmittance * 2 * alice_photon_number / (10 ** (snr / 10))) -1-vel)
        ksi_ch_alice = ((transmittance * 2 * alice_photon_number / (10 ** (snr / 10))) -1-vel)/(0.5*transmittance)
        ksi_ch_alice0=(np.var(z_data)-vel-1)/(t_data**2)
        beta = 0.96
        transmittance_loss = transmittance / eta
        # line_loss=transmittance_loss/1.078

        # CHI_det=(2-eta+2*vel)/eta
        # CHI_trust = (2 *alice_photon_number / E_R) * CHI_det
        #
        # CHI_line=1/transmittance_loss-1+ksi_ch_alice
        # ksi_ch_alice_att0=(CHI_line-(2 * alice_photon_number / E_R)*CHI_det/transmittance_loss)+1-1/transmittance_loss
        # vel_att=(((((2 * alice_photon_number / E_R)+1)*CHI_det)*eta)+eta-2)/2
        # ksi_ch_alice_att1=((transmittance * 2 * alice_photon_number / (10 ** (snr / 10))) -1-vel_att)/(0.5*transmittance)
        #
        if ksi_ch_alice>0 and transmittance_loss<1:
            skr = GaussianTrustedHeterodyneAsymptotic()._skr(2 * alice_photon_number, transmittance_loss,
                                                         ksi_ch_alice, eta, vel, beta)
        else:
            skr =0



        # if ksi_ch_alice_att1 > 0:
        #     skr_att = GaussianTrustedHeterodyneAsymptotic()._skr(2 * alice_photon_number, transmittance_loss,
        #                                                      ksi_ch_alice_att1, eta, vel_att, beta)
        # else:
        #     skr_att = 0
        #
        # P_R2 = 1.9724227361148505e-7*10
        # hv = 1.2821e-19
        # symbol_rate = 0.5e9
        # E_R = 2 * P_R2 / ((hv * symbol_rate))
        # # E_R=2000
        # eta = 0.652
        #
        # cov_data = np.cov(alice_IQ_symbols, bob_symbols)[0][1]
        # # compute <x,x>
        # auto_data = np.cov(alice_IQ_symbols, alice_IQ_symbols)[0][0]
        # t_data = (cov_data * np.conj(auto_data)) / (auto_data * np.conj(auto_data))
        # z_data = (bob_symbols - t_data * alice_IQ_symbols)
        # snr = 10 * np.log10((np.var(np.sqrt(2) * (bob_symbols - z_data))) / np.var(z_data))
        # ksi_ch_bob = ((transmittance * 2 * alice_photon_number / (10 ** (snr / 10))) - 1 - vel)
        # ksi_ch_alice = ((transmittance * 2 * alice_photon_number / (10 ** (snr / 10))) - 1 - vel) / (
        #             0.5 * transmittance)
        # ksi_ch_alice0 = (np.var(z_data) - vel - 1) / (t_data ** 2)
        # beta = 0.96
        # transmittance_loss = transmittance / eta
        #
        # CHI_det = (2 - eta + 2 * vel) / eta
        # CHI_trust2 = (2 * alice_photon_number / E_R) * CHI_det
        #
        # CHI_line = 1 / transmittance_loss - 1 + ksi_ch_alice
        # ksi_ch_alice_att2 = (CHI_line - (
        #             2 * alice_photon_number / E_R) * CHI_det / transmittance_loss) + 1 - 1 / transmittance_loss
        # vel_att = (((((2 * alice_photon_number / E_R) + 1) * CHI_det) * eta) + eta - 2) / 2
        # ksi_ch_alice_att2 = ((transmittance * 2 * alice_photon_number / (10 ** (snr / 10))) - 1 - vel_att) / (
        #             0.5 * transmittance)
        #
        #
        # if ksi_ch_alice_att1 > 0:
        #     skr_att2 = GaussianTrustedHeterodyneAsymptotic()._skr(2 * alice_photon_number, transmittance_loss,
        #                                                          ksi_ch_alice_att1, eta, vel_att, beta)
        # else:
        #     skr_att2 = 0
        # return snr,eta,vel,transmittance_loss, ksi_ch_alice, skr
        return snr,eta,vel,transmittance_loss, ksi_ch_alice, skr
    def estimate_shot(
        alice_symbols: np.ndarray,
        bob_symbols: np.ndarray,
        alice_photon_number: float,
        electronic_symbols: np.ndarray,
        electronic_shot_symbols: np.ndarray,
    ) -> Tuple[float, float, float]:
        """
        Estimate the transmittance, excess noise and electronic noise by
        using the covariance method.

        Args:
            alice_symbols (np.ndarray): symbols sent by Alice.
            bob_symbols (np.ndarray): symbols received by Bob, after DSP.
            alice_photon_number (float): average number of photon at Alice's output.
            electronic_symbols (np.ndarray): electronic noise data after equivalent DSP.
            electronic_shot_symbols (np.ndarray): electronic and shot noise data, after equivalent DSP.

        Returns:
            Tuple[float, float, float]: tuple containing the transmittance, the excess noise at Bob side and the electronic noise.
        """

        electronic_symbols = complex_to_real(electronic_symbols)
        electronic_shot_symbols = complex_to_real(electronic_shot_symbols)
        x_a = np.sqrt(2*alice_photon_number/np.var(np.real(alice_symbols)))*np.real(alice_symbols)
        p_a = np.sqrt(2*alice_photon_number/np.var(np.imag(alice_symbols)))*np.imag(alice_symbols)

        alice_symbols = complex_to_real(alice_symbols)
        aa=np.var(alice_symbols)
        bb = np.sum(np.imag(bob_symbols) ** 2)
        # x_b = np.real(downsample_data)
        # p_b = np.imag(downsample_data)
        # pho = np.mean(x_b * p_b)
        # P_x = np.mean(x_b ** 2)
        # P_p = np.mean(p_b ** 2)
        # p_b0 = p_b - x_b * pho / P_x
        # downsample_data = x_b + 1j * p_b0
        bob_symbols0=bob_symbols
        bob_symbols = complex_to_real(bob_symbols)
        bb =np.var(bob_symbols)

        conversion_factor = np.sqrt(
            alice_photon_number / np.mean(np.abs(alice_symbols) ** 2)
        )
        aa=np.var(electronic_symbols)
        shot = np.var(electronic_shot_symbols) -np.var(electronic_symbols)
        vel = np.var(electronic_symbols) / shot
        aa1 = np.sum(np.abs(bob_symbols))
        bob_symbols = bob_symbols / np.sqrt(shot)
        aa0=np.sum(np.abs(bob_symbols))
        factor = np.cov([alice_symbols, bob_symbols])[0][1].real / np.var(alice_symbols)
        transmittance = factor ** 2 / conversion_factor ** 2
        # excess_noise_bob = 2*np.var(factor * alice_symbols - bob_symbols) -1- 1 - vel
        x_bob = np.real(bob_symbols0)/  np.sqrt(shot)
        p_bob = np.imag(bob_symbols0)/ np.sqrt(shot)
        ###2024.10.18 fl
        alice_IQ_symbols=np.sqrt(2*alice_photon_number/np.var(alice_symbols))*alice_symbols
        Cov_B0_xB = np.cov(alice_IQ_symbols, bob_symbols)[0][1]
        Cov_B0_B = np.sqrt(2)*np.cov(alice_IQ_symbols, bob_symbols)[0][1]
        V_B0 = np.var(alice_IQ_symbols)
        V_B = np.var(bob_symbols)
        T_tot = 2*(Cov_B0_xB/V_B0)**2
        # T_tot = T_ch * eta_d
        ksi_tot = V_B - (T_tot/2)*V_B0
        ksi_ch_aliceB=(ksi_tot-1-vel)/(0.5*T_tot)
        ksi_ch_BobB=ksi_tot-1-vel
        # ksi_tot = ksi_ch + vel + 1
        # plt.figure()
        # plt.hist(x_bob, bins=1000, density=True, alpha=0.6)
        # # plt.plot(x, pdf, '-k', label='receiver data')
        # plt.title('receiver data')
        # plt.legend()
        # plt.show()
        #
        # plt.figure()
        # plt.hist(x_a, bins=1000, density=True, alpha=0.6)
        # # plt.plot(x, pdf, '-k', label='receiver data')
        # plt.title('send data')
        # plt.legend()
        # plt.show()
        # plt.figure()
        # plt.scatter(x_a,x_bob)
        # plt.title('x')
        # plt.xlabel('x_Alice')
        # plt.ylabel('x_Bob')
        # plt.xlim(-10,10)
        # plt.ylim(-10,10)
        # plt.show()
        # plt.figure()
        # plt.scatter(p_a, p_bob)
        # # plt.title('Histogram')
        # plt.xlabel('p_Alice')
        # plt.ylabel('p_Bob')
        # plt.title('p')
        # plt.xlim(-10, 10)
        # plt.ylim(-10, 10)
        # plt.show()
        # P_R=1.9724227361148505e-7
        # hv = 1.2821e-19
        # symbol_rate =0.5e9
        # E_R=2*P_R /((hv * symbol_rate))
        # E_R=2000
        eta = 1
        # eta =0.1677
        # eta = 0.63471


        cov_data = np.cov(alice_IQ_symbols, bob_symbols)[0][1]
        # compute <x,x>
        auto_data = np.cov(alice_IQ_symbols, alice_IQ_symbols)[0][0]
        t_data = (cov_data * np.conj(auto_data)) / (auto_data * np.conj(auto_data))
        z_data = (bob_symbols - t_data * alice_IQ_symbols)
        snr = 10 * np.log10((np.var(np.sqrt(2)*(bob_symbols- z_data))) / np.var(z_data))
        # transmittance=0.9*eta
        ksi_ch_bob=((transmittance * 2 * alice_photon_number / (10 ** (snr / 10))) -1-vel)
        ksi_ch_alice = ((transmittance * 2 * alice_photon_number / (10 ** (snr / 10))) -1-vel)/(0.5*transmittance)
        ksi_ch_alice0=(np.var(z_data)-vel-1)/(t_data**2)
        beta = 0.96
        transmittance_loss = transmittance / eta
        # line_loss=transmittance_loss/1.078

        # CHI_det=(2-eta+2*vel)/eta
        # CHI_trust = (2 *alice_photon_number / E_R) * CHI_det
        #
        # CHI_line=1/transmittance_loss-1+ksi_ch_alice
        # ksi_ch_alice_att0=(CHI_line-(2 * alice_photon_number / E_R)*CHI_det/transmittance_loss)+1-1/transmittance_loss
        # vel_att=(((((2 * alice_photon_number / E_R)+1)*CHI_det)*eta)+eta-2)/2
        # ksi_ch_alice_att1=((transmittance * 2 * alice_photon_number / (10 ** (snr / 10))) -1-vel_att)/(0.5*transmittance)
        #

        # if ksi_ch_alice>0 and transmittance_loss<1:
        #     skr = GaussianTrustedHeterodyneAsymptotic()._skr(2 * alice_photon_number, transmittance_loss,
        #                                                  ksi_ch_alice, eta, vel, beta)
        # else:
        #     skr =0



        # if ksi_ch_alice_att1 > 0:
        #     skr_att = GaussianTrustedHeterodyneAsymptotic()._skr(2 * alice_photon_number, transmittance_loss,
        #                                                      ksi_ch_alice_att1, eta, vel_att, beta)
        # else:
        #     skr_att = 0
        #
        # P_R2 = 1.9724227361148505e-7*10
        # hv = 1.2821e-19
        # symbol_rate = 0.5e9
        # E_R = 2 * P_R2 / ((hv * symbol_rate))
        # # E_R=2000
        # eta = 0.652
        #
        # cov_data = np.cov(alice_IQ_symbols, bob_symbols)[0][1]
        # # compute <x,x>
        # auto_data = np.cov(alice_IQ_symbols, alice_IQ_symbols)[0][0]
        # t_data = (cov_data * np.conj(auto_data)) / (auto_data * np.conj(auto_data))
        # z_data = (bob_symbols - t_data * alice_IQ_symbols)
        # snr = 10 * np.log10((np.var(np.sqrt(2) * (bob_symbols - z_data))) / np.var(z_data))
        # ksi_ch_bob = ((transmittance * 2 * alice_photon_number / (10 ** (snr / 10))) - 1 - vel)
        # ksi_ch_alice = ((transmittance * 2 * alice_photon_number / (10 ** (snr / 10))) - 1 - vel) / (
        #             0.5 * transmittance)
        # ksi_ch_alice0 = (np.var(z_data) - vel - 1) / (t_data ** 2)
        # beta = 0.96
        # transmittance_loss = transmittance / eta
        #
        # CHI_det = (2 - eta + 2 * vel) / eta
        # CHI_trust2 = (2 * alice_photon_number / E_R) * CHI_det
        #
        # CHI_line = 1 / transmittance_loss - 1 + ksi_ch_alice
        # ksi_ch_alice_att2 = (CHI_line - (
        #             2 * alice_photon_number / E_R) * CHI_det / transmittance_loss) + 1 - 1 / transmittance_loss
        # vel_att = (((((2 * alice_photon_number / E_R) + 1) * CHI_det) * eta) + eta - 2) / 2
        # ksi_ch_alice_att2 = ((transmittance * 2 * alice_photon_number / (10 ** (snr / 10))) - 1 - vel_att) / (
        #             0.5 * transmittance)
        #
        #
        # if ksi_ch_alice_att1 > 0:
        #     skr_att2 = GaussianTrustedHeterodyneAsymptotic()._skr(2 * alice_photon_number, transmittance_loss,
        #                                                          ksi_ch_alice_att1, eta, vel_att, beta)
        # else:
        #     skr_att2 = 0
        # return snr,eta,vel,transmittance_loss, ksi_ch_alice, skr
        return snr,eta,vel,transmittance_loss, ksi_ch_alice,ksi_ch_alice
    def channel_estimate(
        alice_symbols0,
        alice_symbols: np.ndarray,
        bob_symbols: np.ndarray,
    ) -> Tuple[float, float, float]:
        """
        Estimate the transmittance, excess noise and electronic noise by
        using the covariance method.

        Args:
            alice_symbols (np.ndarray): symbols sent by Alice.
            bob_symbols (np.ndarray): symbols received by Bob, after DSP.
            alice_photon_number (float): average number of photon at Alice's output.
            electronic_symbols (np.ndarray): electronic noise data after equivalent DSP.
            electronic_shot_symbols (np.ndarray): electronic and shot noise data, after equivalent DSP.

        Returns:
            Tuple[float, float, float]: tuple containing the transmittance, the excess noise at Bob side and the electronic noise.
        """
        vel=0.117
        eta=0.436
        alice_photon_number=np.var(alice_symbols)/2
        # conversion_factor = np.sqrt(
        #     alice_photon_number / np.mean(np.abs(alice_symbols) ** 2)
        # )
        factor0 = np.cov([alice_symbols0, alice_symbols])[0][1].real / np.var(alice_symbols0)
        factor1 = np.cov([alice_symbols0, bob_symbols])[0][1].real / np.var(alice_symbols0)
        factor = factor1 /factor0
        transmittance = factor ** 2
        ###2024.10.18 fl
        alice_IQ_symbols=alice_symbols
        # Cov_B0_xB = np.cov(alice_IQ_symbols, bob_symbols)[0][1]
        # Cov_B0_B = np.sqrt(2)*np.cov(alice_IQ_symbols, bob_symbols)[0][1]
        V_B0 = np.var(alice_IQ_symbols)
        V_B = np.var(bob_symbols)
        # T_tot = (Cov_B0_xB/V_B0)**2
        # T_tot = T_ch * eta_d
        ksi_tot = V_B - (transmittance)*V_B0
        ksi_ch_aliceB=(ksi_tot-(1-transmittance)*(vel+1))/(transmittance*eta/2)
        ksi_ch_BobB=ksi_tot

        cov_data = np.cov(alice_IQ_symbols, bob_symbols)[0][1]
        # compute <x,x>
        auto_data = np.cov(alice_IQ_symbols, alice_IQ_symbols)[0][0]
        t_data = (cov_data * np.conj(auto_data)) / (auto_data * np.conj(auto_data))
        z_data = (bob_symbols - t_data * alice_IQ_symbols)
        snr = 10 * np.log10((np.var((bob_symbols- z_data))) / np.var(z_data))
        ksi_ch_bob=((transmittance * 2 * alice_photon_number / (10 ** (snr / 10))) -1-vel)
        ksi_ch_alice = ((transmittance * 2 * alice_photon_number / (10 ** (snr / 10))) -1-vel)/(transmittance)
        ksi_ch_alice0=(np.var(z_data)-vel-1)/(t_data**2)
        beta = 0.96
        transmittance_loss = transmittance / eta


        if ksi_ch_alice>0 :
            skr = GaussianTrustedHeterodyneAsymptotic()._skr(2 * alice_photon_number, transmittance_loss,
                                                         ksi_ch_alice, eta, vel, beta)
        else:
            skr =0

        return alice_photon_number,snr,transmittance_loss, ksi_ch_alice, skr
    def estimate_noshot(
        alice_symbols: np.ndarray,
        bob_symbols: np.ndarray,
        alice_photon_number: float,
            vel:float,
    ) -> Tuple[float, float, float]:
        """
        Estimate the transmittance, excess noise and electronic noise by
        using the covariance method.

        Args:
            alice_symbols (np.ndarray): symbols sent by Alice.
            bob_symbols (np.ndarray): symbols received by Bob, after DSP.
            alice_photon_number (float): average number of photon at Alice's output.
            electronic_symbols (np.ndarray): electronic noise data after equivalent DSP.
            electronic_shot_symbols (np.ndarray): electronic and shot noise data, after equivalent DSP.

        Returns:
            Tuple[float, float, float]: tuple containing the transmittance, the excess noise at Bob side and the electronic noise.
        """
        # alice_photon_number=4

        alice_symbols = complex_to_real(alice_symbols)

        # downsample_data = x_b + 1j * p_b0
        bob_symbols0=bob_symbols
        bob_symbols = complex_to_real(bob_symbols)

        conversion_factor = np.sqrt(
            alice_photon_number / np.mean(np.abs(alice_symbols) ** 2)
        )

        factor = np.cov([alice_symbols, bob_symbols])[0][1].real / np.var(alice_symbols)
        transmittance = factor ** 2 / conversion_factor ** 2
        # excess_noise_bob = 2*np.var(factor * alice_symbols - bob_symbols) -1- 1 - vel
        ###2024.10.18 fl
        alice_IQ_symbols=np.sqrt(2*alice_photon_number/np.var(alice_symbols))*alice_symbols
        Cov_B0_xB = np.cov(alice_IQ_symbols, bob_symbols)[0][1]
        Cov_B0_B = np.sqrt(2)*np.cov(alice_IQ_symbols, bob_symbols)[0][1]
        V_B0 = np.var(alice_IQ_symbols)
        V_B = np.var(bob_symbols)
        T_tot = 2*(Cov_B0_xB/V_B0)**2
        # T_tot = T_ch * eta_d
        ksi_tot = V_B - (T_tot/2)*V_B0
        ksi_ch_aliceB=(ksi_tot-1-vel)/(0.5*T_tot)
        ksi_ch_BobB=ksi_tot-1-vel

        eta = 0.44



        cov_data = np.cov(alice_IQ_symbols, bob_symbols)[0][1]
        # compute <x,x>
        auto_data = np.cov(alice_IQ_symbols, alice_IQ_symbols)[0][0]
        t_data = (cov_data * np.conj(auto_data)) / (auto_data * np.conj(auto_data))
        z_data = (bob_symbols - t_data * alice_IQ_symbols)
        snr = 10 * np.log10((np.var(np.sqrt(2)*(bob_symbols- z_data))) / np.var(z_data))
        # transmittance=0.9*eta
        ksi_ch_bob=((transmittance * 2 * alice_photon_number / (10 ** (snr / 10))) -1-vel)
        ksi_ch_alice = ((transmittance * 2 * alice_photon_number / (10 ** (snr / 10))) -1-vel)/(0.5*transmittance)
        ksi_ch_alice0=(np.var(z_data)-vel-1)/(t_data**2)
        beta = 0.96
        transmittance_loss = transmittance / eta

        if ksi_ch_alice>0 and transmittance_loss<1:
            skr = GaussianTrustedHeterodyneAsymptotic()._skr(2 * alice_photon_number, transmittance_loss,
                                                         ksi_ch_alice, eta, vel, beta)
        else:
            skr =0



        return snr,eta,vel,transmittance_loss, ksi_ch_alice, skr
    def data_estimate(
            alice_symbols: np.ndarray,
            bob_symbols: np.ndarray,
            alice_photon_number: float,
            electronic_symbols: np.ndarray,
            electronic_shot_symbols: np.ndarray,
    ) -> Tuple[float, float, float]:
        """
        Estimate the transmittance, excess noise and electronic noise by
        using the covariance method.

        Args:
            alice_symbols (np.ndarray): symbols sent by Alice.
            bob_symbols (np.ndarray): symbols received by Bob, after DSP.
            alice_photon_number (float): average number of photon at Alice's output.
            electronic_symbols (np.ndarray): electronic noise data after equivalent DSP.
            electronic_shot_symbols (np.ndarray): electronic and shot noise data, after equivalent DSP.

        Returns:
            Tuple[float, float, float]: tuple containing the transmittance, the excess noise at Bob side and the electronic noise.
        """

        electronic_symbols = complex_to_real(electronic_symbols)
        electronic_shot_symbols = complex_to_real(electronic_shot_symbols)
        x_a = np.sqrt(2 * alice_photon_number / np.var(np.real(alice_symbols))) * np.real(alice_symbols)
        p_a = np.sqrt(2 * alice_photon_number / np.var(np.imag(alice_symbols))) * np.imag(alice_symbols)

        alice_symbols = complex_to_real(alice_symbols)

        bob_symbols0 = bob_symbols
        bob_symbols = complex_to_real(bob_symbols)

        conversion_factor = np.sqrt(
            alice_photon_number / np.mean(np.abs(alice_symbols) ** 2)
        )
        aa = np.var(electronic_symbols)
        shot = np.var(electronic_shot_symbols) - np.var(electronic_symbols)
        vel = np.var(electronic_symbols) / shot
        bob_symbols = bob_symbols / np.sqrt(shot)
        factor = np.cov([alice_symbols, bob_symbols])[0][1].real / np.var(alice_symbols)
        transmittance = factor ** 2 / conversion_factor ** 2
        return alice_symbols,bob_symbols