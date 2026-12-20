"""Native Godard copy with original FFT phase correction and cubic spline rate correction.

Copied from qosst_bob/dsp/godard.py on 2026-10-17. The native detector,
detector AGC, lock tests, phase loop and second-order loop gains below are
retained. TR_godard_streaming changes only how valid frequency increments
are committed and held; it performs no diagnostic writes in the project root.
This is an experimental implementation, not an already validated replacement.
"""

import os

import matplotlib.pyplot as plt
import numpy as np
from numpy import zeros
from numpy.fft import fft
from scipy.cluster.hierarchy import average


class TR_godard:
    def __init__(
            self,
            fftsize: int,
            sps: int
    ) -> None:
        self.fftsize = fftsize
        self.sps = sps

        self.busWidth = 1
        self.clk_pre_frm = 25
        self.tr_en = 1
        self.tr_2nd_en = 1

        # godard相关
        self.ted_bin_size = 8 * int(fftsize / 512)  # 8
        ted_win = np.arange(-self.ted_bin_size, self.ted_bin_size + 1)
        self.frqShiftTx_Q = int(1e9 / 5e9 * self.fftsize)
        self.usb_idx = int(np.round(self.fftsize / self.sps / 2)) + ted_win + self.frqShiftTx_Q
        self.lsb_idx = (self.fftsize - int(
            np.round(self.fftsize / self.sps / 2)) + ted_win + self.frqShiftTx_Q) % self.fftsize
        # 没有频偏时
        # self.usb_idx = int(np.round(self.fftsize / self.sps / 2)) + ted_win
        # self.lsb_idx = self.fftsize - int(np.round(self.fftsize / self.sps / 2)) + ted_win

        # AGC 相关
        self.ted_agc_en = 1
        self.ted_agc_gain = np.ones(1, dtype=float)
        self.ted_agc_state = np.zeros(1, dtype=int)
        self.ted_agc_hold = np.zeros(1, dtype=int)
        self.ted_agc_target = 600/3   # 3
        self.ted_agc_mu = 1e-5
        self.ted_pd_acc = np.zeros(1, dtype=float)
        self.ted_agc_cnt = np.zeros(1, dtype=int)
        self.ted_agc_avgsize = 2 ** 7  # 2**7 2**6 2**5

        # pd相关
        self.ted_avg_mode = 1
        # self.ted_avg_mode = 0
        if self.ted_avg_mode == 0:
            self.ted_avg_size = 2 ** 4 #4
        else:
            self.ted_avg_size = 1

        self.ted_real_buf = np.zeros(32, dtype=float)
        self.ted_imag_buf = np.zeros(32, dtype=float)
        #
        self.ted_agc_gain_buf = np.ones(5, dtype=float)
        self.ted_avg_cnt = np.zeros(1, dtype=float)
        self.ted_imag_avg = np.zeros(1, dtype=float)
        self.ted_real_avg = np.zeros(1, dtype=float)
        self.ted_delay = 1
        self.ted_imag_dly = np.zeros(self.ted_delay, dtype=float)
        self.ted_real_dly = np.zeros(self.ted_delay, dtype=float)
        self.ted_vld_dly = np.zeros(self.ted_delay, dtype=float)

        # phi loop lock detect
        self.phi_loop_en = np.zeros(1, dtype=int) # 只用锁相环置1，用锁频换需要置0
        self.ted_real_acc = np.zeros(1, dtype=float)
        self.ted_imag_acc = np.zeros(1, dtype=float)
        self.ted_lck_avgcnt = np.zeros(1, dtype=int)
        self.ted_lck_avgsize = 2 ** 4

        self.ted_lck_ind = np.zeros(1, dtype=int)
        self.ted_lck_ind_latch = np.zeros(1, dtype=int)
        self.ted_lck_buf = np.zeros(2, dtype=int)
        self.ted_lck_mode = 1
        self.ted_lck_cnt = np.zeros(1, dtype=int)
        self.ted_unlck_cnt = np.zeros(1, dtype=int)
        self.ted_lck_wincnt = np.zeros(1, dtype=int)
        self.ted_unlck_wincnt = np.zeros(1, dtype=int)

        # phi loop filter
        self.phi_loop_cfg = 0
        self.dlyui_en = np.zeros(1, dtype=int)
        self.phi_loop_en = np.zeros(1, dtype=int)  # 初始关闭，imag 环锁定后由 tr_imag_2nd_loop 置 1
        self.phi_kp_n = 4e-6  # -6
        self.phi_ki_n = 0
        self.phi_kp_w = self.phi_kp_n * 2
        self.phi_ki_w = 0
        self.dlyui_kp = 0.0402
        self.dlyui_ki = 0
        self.phi_i = np.zeros(1, dtype=float)
        self.ted_err_th = 2 ** 13 - 2 ** -3

        self.ted_lck_win = 2 ** 5 * self.ted_lck_avgsize  # 5
        self.ted_unlck_win = 2 ** 5 * self.ted_lck_avgsize  # 5

        self.ted_real_lck_th = 500 / 3
        self.ted_real_unlck_th = 250 / 3
        self.ted_imag_lck_th = 200 / 3
        self.ted_imag_unlck_th = 500 / 3

        self.ted_lck_th = int(np.ceil(2 ** 5 * 1))  # 5
        self.ted_unlck_th = int(np.ceil(2 ** 5 * 0.5))  # 5

        # fd tr control
        self.fd_tr_en = 1
        self.tr_phi_acc = np.zeros(1, dtype=float)
        self.bufsft_dth = -self.fftsize // 2
        self.bufsft_uth = self.fftsize // 2
        self.tr_bufsft = np.zeros(1, dtype=int)
        self.tr_tao = np.zeros(1, dtype=float)
        self.tr_delay = 1
        self.tr_dly_tao = np.zeros(self.tr_delay, dtype=float)
        self.tr_dly_bufsft = np.zeros(self.tr_delay, dtype=int)
        self.tr_dly_vld = np.zeros(self.tr_delay, dtype=int)
        self.tr_frm_shift = np.zeros(1, dtype=int)
        self.tr_tao_out = np.zeros(1, dtype=float)
        self.tr_bufset_out = np.zeros(1, dtype=int)

        # fre loop filter
        self.freq_loop_en = 1
        self.freq_loop_mode = zeros(1, dtype=int)
        self.freq_loop_cfg = 0
        self.loop_step_max = 2 ** 26 - 1
        self.freq_loop_acc = zeros(1, dtype=float)
        self.freq_out_acc = zeros(1, dtype=float)
        self.freq_avg_cnt = zeros(1, dtype=int)
        self.freq_avg_out = zeros(1, dtype=float)
        self.fd_freq_avg_size = 2 ** 0
        self.td_freq_avg_size = 2 ** 0
        self.freq_avg_size = 2 ** 0
        self.imag_loop_dly = 1
        self.fbrt_loop_dly = 1
        self.dlyui_loop_dly = 1
        self.freq_out_dly = zeros(1, dtype=float)  # zeros((1, 1), dtype=float)
        self.delta_freq =0.0  #zeros(1, dtype=float)
        self.freq_loop_kvco = 4e-9 #9
        self.fsys_clk = 0.5e9 / self.busWidth
        self.fupd_imag = self.fsys_clk / self.ted_avg_size
        self.fupd_phi = self.fupd_imag
        self.fupd_dlyui = self.fsys_clk / self.clk_pre_frm

        self.f3db_imag_2nd = 3.7e3
        self.f3db_phi_2nd = 1e3 # 1e3
        self.f3db_dlyui_2nd = 5 * 1e2

        # imag 2nd loop filter
        self.real_sign = zeros(1, dtype=int)
        self.real_sign_dly = zeros(1, dtype=int)
        self.imag_vld_latch = zeros(1, dtype=int)
        self.imag_diff = zeros(1, dtype=float)
        self.imag_diff_dly = zeros(1, dtype=float)
        self.sign_chg = zeros(1, dtype=int)
        self.imag_hold_th = self.ted_agc_target
        self.imag_kp = ((2 * np.pi * self.f3db_imag_2nd) / (
                2 * np.pi * self.ted_agc_target * 5e9 * self.freq_loop_kvco))
        self.imag_ki = ((2 * np.pi * self.f3db_imag_2nd) ** 2 / (
                2 * np.pi * 64 * self.ted_agc_target * 5e9 * self.fupd_imag * self.freq_loop_kvco))
        self.imag_target = 0
        self.imag_diff_vld_latch = zeros(1, dtype=int)
        self.imag_diff_acc = zeros(1, dtype=float)
        self.imag_diff_cnt = zeros(1, dtype=float)
        self.imag_diff_avgsize = 2 ** 4
        self.imag_diff_avg = zeros(1, dtype=float)

        self.imag_2nd_lck_latch = zeros(1, dtype=int)
        self.imag_2nd_lck = zeros(1, dtype=int)
        self.imag_lck_cnt = zeros(1, dtype=int)
        self.imag_lck_th = (self.ted_agc_target / 5)
        self.imag_lck_wincnt = zeros(1, dtype=int)
        self.imag_lck_winsize = 2 ** 7 * self.imag_diff_avgsize * self.ted_avg_size
        self.imag_lck_winth = 2 ** 7

        self.imag_unlck_cnt = zeros(1, dtype=int)
        self.imag_unlck_th = (self.ted_agc_target / 4)
        self.imag_unlck_wincnt = zeros(1, dtype=int)
        self.imag_unlck_winsize = 2 ** 8 * self.imag_diff_avgsize * self.ted_avg_size
        self.imag_unlck_winth = 2 ** 8

        # phi 2nd loop filter
        self.phi_2nd_ki_w = 3 * ((2 * np.pi * self.f3db_phi_2nd) ** 2 / (
                5 * 5e9 * 2 * self.fupd_phi * self.freq_loop_kvco))
        self.phi_2nd_kp_w = 3 * (2 * np.pi * self.f3db_phi_2nd) / (
                5e9 * 2 * self.freq_loop_kvco) # 3
        self.phi_2nd_ki_n = 3 * ((2 * np.pi * self.f3db_phi_2nd) ** 2 / (
                35 * 5e9 * 2 * self.fupd_phi * self.freq_loop_kvco))
        self.phi_2nd_kp_n = 6 * (2 * np.pi * self.f3db_phi_2nd) / (
                5e9 * 2 * self.freq_loop_kvco)   # 6
        self.phi_err = zeros(1, dtype=float)
        self.phi_err_dly = zeros(1, dtype=int)
        self.phi_tao_target = 0
        self.phi_bufsft_target = 0
        self.tao_vld_latch = zeros(1, dtype=int)
        self.phi_diff = zeros(1, dtype=float)
        self.phi_hold_th = 0.1

        # dlyui 2nd loop filter
        self.dlyui_vld_latch = zeros(1, dtype=int)
        self.dlyui_diff = zeros(1, dtype=float)
        self.dlyui_val_dly = zeros(1, dtype=float)
        self.dlyui_hold_th = 1
        self.dlyui_target = 0
        self.dlyui_ki = (2 * np.pi * self.f3db_dlyui_2nd) ** 2 / (
                5 * 5e9 * 2 * self.fupd_dlyui * self.freq_loop_kvco)
        self.dlyui_kp = (2 * np.pi * self.f3db_dlyui_2nd) / (5e9 * self.freq_loop_kvco)

        #
        self.ii = 0
        self.freq_loop_acc0 = 0
        self.freq_need_lock = False  # 小频偏标记，模式1丢弃时置True，模式2据此等PLL锁定
        self.loop_out_max = 0
        self.imag_flag = 0
        self.imag_out = 0
        self.clk_print = 0
        self.clk_num_print = 600.0

    def tr_imag_2nd_loop(self, ted_imag, imag_vld, ted_real, real_sign):
        loop_out = 0
        imag_diff_avg_vld = 0

        if imag_vld == 1:
            if real_sign >= 0:
                self.real_sign = 1
            else:
                # self.real_sign= 1
                self.real_sign= -1

            if self.imag_vld_latch == 1:
                self.imag_diff = ted_imag * self.real_sign - self.imag_diff_dly
                if self.real_sign * self.real_sign_dly == 1:
                    self.sign_chg = 0
                else:
                    self.sign_chg = 1
                if (np.abs(self.imag_diff) >= self.imag_hold_th) and (self.sign_chg == 1):
                    self.imag_diff = 0

        imag_diff_vld = imag_vld * self.imag_vld_latch
        imag_diff = self.imag_diff

        if imag_vld == 1:
            self.imag_vld_latch = 1
            self.imag_diff_dly = ted_imag * real_sign
            self.real_sign_dly = real_sign

        loop_vld = imag_diff_vld

        if imag_diff_vld == 1:
            loop_out = self.imag_ki / 3 * (ted_imag - self.imag_target) + self.imag_kp / 3 * imag_diff

        if imag_diff_vld == 1:
            self.imag_diff_vld_latch = 1
            self.imag_diff_acc += imag_diff
            self.imag_diff_cnt += 1
            if self.imag_diff_cnt == self.imag_diff_avgsize:
                self.imag_diff_avg = self.imag_diff_acc / self.imag_diff_avgsize
                self.imag_diff_acc = 0
                self.imag_diff_cnt = 0
                imag_diff_avg_vld = 1

        if self.imag_diff_vld_latch == 1:
            if self.imag_2nd_lck_latch == 0:
                if (imag_diff_avg_vld == 1) and (np.abs(self.imag_diff_avg) <= self.imag_lck_th):
                    self.imag_lck_cnt += 1

                if self.imag_lck_wincnt == (self.imag_lck_winsize - 1):
                    if self.imag_lck_cnt >= self.imag_lck_winth:
                        self.imag_2nd_lck = 1
                        self.imag_unlck_wincnt = 0
                        print(f'\n--TR imag_2nd_loop locked')
                        self.imag_flag = 1
                        self.imag_out = 1
                        self.phi_loop_en = 1
                    self.imag_lck_cnt = 0

                self.imag_lck_wincnt = np.mod(self.imag_lck_wincnt + 1, self.imag_lck_winsize)

            else:
                if (imag_diff_avg_vld == 1) and (np.abs(self.imag_diff_avg) >= self.imag_lck_th):
                    self.imag_unlck_cnt += 1

                if self.imag_unlck_wincnt == (self.imag_unlck_winsize - 1):
                    if self.imag_unlck_cnt >= self.imag_lck_winth:
                        self.imag_2nd_lck = 0
                        self.imag_unlck_wincnt = 0
                        print(f'\n TR imag_2nd_loop loss locked')
                    self.imag_unlck_cnt = 0

                self.imag_unlck_wincnt = np.mod(self.imag_unlck_wincnt + 1, self.imag_unlck_winsize)

        if self.imag_2nd_lck == 1:
            self.imag_2nd_lck_latch = 1
        else:
            self.imag_2nd_lck_latch = 0
            if np.mod(self.clk_print, self.clk_num_print) == 0:
                print(f'\r--TR-current clock freq offset estimation {self.delta_freq * 1e6:02.3f}ppm', end='')

        return loop_vld, loop_out

    def tr_phi_2nd_loop(self, tr_tao, tr_bufsft, tao_vld):
        loop_out = 0

        if self.ted_lck_ind_latch == 1:
            ki = self.phi_2nd_ki_n
            kp = self.phi_2nd_kp_n
        else:
            ki = self.phi_2nd_ki_w
            kp = self.phi_2nd_kp_w

        if tao_vld == 1:
            self.phi_err = (tr_tao - self.phi_tao_target) + (tr_bufsft - self.phi_bufsft_target)
            if self.tao_vld_latch == 1:
                self.phi_diff = self.phi_err - self.phi_err_dly
                if abs(self.phi_diff) >= self.phi_hold_th:
                    self.phi_diff = 0
                loop_out = ki / 200 * self.phi_err + kp / 10 * self.phi_diff
                # loop_out = ki / 200 * self.phi_err + kp / 10 * self.phi_diff
                self.loop_out_max = max(self.loop_out_max, ki * self.phi_diff)

        loop_vld = tao_vld * self.tao_vld_latch

        if tao_vld == 1:
            self.tao_vld_latch = 1
            self.phi_err_dly = self.phi_err

        return loop_vld, loop_out

    def tr_dlyui_2nd_loop(self, dlyui_val, dlyui_vld):
        loop_out = 0
        if (dlyui_vld == 1) and (self.dlyui_vld_latch == 1):
            self.dlyui_diff = dlyui_val - self.dlyui_val_dly
            if np.abs(self.dlyui_diff) >= self.dlyui_hold_th:
                self.dlyui_diff = 0

            loop_out = self.dlyui_ki * (dlyui_val - self.dlyui_target) + self.dlyui_kp * self.dlyui_diff

        loop_vld = dlyui_vld * self.dlyui_vld_latch

        if dlyui_vld == 1:
            self.dlyui_vld_latch = 1
            self.dlyui_val_dly= dlyui_val

        return loop_vld, loop_out

    def freq_loop_filter(self, ted_imag, imag_vld, ted_real, ted_real_sign, tr_tao, tr_bufsft, tao_vld, dlyui_val,
                         dlyui_vld):

        if self.imag_2nd_lck_latch == 0:
            self.freq_loop_mode = 1
        elif self.freq_loop_cfg == 0:
            self.freq_loop_mode = 2
        elif (self.freq_loop_cfg == 1) and (self.dlyui_en == 1):
            self.freq_loop_mode = 3
        else:
            self.freq_loop_mode = 2

        if self.freq_loop_en == 1:
            if self.freq_loop_mode == 1:
                loop_vld, loop_out = self.tr_imag_2nd_loop(ted_imag, imag_vld, ted_real, ted_real_sign)
            elif self.freq_loop_mode == 2:
                loop_vld, loop_out = self.tr_phi_2nd_loop(tr_tao, tr_bufsft, tao_vld)
                loop_out *= 0.1
                if self.freq_need_lock and self.ted_lck_ind_latch == 0:
                    loop_vld = 0
            else:
                loop_vld, loop_out = self.tr_dlyui_2nd_loop(dlyui_val, dlyui_vld)

        else:
            loop_vld = 0
            loop_out = 0

        if loop_out >= self.loop_step_max:
            loop_out = self.loop_step_max
        elif loop_out <= -self.loop_step_max:
            loop_out = -self.loop_step_max

        if loop_vld == 1:
            self.freq_loop_acc += loop_out

            if self.freq_avg_cnt == 0:
                if self.freq_loop_mode == 1 or self.freq_loop_mode == 2:
                    self.freq_avg_size = self.fd_freq_avg_size
                elif self.freq_loop_mode == 3:
                    self.freq_avg_size = self.td_freq_avg_size

            self.freq_avg_cnt += 1
            self.freq_out_acc += self.freq_loop_acc

            if self.freq_avg_cnt == self.freq_avg_size:
                self.freq_avg_out = self.freq_out_acc / self.freq_avg_size
                self.freq_out_acc = 0
                self.freq_avg_cnt = 0
        # 12000
        if (self.ii == 36000) and (self.imag_flag == 1):
            self.freq_out_dly[:] = np.hstack((self.freq_out_dly[1:], self.freq_avg_out))
            if self.freq_loop_mode == 1:
                dly = self.imag_loop_dly
            elif self.freq_loop_mode == 2:
                dly = self.fbrt_loop_dly
            else:
                dly = self.dlyui_loop_dly

            delta_freq_temp_1 = self.freq_out_dly[-dly] * self.freq_loop_kvco
            self.delta_freq = self.freq_loop_acc0 + delta_freq_temp_1
            self.freq_loop_acc0 += delta_freq_temp_1

            self.freq_loop_acc = 0
            print(f'\r--have recover {self.freq_loop_acc0 * 1e6:02.3f}ppm', end='')

            with open("delta_freq.txt", 'a', encoding='utf-8') as f1:
                f1.write(f'{self.freq_loop_acc0 * 1e6}\n')

            self.ii = 0

        elif (self.imag_out == 1) and (self.imag_flag == 1):
            self.freq_out_dly[:] = np.hstack((self.freq_out_dly[1:], self.freq_avg_out))
            if self.freq_loop_mode == 1:
                dly = self.imag_loop_dly
            elif self.freq_loop_mode == 2:
                dly = self.fbrt_loop_dly
            else:
                dly = self.dlyui_loop_dly

            delta_freq_temp_1 = self.freq_out_dly[-dly] * self.freq_loop_kvco
            self.delta_freq = self.freq_loop_acc0 + delta_freq_temp_1
            if abs(delta_freq_temp_1 * 1e6) >= 1.65:
                self.freq_loop_acc0 += delta_freq_temp_1
            else:
                self.freq_need_lock = True  # 标记：小频偏，模式2等PLL锁

            self.freq_loop_acc = 0
            print(f'\r--have recover {self.freq_loop_acc0 * 1e6:02.3f}ppm', end='')

            with open("delta_freq.txt", 'a', encoding='utf-8') as f1:
                f1.write(f'{self.freq_loop_acc0 * 1e6}\n')

            self.imag_out = 0

        else:
            self.delta_freq = 0

        if self.imag_flag == 1:
            self.ii = self.ii + 1

    def ted_lock_detect(self, ted_real, ted_imag):  # 1个用法
        ted_avg_vld = 0
        ted_lck_real = 0
        ted_lck_imag = 0j

        if self.phi_loop_en == 1:
            self.ted_real_acc += ted_real
            self.ted_imag_acc += np.abs(ted_imag)

            if self.ted_lck_avgcnt == (self.ted_lck_avgsize - 1):
                ted_lck_real = self.ted_real_acc / self.ted_lck_avgsize
                ted_lck_imag = self.ted_imag_acc / self.ted_lck_avgsize

                self.ted_real_acc = 0
                self.ted_imag_acc = 0
                ted_avg_vld = 1

            self.ted_lck_avgcnt = np.mod(self.ted_lck_avgcnt + 1, self.ted_lck_avgsize)

            if self.ted_lck_ind == 0:
                if ted_avg_vld == 1:
                    # 三种模式:
                    if self.ted_lck_mode == 0:
                        if ted_lck_real >= self.ted_real_lck_th:
                            self.ted_lck_cnt += 1
                    elif self.ted_lck_mode == 1:
                        if ted_lck_imag <= self.ted_imag_lck_th:
                            self.ted_lck_cnt += 1
                    elif self.ted_lck_mode == 2:
                        if (ted_lck_real >= self.ted_real_lck_th) and (ted_lck_imag <= self.ted_imag_lck_th):
                            self.ted_lck_cnt += 1

                if self.ted_lck_wincnt == (self.ted_lck_win - 1):
                    if self.ted_lck_cnt >= self.ted_lck_th:
                        self.ted_lck_ind = 1
                        print(f'\n--:TR-TEO locked')
                        self.ted_unlck_wincnt = 0
                    self.ted_lck_cnt = 0

                self.ted_lck_wincnt = np.mod(self.ted_lck_wincnt + 1, self.ted_lck_win)

            else:
                if ted_avg_vld == 1:
                    if self.ted_lck_mode == 0:
                        if ted_lck_real <= self.ted_real_unlck_th:
                            self.ted_unlck_cnt += 1
                    elif self.ted_lck_mode == 1:
                        if ted_lck_imag >= self.ted_imag_unlck_th:
                            self.ted_unlck_cnt += 1
                    elif self.ted_lck_mode == 2:
                        if (ted_lck_real <= self.ted_real_unlck_th) or (
                                ted_lck_imag >= self.ted_imag_unlck_th):
                            self.ted_unlck_cnt += 1

                if self.ted_unlck_wincnt == (self.ted_unlck_win - 1):
                    if self.ted_unlck_cnt >= self.ted_unlck_th:
                        self.ted_lck_ind = 0
                        self.ted_lck_wincnt = 0
                    self.ted_unlck_cnt = 0
                self.ted_unlck_wincnt = np.mod(self.ted_unlck_wincnt + 1, self.ted_unlck_win)

            if self.ted_lck_ind == 1:
                self.ted_lck_ind_latch = 1
            elif self.ted_lck_ind == 0:
                self.ted_lck_ind_latch = 0
            self.ted_lck_buf = np.hstack((self.ted_lck_buf[1], self.ted_lck_ind_latch))

    def tr_fd_ctrl(self, phi_out, phi_vld):  # 1个用法

        # ted error acc
        if phi_vld == 1:
            if self.fd_tr_en == 1:
                self.tr_phi_acc += phi_out

            # 判断是否刚刚进入锁定
            if (self.ted_lck_buf[0] == 0) and (self.ted_lck_buf[1] == 1):

                # self.tr_phi_acc = np.mod(self.tr_phi_acc, self.sps)
                self.tr_phi_acc = self.tr_phi_acc
                print('tr_tao=', self.tr_phi_acc, end="\n")

            self.tr_tao = self.tr_phi_acc

            self.tr_bufsft = 0
            if (self.tr_bufsft <= self.bufsft_dth) or (self.tr_bufsft >= self.bufsft_uth):
                self.tr_bufsft = np.mod(self.tr_bufsft, 10)

        tr_tao_vld = phi_vld * self.fd_tr_en

        # add delay
        self.tr_dly_tao = np.hstack((self.tr_dly_tao[1:], self.tr_tao))
        self.tr_dly_bufsft = np.hstack((self.tr_dly_bufsft[1:], self.tr_bufsft))
        self.tr_dly_vld = np.hstack((self.tr_dly_vld[1:], tr_tao_vld))
        tr_tao = self.tr_dly_tao[0]
        tr_bufsft = self.tr_dly_bufsft[0]
        tr_vld = self.tr_dly_vld[0]

        # tr_tao = self.tr_tao
        # tr_bufsft = self.tr_bufsft
        # tr_vld = tr_tao_vld

        self.tr_bufset_out = tr_bufsft
        self.tr_tao_out = tr_tao

        return tr_tao, tr_bufsft, tr_vld

    def ted_agc(self, ted_real, ted_imag, ted_vld):
        if (self.ted_agc_en == 1) and (ted_vld == 1):
            pd_abs = np.sqrt(ted_real ** 2 + ted_imag ** 2)
            self.ted_pd_acc += pd_abs

            # 当计数器达到窗口最大值时：
            if self.ted_agc_cnt == self.ted_agc_avgsize - 1:
                pd_avg = self.ted_pd_acc / self.ted_agc_avgsize
                self.ted_pd_acc = 0  # 重置累加器

                # 初始化阶段
                if self.ted_agc_state == 0:
                    self.ted_agc_gain = np.sqrt(self.ted_agc_target / (pd_avg))
                    self.ted_agc_state = 1  # 切换为跟踪模式
                    self.ted_agc_avgsize = 1  # 实时跟踪
                else:
                    if self.ted_agc_hold == 0:
                        delta_err = (self.ted_agc_target - pd_avg) * self.ted_agc_mu
                        self.ted_agc_gain += delta_err

            self.ted_agc_cnt = np.mod(self.ted_agc_cnt + 1, self.ted_agc_avgsize)

    def godard(self, fxd_data: np.ndarray):
        ted_upd_vld = 0

        # 输入一帧频域数据 fxd_data（长度 = self.fftsize），返回 phi_ted（复数）
        # # usb: [0 ... 132] 共 133
        # fxd_usb_tone = fxd_data[0:133]
        # # lsb: [1914 ... 2046] 共 133
        # fxd_lsb_tone = fxd_data[1914:2047]
        # fxd_usb_tone = fxd_data[self.usb_idx] / np.sqrt(self.fftsize)
        # fxd_lsb_tone = fxd_data[self.lsb_idx] / np.sqrt(self.fftsize)
        fxd_usb_tone = fxd_data[self.usb_idx]
        fxd_lsb_tone = fxd_data[self.lsb_idx]

        # plt.figure()
        # plt.plot( (np.abs(fxd_data)) ** 2 , color='r')
        # plt.grid(True)
        # plt.show()

        phi_ted = np.mean(np.conj(fxd_usb_tone) * fxd_lsb_tone) * self.ted_agc_gain ** 2
        ted_imag_ui = np.imag(np.mean(np.conj(fxd_usb_tone) * fxd_lsb_tone))

        ted_real = np.real(phi_ted)
        ted_imag = np.imag(phi_ted)

        self.ted_real_buf = np.hstack((self.ted_real_buf[1:], ted_real))
        self.ted_imag_buf = np.hstack((self.ted_imag_buf[1:], ted_imag))

        # pd average
        ted_real_avg = 0
        ted_imag_avg = 0
        if self.ted_avg_mode == 0:
            if self.ted_avg_cnt == (self.ted_avg_size - 1):
                ted_real_avg = np.mean(self.ted_real_buf[-self.ted_avg_size:])
                ted_imag_avg = np.mean(self.ted_imag_buf[-self.ted_avg_size:])
                ted_upd_vld = 1
            self.ted_avg_cnt = np.mod(self.ted_avg_cnt + 1, self.ted_avg_size)

        else:
            ted_real_avg = np.mean(self.ted_real_buf)
            ted_imag_avg = np.mean(self.ted_imag_buf)
            ted_upd_vld = 1

        # add ted delay
        self.ted_real_dly = np.hstack((self.ted_real_dly[1:], ted_real_avg))
        self.ted_imag_dly = np.hstack((self.ted_imag_dly[1:], ted_imag_avg))
        self.ted_vld_dly = np.hstack((self.ted_vld_dly[1:], ted_upd_vld))

        ted_real_out = self.ted_real_dly[0]
        ted_real_sign = np.sign(ted_real_out)
        ted_imag_out = self.ted_imag_dly[0]
        ted_vld_out = self.ted_vld_dly[0]

        # ted_real_out = ted_real_avg
        # ted_imag_out = ted_imag_avg
        # ted_vld_out = ted_upd_vld
        # ted_real_sign = np.sign(ted_real_out)

        self.ted_agc(ted_real_out, ted_imag_out, ted_vld_out)
        self.ted_agc_gain_buf = np.hstack((self.ted_agc_gain_buf[1:], self.ted_agc_gain))

        # ted lock detect
        self.ted_lock_detect(ted_real_out, ted_imag_out)

        # if np.mod(self.clk_print, self.clk_num_print) == 0:
        #     print('ted_real_out=', ted_real_out, ',ted_imag_out=', ted_imag_out)

        return ted_real_out, ted_real_sign, ted_imag_out, ted_vld_out, ted_imag_ui

    def phi_loop_filter(self, ted_imag, imag_vld, dlyui_val, dlyui_vld):
        phi_out = 0

        if (self.phi_loop_cfg == 1) and (self.dlyui_en == 1):
            ted_vld = dlyui_vld
            ted_val = -dlyui_val
            phi_kp = self.dlyui_kp
            phi_ki = self.dlyui_ki
        else:

            ted_vld = imag_vld * self.phi_loop_en
            ted_val = ted_imag
            if self.ted_lck_ind_latch == 1:
                phi_kp = self.phi_kp_n
                phi_ki = self.phi_ki_n
            else:
                phi_kp = self.phi_kp_w
                phi_ki = self.phi_ki_w

        # phi loop filter
        if ted_vld == 1:
            phi_p = phi_kp * ted_val
            phi_i = phi_ki * ted_val
            self.phi_i += phi_i
            phi_out = self.phi_i + phi_p

        phi_vld = ted_vld

        if phi_out >= self.ted_err_th:
            phi_out = self.ted_err_th
        elif phi_out <= (-self.ted_err_th):
            phi_out = -self.ted_err_th

        return phi_out, phi_vld

    def run(self, fdx_data, dlyui_val, dlyui_vld):
        if self.tr_en == 1:
            self.clk_print += 1
            # godard_ted
            ted_real, real_sign, ted_imag, ted_vld, ted_imag_ui = self.godard(fdx_data)
            # phi loop filter
            phi_out, phi_vld = self.phi_loop_filter(ted_imag, ted_vld, dlyui_val, dlyui_vld)
            tr_tao, tr_bufsft, tr_vld = self.tr_fd_ctrl(phi_out, phi_vld)

            if self.tr_2nd_en == 1:
                # fre loop filter
                self.freq_loop_filter(ted_imag, ted_vld, ted_real, real_sign, tr_tao, tr_bufsft, tr_vld, dlyui_val,
                                      dlyui_vld)
            else:
                self.delta_freq = 0
                self.imag_2nd_lck = 1
                self.imag_2nd_lck_latch = 1
                self.phi_loop_en = 1

        return tr_tao, ted_real, ted_imag, ted_imag_ui


def _scalar(value):
    return float(np.asarray(value).item())


class TR_godard_streaming(TR_godard):
    """Keep a held total rate command across blocks and loop-mode changes.

    Mode 1 collects the original incremental controller output until its
    lock event. Mode 2 commits subsequent residual corrections at the chosen
    block interval. Resetting a *committed increment accumulator* does not
    reset the held total compensation. No new detector gain is introduced.
    """

    def __init__(self, fftsize, sps, tracking_update_blocks=1, mode2_gain_scale=1.0):
        super().__init__(fftsize, sps)
        if int(tracking_update_blocks) < 1:
            raise ValueError("tracking_update_blocks must be positive")
        self.tracking_update_blocks = int(tracking_update_blocks)
        if not np.isfinite(mode2_gain_scale) or mode2_gain_scale <= 0:
            raise ValueError("mode2_gain_scale must be positive and finite")
        self.mode2_gain_scale = float(mode2_gain_scale)
        for name in ("phi_2nd_kp_w", "phi_2nd_ki_w", "phi_2nd_kp_n", "phi_2nd_ki_n"):
            setattr(self, name, getattr(self, name) * self.mode2_gain_scale)
        self.frequency_update_valid = False
        self.frequency_increment = 0.0
        self.frequency_commit_count = 0
        self.pending_frequency_blocks = 0
        self.frequency_clip_count = 0

    def freq_loop_filter(self, ted_imag, imag_vld, ted_real, ted_real_sign,
                         tr_tao, tr_bufsft, tao_vld, dlyui_val, dlyui_vld):
        self.frequency_update_valid = False
        self.frequency_increment = 0.0
        if self.imag_2nd_lck_latch == 0:
            self.freq_loop_mode = 1
        elif self.freq_loop_cfg == 1 and self.dlyui_en == 1:
            self.freq_loop_mode = 3
        else:
            self.freq_loop_mode = 2

        loop_vld, loop_out = 0, 0.0
        if self.freq_loop_en == 1:
            if self.freq_loop_mode == 1:
                loop_vld, loop_out = self.tr_imag_2nd_loop(
                    ted_imag, imag_vld, ted_real, ted_real_sign
                )
            elif self.freq_loop_mode == 2:
                loop_vld, loop_out = self.tr_phi_2nd_loop(
                    tr_tao, tr_bufsft, tao_vld
                )
                loop_out *= 0.1  # unchanged native mode-2 controller gain
                # Restore the original conditional gate (False by default).
                # Do not add a new phase-lock prerequisite to mode 2.
                if self.freq_need_lock and not bool(_scalar(self.ted_lck_ind_latch)):
                    loop_vld = 0
            else:
                loop_vld, loop_out = self.tr_dlyui_2nd_loop(dlyui_val, dlyui_vld)

        if _scalar(loop_vld) == 1:
            self.frequency_clip_count += int(abs(_scalar(loop_out)) > self.loop_step_max)
            bounded = float(np.clip(_scalar(loop_out), -self.loop_step_max,
                                    self.loop_step_max))
            self.freq_loop_acc = _scalar(self.freq_loop_acc) + bounded
            self.pending_frequency_blocks += 1

        acquisition_commit = bool(self.imag_out == 1 and self.imag_flag == 1)
        tracking_commit = (self.freq_loop_mode != 1 and
                           self.pending_frequency_blocks >= self.tracking_update_blocks)
        if acquisition_commit or tracking_commit:
            increment = _scalar(self.freq_loop_acc) * self.freq_loop_kvco
            total = float(self.freq_loop_acc0) + increment
            if not np.isfinite(total) or abs(total) >= 0.01:
                raise RuntimeError("Streaming Godard frequency controller diverged")
            self.freq_loop_acc0 = total
            self.frequency_increment = increment
            self.frequency_update_valid = True
            self.frequency_commit_count += 1
            self.freq_loop_acc = 0.0
            self.pending_frequency_blocks = 0
            self.imag_out = 0
        self.delta_freq = float(self.freq_loop_acc0)  # held, never an event pulse


def _retime_godard_streaming_pass(data, *, fft_size=1280, sps=10,
                            lookahead_blocks=2.0, tracking_update_blocks=1,
                            initial_frequency=0.0, max_blocks=None,
                            keep_positions=True, start_in_tracking=False,
                            stop_on_frequency_lock=False, mode2_gain_scale=1.0,
                            resampler=None):
    """Correct the next block using the preceding block's control outputs.

    Input is a continuous 1D/2D native-ADC-rate IF waveform. Each full output
    payload has fft_size//2 samples. The original cubic spline performs
    frequency correction only. The original first-order FFT phase correction
    exp(+j*omega*tau) is applied to each 1280-point overlap window, and its
    last 640 points are emitted, exactly as in the native implementation.
    """
    import pandas as pd
    from streaming_spline_resampler import StreamingSplineResampler

    values = np.asarray(data)
    if values.ndim == 1:
        values = values[None, :]
    payload = int(fft_size) // 2
    if fft_size % 2 or payload < 4:
        raise ValueError("fft_size must be even and at least eight")
    if resampler is None:
        resampler = StreamingSplineResampler(
            values, block_size=payload, lookahead_blocks=lookahead_blocks,
            initial_position=0.0,
        )
    resampler.reset(initial_position=0.0)
    detector = TR_godard_streaming(
        fft_size, sps, tracking_update_blocks, mode2_gain_scale=mode2_gain_scale
    )
    detector.freq_loop_acc0 = float(initial_frequency)
    detector.delta_freq = float(initial_frequency)
    if start_in_tracking:
        detector.imag_2nd_lck = 1
        detector.imag_2nd_lck_latch = 1
        detector.imag_flag = 1
        detector.phi_loop_en = 1
    fft_buffer = np.zeros((values.shape[0], fft_size), dtype=np.complex128)
    phase = 0.0
    omega = 2 * np.pi * np.fft.fftfreq(fft_size)
    output_chunks = []
    positions_chunks = []
    rows = []
    block = 0
    trailing_partial_samples = 0
    while max_blocks is None or block < int(max_blocks):
        applied_frequency = float(detector.freq_loop_acc0)
        current, positions = resampler.pull(applied_frequency)
        if positions.size < payload:
            trailing_partial_samples = int(positions.size)
            break
        fft_buffer[:, :payload] = fft_buffer[:, payload:]
        fft_buffer[:, payload:] = current
        spectrum = np.fft.fft(fft_buffer, axis=1) / np.sqrt(fft_size)
        spectrum *= np.exp(1j * omega * phase)[None, :]
        applied_phase = phase
        phase, ted_real, ted_imag, ted_raw = detector.run(spectrum[0], 0, 0)
        phase = _scalar(phase)
        corrected = np.fft.ifft(spectrum, axis=1) * np.sqrt(fft_size)
        output_chunks.append(corrected[:, payload:].copy())
        if keep_positions:
            positions_chunks.append(positions)
        audit = dict(resampler.audit[-1])
        audit.update(
            block=block, applied_frequency_ppm=applied_frequency * 1e6,
            estimated_frequency_ppm=float(detector.freq_loop_acc0) * 1e6,
            frequency_increment_ppm=detector.frequency_increment * 1e6,
            frequency_update_valid=detector.frequency_update_valid,
            frequency_mode=int(detector.freq_loop_mode),
            applied_phase_samples=applied_phase, phase_samples=phase,
            tr_tao=_scalar(detector.tr_tao_out),
            ted_real=_scalar(ted_real), ted_imag=_scalar(ted_imag),
            ted_raw_imag=_scalar(ted_raw),
            imag_locked=bool(_scalar(detector.imag_2nd_lck_latch)),
            phase_locked=bool(_scalar(detector.ted_lck_ind_latch)),
        )
        rows.append(audit)
        block += 1
        if stop_on_frequency_lock and bool(_scalar(detector.imag_2nd_lck_latch)):
            break
    output = (np.concatenate(output_chunks, axis=1) if output_chunks else
              np.empty((values.shape[0], 0), dtype=np.complex128))
    positions = (np.concatenate(positions_chunks) if positions_chunks else
                 np.empty(0, dtype=float))
    diagnostics = {
        "trace": pd.DataFrame(rows),
        "positions": positions,
        "input_samples": int(values.shape[1]),
        "output_samples": int(output.shape[1]),
        "delta_f": float(detector.freq_loop_acc0),
        "frequency_commit_count": detector.frequency_commit_count,
        "frequency_clip_count": detector.frequency_clip_count,
        "first_source_position": 0.0,
        "next_source_position": float(resampler.position),
        "trailing_partial_samples": trailing_partial_samples,
        "mode2_gain_scale": float(mode2_gain_scale),
        "mode2_coefficients": {name: float(getattr(detector, name)) for name in
                               ("phi_2nd_kp_w", "phi_2nd_ki_w", "phi_2nd_kp_n", "phi_2nd_ki_n")},
        "first_order_phase_compensation": "native exp(+j*omega*tau), native overlap valid region",
        "frequency_interpolation": "SciPy cubic spline equivalent to interp1d(kind=cubic)",
    }
    return output, diagnostics


def retime_godard_streaming(data, *, fft_size=1280, sps=10,
                            lookahead_blocks=2.0, tracking_update_blocks=1,
                            initial_frequency=0.0, max_blocks=None,
                            keep_positions=True, acquisition_replay=True,
                            mode2_gain_scale=1.0, resampler=None):
    """Estimate a starting rate on the cached prefix, then replay timing only.

    The front end is never rerun. The prefix is not emitted until its rate
    initialisation is available. All subsequent blocks are processed once.
    Frequency alone changes the continuous spline input coordinates. Phase
    continues to use the original frequency-domain shift. Only the mode-2
    filter coefficients are scaled; detector and first-order gains are retained.
    """
    from streaming_spline_resampler import StreamingSplineResampler
    if resampler is None:
        resampler = StreamingSplineResampler(
            data, block_size=fft_size // 2, lookahead_blocks=lookahead_blocks,
            initial_position=0.0,
        )
    settings = dict(fft_size=fft_size, sps=sps,
                    lookahead_blocks=lookahead_blocks,
                    tracking_update_blocks=tracking_update_blocks,
                    max_blocks=max_blocks, keep_positions=keep_positions,
                    mode2_gain_scale=mode2_gain_scale, resampler=resampler)
    probe = None
    if acquisition_replay:
        _, probe = _retime_godard_streaming_pass(
            data, **{**settings, "keep_positions": False},
            initial_frequency=initial_frequency, stop_on_frequency_lock=True,
        )
        if probe["trace"].empty or not bool(probe["trace"].imag_locked.iloc[-1]):
            raise RuntimeError("Initial Godard frequency acquisition did not lock")
        initial_frequency = probe["delta_f"]
    output, info = _retime_godard_streaming_pass(
        data, **settings, initial_frequency=initial_frequency,
        start_in_tracking=acquisition_replay,
    )
    info["acquisition_prefix_replayed"] = bool(acquisition_replay)
    info["initial_frequency_ppm"] = float(initial_frequency) * 1e6
    if probe is not None:
        info["acquisition_probe_trace"] = probe["trace"]
        info["acquisition_probe_blocks"] = int(len(probe["trace"]))
    return output, info
