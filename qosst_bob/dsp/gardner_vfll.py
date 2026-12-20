"""
Gardner 定时误差检测器，工作在 QPSK 训练序列上。
与 Godard 频域 TED 互补：Gardner 做时域粗捕，Godard 做频域精跟。
"""
import numpy as np
from scipy.interpolate import interp1d


def frac_delay(signal: np.ndarray, tau: float):
    """
    cubic 插值实现时域分数延迟。
    tau > 0 → 信号延后, tau < 0 → 信号提前。
    """
    inidx = np.arange(len(signal), dtype=float)
    outidx = inidx - tau
    return interp1d(inidx, signal, kind='cubic')(
        np.clip(outidx, 0, len(signal) - 1)
    )


class TR_gardner_vfll:
    def __init__(
        self,
        sps: int,
        train_num_symbols: int,
        data_num_symbols: int,
    ) -> None:
        self.sps = sps
        self.train_num_symbols = train_num_symbols
        self.data_num_symbols = data_num_symbols

        self.block_symbols = train_num_symbols + data_num_symbols
        self.tau_est = 0.0
        self.decision_directed = False
        # 训练块边缘会受到相邻量子符号和分数延迟插值边界的影响。
        # 仅在计算 TED 时忽略首尾各两个符号，原始训练数据保持不变。
        self.ted_guard_symbols = 2

        # ── AGC ──────────────────────────────────────────────
        self.ted_agc_en = 1
        self.ted_agc_gain = np.ones(1, dtype=float)
        self.ted_agc_state = np.zeros(1, dtype=int)
        self.ted_agc_hold = np.zeros(1, dtype=int)
        self.ted_agc_target = 600 / 3
        self.ted_agc_mu = 1e-5
        self.ted_pd_acc = np.zeros(1, dtype=float)
        self.ted_agc_cnt = np.zeros(1, dtype=int)
        self.ted_agc_avgsize = 2 ** 7

        # ── TED 锁定检测 ─────────────────────────────────────
        self.phi_loop_en = np.ones(1, dtype=int)  # Gardner 无二级环，直接启用 PLL
        self.ted_imag_acc = np.zeros(1, dtype=float)
        self.ted_lck_avgcnt = np.zeros(1, dtype=int)
        self.ted_lck_avgsize = 2 ** 4

        self.ted_lck_ind = np.zeros(1, dtype=int)
        self.ted_lck_ind_latch = np.zeros(1, dtype=int)
        self.ted_lck_buf = np.zeros(2, dtype=int)
        self.ted_lck_cnt = np.zeros(1, dtype=int)
        self.ted_unlck_cnt = np.zeros(1, dtype=int)
        self.ted_lck_wincnt = np.zeros(1, dtype=int)
        self.ted_unlck_wincnt = np.zeros(1, dtype=int)

        self.ted_lck_win = 2 ** 5 * self.ted_lck_avgsize
        self.ted_unlck_win = 2 ** 5 * self.ted_lck_avgsize
        self.ted_lck_th = int(np.ceil(2 ** 5 * 1))
        self.ted_unlck_th = int(np.ceil(2 ** 5 * 0.5))

        # Gardner 锁定阈值（用 abs(tau) 代替 Godard 的 ted_imag）
        self.ted_lck_mag_th = 200 / 3
        self.ted_unlck_mag_th = 500 / 3

        # ── 锁相环 ──────────────────────────────────────────
        self.phi_kp_n = 4e-5
        self.phi_ki_n = 0
        self.phi_kp_w = self.phi_kp_n * 2
        self.phi_ki_w = 0
        self.phi_i = np.zeros(1, dtype=float)
        self.ted_err_th = 2 ** 13 - 2 ** -3

        # ── 定时相位控制 ────────────────────────────────────
        self.fd_tr_en = 1
        self.tr_phi_acc = np.zeros(1, dtype=float)
        self.tr_bufsft = np.zeros(1, dtype=int)
        self.tr_tao = np.zeros(1, dtype=float)
        self.tr_delay = 1
        self.tr_dly_tao = np.zeros(self.tr_delay, dtype=float)
        self.tr_dly_bufsft = np.zeros(self.tr_delay, dtype=int)
        self.tr_dly_vld = np.zeros(self.tr_delay, dtype=int)
        self.tr_tao_out = np.zeros(1, dtype=float)
        self.tr_bufset_out = np.zeros(1, dtype=int)

        # Second-order frequency branch. The first-order Gardner PLL tracks
        # phase; the slope of its accumulated phase tracks sample-rate error.
        self.tr_2nd_en = 1
        self.freq_loop_en = 1
        self.freq_loop_acc0 = 0.0
        self.delta_freq = 0.0
        self.freq_block_stride_samples = float(self.block_symbols * self.sps)
        self.freq_update_interval = 256
        self.freq_block_positions: list[float] = []
        self.freq_phase_samples: list[float] = []
        self.freq_fit_points = 0
        self.freq_fit_rms_samples = np.nan

    # ── 1. 训练 / 量子信号分离 ──────────────────────────────────────
    def separate_train_quantum(self, data: np.ndarray):
        """
        帧结构: [ train | quantum | train | quantum | ... ]
                 ←N_train×sps→ ←N_data×sps→
        """
        block_len = self.block_symbols * self.sps
        train_len = self.train_num_symbols * self.sps

        n_blocks = len(data) // block_len
        blocks = data[: n_blocks * block_len].reshape(n_blocks, block_len)

        train_signal   = blocks[:, :train_len].ravel()
        quantum_signal = blocks[:, train_len:].ravel()
        return train_signal, quantum_signal

    # ── 2. 三次插值重采样: sps → 2 sps ─────────────────────────────
    def resample_to_2sps(self, signal: np.ndarray):
        """
        每个符号取两个点（pos 0 和 pos sps/2），用三次插值得到 2-sps 流。
        纯速率转换，不涉及时延补偿。反馈补偿在外面做。
        """
        sps = self.sps
        n_sym = len(signal) // sps
        signal = signal[: n_sym * sps]

        inidx = np.arange(len(signal), dtype=float)
        outidx = np.sort(np.concatenate([
            np.arange(n_sym) * sps,
            np.arange(n_sym) * sps + sps / 2,
        ]))
        return interp1d(inidx, signal, kind='cubic')(outidx)

    # ── 3. Gardner 鉴相 ─────────────────────────────────────────────
    def gardner_estimate(self, signal_2sps: np.ndarray):
        """
        Non-data-aided Gardner TED for a complex 2-sps stream:
            e[n] = Re{(y[n+1] - y[n]) * conj(y[n+1/2])}

        Set ``decision_directed`` to True to use the old QPSK sliced
        early/late detector for comparison.
        """
        y = signal_2sps
        mid, strobe, next_strobe = y[1::2], y[0::2], y[2::2]

        n = min(len(mid), len(next_strobe))
        mid, strobe, next_strobe = mid[:n], strobe[:n], next_strobe[:n]
        if n == 0:
            return 0.0 + 0.0j

        guard = self.ted_guard_symbols
        if guard > 0:
            if n <= 2 * guard:
                return 0.0 + 0.0j
            mid = mid[guard:-guard]
            strobe = strobe[guard:-guard]
            next_strobe = next_strobe[guard:-guard]

        if self.decision_directed:
            d0 = np.sign(np.real(strobe)) + 1j * np.sign(np.imag(strobe))
            d1 = np.sign(np.real(next_strobe)) + 1j * np.sign(np.imag(next_strobe))
            d0 /= np.sqrt(2)
            d1 /= np.sqrt(2)

            symbol_diff = d1 - d0
            complex_ted = symbol_diff * np.conj(mid)
            valid = np.abs(symbol_diff) > 0.1
            if valid.sum() == 0:
                return 0.0 + 0.0j
            return complex(np.mean(complex_ted[valid]))

        complex_ted = (next_strobe - strobe) * np.conj(mid)
        return complex(np.mean(complex_ted))

    # ── 4. AGC 幅度归一化（与 godard 一致：输入 ted_real / ted_imag）─
    def ted_agc(self, ted_real: float, ted_imag: float, ted_vld: int):
        if (self.ted_agc_en == 1) and (ted_vld == 1):
            pd_abs = np.sqrt(ted_real ** 2 + ted_imag ** 2)
            self.ted_pd_acc += pd_abs

            if self.ted_agc_cnt == self.ted_agc_avgsize - 1:
                pd_avg = self.ted_pd_acc / self.ted_agc_avgsize
                self.ted_pd_acc = 0

                if self.ted_agc_state == 0:
                    self.ted_agc_gain = np.sqrt(self.ted_agc_target / pd_avg)
                    self.ted_agc_state = 1
                    self.ted_agc_avgsize = 1
                else:
                    if self.ted_agc_hold == 0:
                        self.ted_agc_gain += (self.ted_agc_target - pd_avg) * self.ted_agc_mu

            self.ted_agc_cnt = np.mod(self.ted_agc_cnt + 1, self.ted_agc_avgsize)

    # ── 5. 一阶锁相环（从 godard 移植，输入改为 Gardner 的 tau）─────
    def phi_loop_filter(self, tau: float, ted_vld: int):
        """
        PI 环路: phi_out = kp * tau + sum(ki * tau)
        """
        phi_out = 0.0
        if ted_vld == 1 and self.phi_loop_en == 1:
            phi_kp = self.phi_kp_n if self.ted_lck_ind_latch == 1 else self.phi_kp_w
            phi_ki = self.phi_ki_n if self.ted_lck_ind_latch == 1 else self.phi_ki_w

            phi_p = phi_kp * tau
            phi_i = phi_ki * tau
            self.phi_i += phi_i
            phi_out = self.phi_i + phi_p

        if phi_out >= self.ted_err_th:
            phi_out = self.ted_err_th
        elif phi_out <= -self.ted_err_th:
            phi_out = -self.ted_err_th

        phi_vld = ted_vld * self.phi_loop_en
        return phi_out, phi_vld

    # ── 6. 定时相位累积控制（从 godard 移植）───────────────────────
    def tr_fd_ctrl(self, phi_out: float, phi_vld: int):
        if phi_vld == 1 and self.fd_tr_en == 1:
            self.tr_phi_acc += phi_out

            if (self.ted_lck_buf[0] == 0) and (self.ted_lck_buf[1] == 1):
                print(f'tr_tao={float(self.tr_phi_acc):.4f}')

            self.tr_tao = self.tr_phi_acc

        tr_tao_vld = phi_vld * self.fd_tr_en

        self.tr_dly_tao = np.hstack((self.tr_dly_tao[1:], self.tr_tao))
        self.tr_dly_bufsft = np.hstack((self.tr_dly_bufsft[1:], self.tr_bufsft))
        self.tr_dly_vld = np.hstack((self.tr_dly_vld[1:], tr_tao_vld))
        tr_tao = self.tr_dly_tao[0]
        tr_bufsft = self.tr_dly_bufsft[0]
        tr_vld = self.tr_dly_vld[0]

        self.tr_bufset_out = tr_bufsft
        self.tr_tao_out = tr_tao

        return tr_tao, tr_bufsft, tr_vld

    # ── 7. TED 锁定检测（与 godard 一致）─────────────────────────
    def ted_lock_detect(self, ted_real: float, ted_imag: float):
        if self.phi_loop_en != 1:
            return

        ted_lck_mag = 0.0
        self.ted_imag_acc += np.abs(ted_real)

        if self.ted_lck_avgcnt == (self.ted_lck_avgsize - 1):
            ted_lck_mag = self.ted_imag_acc / self.ted_lck_avgsize
            self.ted_imag_acc = 0
            ted_avg_vld = 1
        else:
            ted_avg_vld = 0

        self.ted_lck_avgcnt = np.mod(self.ted_lck_avgcnt + 1, self.ted_lck_avgsize)

        if self.ted_lck_ind == 0:
            if ted_avg_vld == 1 and ted_lck_mag <= self.ted_lck_mag_th:
                self.ted_lck_cnt += 1

            if self.ted_lck_wincnt == (self.ted_lck_win - 1):
                if self.ted_lck_cnt >= self.ted_lck_th:
                    self.ted_lck_ind = 1
                    print('\n-- Gardner TR: TED locked')
                    self.ted_unlck_wincnt = 0
                self.ted_lck_cnt = 0

            self.ted_lck_wincnt = np.mod(self.ted_lck_wincnt + 1, self.ted_lck_win)
        else:
            if ted_avg_vld == 1 and ted_lck_mag >= self.ted_unlck_mag_th:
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

    # ── 8. 入口 ──────────────────────────────────────────────────
    def _update_frequency_estimate(self) -> float:
        """Estimate fractional sample-rate error from locked timing drift."""
        if len(self.freq_phase_samples) < 64:
            return self.freq_loop_acc0

        x = np.asarray(self.freq_block_positions, dtype=float)
        y = np.asarray(self.freq_phase_samples, dtype=float)

        # Discard the early locked transient, then reject large phase outliers.
        discard = min(max(32, len(x) // 10), len(x) - 32)
        x = x[discard:]
        y = y[discard:]
        x_centered = x - np.mean(x)
        slope = float(
            np.dot(x_centered, y - np.mean(y))
            / np.dot(x_centered, x_centered)
        )

        for _ in range(2):
            intercept = float(np.mean(y) - slope * np.mean(x))
            residual = y - (intercept + slope * x)
            median = float(np.median(residual))
            mad = float(np.median(np.abs(residual - median)))
            if mad <= np.finfo(float).eps:
                break
            keep = np.abs(residual - median) <= 6.0 * 1.4826 * mad
            if np.count_nonzero(keep) < 32:
                break
            fit_x = x[keep]
            fit_y = y[keep]
            fit_x_centered = fit_x - np.mean(fit_x)
            slope = float(
                np.dot(fit_x_centered, fit_y - np.mean(fit_y))
                / np.dot(fit_x_centered, fit_x_centered)
            )
            x, y = fit_x, fit_y

        intercept = float(np.mean(y) - slope * np.mean(x))
        residual = y - (intercept + slope * x)
        self.freq_fit_rms_samples = float(np.sqrt(np.mean(residual ** 2)))
        self.freq_fit_points = int(len(x))

        # Positive injected ppm produces a negative phase slope with this
        # receiver's frac_delay convention.
        self.delta_freq = -slope
        self.freq_loop_acc0 = self.delta_freq
        return self.freq_loop_acc0

    def freq_loop_filter(self, tr_tao: float, block_index: int, tao_vld: int) -> float:
        """Godard-compatible FLL output driven by Gardner timing phase."""
        if self.tr_2nd_en != 1 or self.freq_loop_en != 1 or tao_vld != 1:
            return self.freq_loop_acc0

        self.freq_block_positions.append(
            float(block_index) * self.freq_block_stride_samples
        )
        self.freq_phase_samples.append(float(tr_tao))
        if len(self.freq_phase_samples) % self.freq_update_interval == 0:
            self._update_frequency_estimate()
        return self.freq_loop_acc0

    def finalize_frequency_estimate(self) -> float:
        """Finalize and return the accumulated fractional frequency error."""
        return self._update_frequency_estimate()

    def run(self, data_block: np.ndarray, block_index: int | None = None):
        # Gardner TED（复数，未取实部）
        complex_raw = self.gardner_estimate(self.resample_to_2sps(data_block))
        # AGC 增益作用在复数上（与 godard 一致）
        complex_ted = complex_raw * float(self.ted_agc_gain ** 2)
        ted_real = np.real(complex_ted)
        ted_imag = np.imag(complex_ted)
        ted_vld = 1

        # AGC
        self.ted_agc(ted_real, ted_imag, ted_vld)

        # PLL
        tau = ted_real
        phi_out, phi_vld = self.phi_loop_filter(tau, ted_vld)
        tr_tao, tr_bufsft, tr_vld = self.tr_fd_ctrl(phi_out, phi_vld)

        # Lock detect
        self.ted_lock_detect(ted_real, ted_imag)

        if block_index is not None:
            self.freq_loop_filter(
                float(tr_tao),
                int(block_index),
                int(self.ted_lck_ind_latch),
            )

        return tr_tao, tau
