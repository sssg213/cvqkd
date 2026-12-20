from numpy import conj
import numpy as np


class TDEQ:
    # v1.0, smooth for H
    def __init__(self, sps,SNU,ENU):
        """
        初始化类的实例变量，包括采样率（sps）表示每个符号的采样数、FIFO缓冲区（fifo）用于数据传输、帧（frame）包含帧结构或配置信息、系统模式设置（sysMod_setting）和通道设置（ch_setting）
        """
        tdTapNum=1
        # self.updVectorBuf = np.zeros((4, self.tdTapNum, self.nBus), dtype=complex)
        self.Coe = np.zeros((4, tdTapNum), dtype=complex)
        self.Coe[0, (tdTapNum-1)] = 1
        self.Coe[3, (tdTapNum-1)] = 1

        self.u = 1e-4  # 步长因子
        self.SNU =SNU
        self.ENU =ENU
        self.SENU = (SNU+ENU)/SNU
        self.update_mode = 'LMS'  # RLS, CMA, LMS
        self.unitary_en = 0  # 启动或禁用
        self.v_buff=np.vstack((np.array([], dtype=complex), np.array([], dtype=complex)))



    def run(self, eqQIn, eqTSIn,eqPTIn):
        """
          tdIn: 输入的信号数据。
          STPIn: 参考信号数据。

        """
        # eqQOut = np.zeros(eqQIn.shape, dtype=complex)
        self.Coe = self.getCoePS(self.Coe)
        self.CoeQKD = self.getCoeQKD(self.Coe)
        qkdOut = self.eqRunCVQKD_single(eqQIn, self.CoeQKD)
        psOut = tdMIMO_Run(eqTSIn, self.Coe)
        ptOut = tdMIMO_Run(eqPTIn, self.Coe)
        eqQOut= qkdOut
        eqTSOut= psOut

        return eqQOut, eqTSOut,ptOut

    def Tsrun(self, eqTSIn):
        """
          tdIn: 输入的信号数据。
          STPIn: 参考信号数据。

        """
        # eqQOut = np.zeros(eqQIn.shape, dtype=complex)
        self.Coe = self.getCoePS(self.Coe)
        aa=np.abs(eqTSIn)

        # psOut = eqTSIn*tdMIMO_Run0(np.abs(eqTSIn), self.Coe)/np.abs(eqTSIn)
        psOut = tdMIMO_Run0(eqTSIn, self.Coe)
        bb =np.abs(psOut)
        eqTSOut= psOut

        return eqTSOut

    def Wupd_modified(self, txTP, tdIn, fltIn, poErr, phiErr):
        """
        逐符号更新 MIMO 均衡器系数 (LMS 算法)

        参数:
          txTP:  期望信号 (训练序列), 形状 (2, N)
          tdIn:  均衡器实际输出信号, 形状 (2, N)
          fltIn: 均衡器输入信号 (用于计算梯度), 形状 (2, N)
          poErr: 幅度误差/CR解旋转系数
          phiErr: 相位误差
        """

        # 获取当前块的数据长度 (例如 100)
        N = txTP.shape[1]

        # 设置步长 (根据需要调整，逐点更新时通常步长要比块更新小一点，或者保持不变)
        self.u = 1e-6

        # 预先计算相位旋转因子
        # 注意：这里保留了你原代码的逻辑，即 Y 偏振也使用 phiErr[0]
        rot_factor_x = np.exp(1j * (poErr[0] + phiErr[0]))
        rot_factor_y = np.exp(1j * (poErr[1] + phiErr[0]))

        # =======================================================
        # 核心修改：遍历每一个符号进行更新
        # =======================================================
        for i in range(N):
            # 1. 计算当前时刻的误差 (Error = Desired - Actual)
            err_x = txTP[0, i] - tdIn[0, i]
            err_y = txTP[1, i] - tdIn[1, i]

            # 2. 施加相位旋转 (将误差投影回均衡器平面)
            err_x = err_x * rot_factor_x
            err_y = err_y * rot_factor_y

            # 3. 提取当前时刻的输入信号 (LMS算法中的 regressor)
            u_x = fltIn[0, i]
            u_y = fltIn[1, i]

            # 4. 计算梯度并立即更新系数
            # Coe 结构说明:
            # Coe[0] -> h_xx, Coe[1] -> h_xy
            # Coe[2] -> h_yx, Coe[3] -> h_yy

            # h_xx_new = h_xx_old + mu * err_x * conj(input_x)
            self.Coe[0, :] += self.u * err_x * np.conj(u_x)

            # h_xy_new = h_xy_old + mu * err_x * conj(input_y)
            self.Coe[1, :] += self.u * err_x * np.conj(u_y)

            # h_yx_new = h_yx_old + mu * err_y * conj(input_x)
            self.Coe[2, :] += self.u * err_y * np.conj(u_x)

            # h_yy_new = h_yy_old + mu * err_y * conj(input_y)
            self.Coe[3, :] += self.u * err_y * np.conj(u_y)

        # =======================================================
        # 监控部分 (SVD) - 通常在处理完一个块后记录一次即可，避免太慢
        # =======================================================
        M = self.Coe.reshape(2, 2)
        s, v, d = np.linalg.svd(M)
        self.v_buff = np.hstack((self.v_buff, v.reshape(2, -1)))

        # 调试/监控逻辑保留
        if self.v_buff.shape[1] >= 2:
            if np.abs(self.v_buff[1, -2]) < 0.01 and np.abs(self.v_buff[1, -1]) > 0.01:
                pass  # 这里可以加你的断点或打印



    def Wupd(self,txTP, tdIn,fltIn, poErr,phiErr):
        """
          tdIn：输入信号矩阵
          clkCnt：时钟计数，用于跟踪当前处理的时钟周期。
          poErr：幅度误差（来自CR的解旋转系数）
          phiErr：相位误差
          nClk：时钟编号
          clkSplitShift：时钟分割偏移，用于处理时钟分割后的信号对齐。
        """
        # phiErr=np.zeros_like(phiErr)
        # poErr=np.zeros_like(poErr)
        error = txTP- tdIn
        error[0] *= np.exp(1j * ( poErr[0]+phiErr[0]))
        error[1] *= np.exp(1j * ( poErr[1]+phiErr[0]))
        # error[0] *= np.exp(1j * (phiErr[0] + poErr[0]))
        # error[1] *= np.exp(1j * (phiErr[1] + poErr[1]))
        upd_vector, updIn = self.upd_vector_calc(error, fltIn)
        self.u =1e-6
        self.Coe = tdMIMO_Wupd_vector(self.Coe, upd_vector, self.u)
        M = self.Coe.reshape(2, 2)
        # M = array2Matrix(Coe[:, 0])  # avoid overflow
        s, v, d = np.linalg.svd(M)
        self.v_buff=np.hstack((self.v_buff,v.reshape(2, -1) ))
        # print(v)
        if self.v_buff.shape[1] >= 2:
            # 比较幅值 (np.abs)
            if np.abs(self.v_buff[1, -2]) < 0.01 and np.abs(self.v_buff[1, -1]) > 0.01:
                aa = 1

        # print(v)
        v = v.reshape(2, 1)
        # fig2 = plt.figure('tdMimo')
        # plt.plot(np.abs(self.coef_dfx[:, 20:].T))
        # plt.legend(["Coef_xx", "Coef_xy", "Coef_yx", "Coef_yy"])
        # plt.grid()
        # fig2.tight_layout()
        # plt.savefig(f'./simout/dfx/tdmimo_dfx.jpg')
        # plt.pause(1)
        # plt.close()
        #
        # # fig1 = plt.figure('NMSE', figsize=(12, 4))
        # # plt.plot(self.mse_dfx_buf[0, :], label='mse_x')
        # # plt.plot(self.mse_dfx_buf[1, :], label='mse_y')
        # # plt.xlabel('Clk idx')
        # # plt.ylabel('NMSE/dB')
        # # plt.legend()
        # # plt.title(f'tdmimo NMSE')
        # # fig1.tight_layout()
        # # plt.savefig(f'./simout/dfx/mse_dfx.jpg')
        # # plt.pause(1)
        # # plt.close()
        #
        # plt.plot(self.svd_buf[:, :self.dfx_save_len].T)
        # plt.legend(["X", "Y"])
        # plt.title('SVD')
        # plt.tight_layout()
        # plt.savefig(f'./simout/dfx/SVD_dfx.jpg')
        # plt.pause(1)
        # plt.close()

        # factor = self.frame.powerPilot * self.tdTapNum * (error.shape[-1]) ** 2

                # if self.ch_setting.CE_en == 0:
                #     # idxEqIn = np.arange(-self.busWidth - self.tdTapNum2, self.tdTapNum2) - (
                #     #         1 + self.nMimoBusOvr + clkSplitShift) * self.busWidth
                #     # eqIn = self.eqInBuf[:, idxEqIn]
                #     # eqIn = eqIn[:, psIdx == True]
                #
                #
                #     self.updVectorBuf = np.concatenate((self.updVectorBuf[..., 1:], np.expand_dims(upd_vector, axis=2)),
                #                                        axis=2)
                #     # upd_vector = self.updVectorBuf[..., -1-self.busDly]
                #     upd_vector = self.updVectorBuf[..., -1]

                    # 当前版本的u值比较难调
                    # 对于经典通信模式，mimo的参考信号没有做归一化操作
                    # 对于QKD模式，后续可适当让参考信号变小？
                #     if self.update_mode == 'LMS':
                #         self.u = 0.1 / factor
                #         self.u = 2e-3 * 0.1
                #         if self.sysMod_setting.sysMod == 'CC':
                #             self.u = 0.01
                #         self.Coe = tdMIMO_Wupd_vector(self.Coe, upd_vector, self.u)
                #
                #     elif self.update_mode == 'CMA':
                #         self.u = 0.1 * 1 / factor
                #         self.Coe = tdMIMO_Wupd_vector(self.Coe, upd_vector, self.u)
                #
                #     elif self.update_mode == 'RLS':  # need to consider latency
                #         if self.tdTapNum != 1:
                #             raise ValueError('Only 1-tap coef. is supported for RLS!')
                #
                #         P_x_RLS_buf = np.zeros((2, 2), dtype=complex)
                #         P_y_RLS_buf = np.zeros((2, 2), dtype=complex)
                #
                #         for kn in range(self.fifo.numPilot):
                #             S = np.hstack((updIn[0, kn, 0], updIn[1, kn, 0])).reshape(2, 1)
                #
                #             Z_x = S * 1
                #             H_x = np.dot(Z_x.T.conj(), self.P_x_RLS)
                #             G_x = np.dot(self.P_x_RLS, Z_x) / (self.lambda_RLS + np.dot(H_x, Z_x))
                #             P_x_RLS_buf -= np.dot(G_x, H_x)
                #             e_x = error[0, kn]
                #             self.Coe[0, 0] += G_x[0].conj() * e_x
                #             self.Coe[1, 0] += G_x[1].conj() * e_x
                #
                #             Z_y = S * 1
                #             H_y = np.dot(Z_y.T.conj(), self.P_y_RLS)
                #             G_y = np.dot(self.P_y_RLS, Z_y) / (self.lambda_RLS + np.dot(H_y, Z_y))
                #             P_y_RLS_buf -= np.dot(G_y, H_y)
                #             e_y = error[1, kn]
                #             self.Coe[2, 0] += G_y[0].conj() * e_y
                #             self.Coe[3, 0] += G_y[1].conj() * e_y
                #
                #         self.P_x_RLS = (self.P_x_RLS + P_x_RLS_buf) / self.lambda_RLS
                #         self.P_y_RLS = (self.P_y_RLS + P_y_RLS_buf) / self.lambda_RLS
                #
                #     else:
                #         raise ValueError('Unsupported MIMO update mode!')
                #
                # if self.updateCnt > self.updateCnt_num:
                #     self.eqState = 2

                # self.svd_buf = np.hstack((self.svd_buf[:, 1:], v))

        # ***************** td-MIMO DFX ********************



                    # plt.plot(np.abs(self.H_CE_mean_buf[:, :self.dfx_save_len].T))
                    # plt.legend(["H_xx", "H_xy", "H_yx", "H_yy"])
                    # plt.title('Channel estimation (mean)')
                    # plt.tight_layout()
                    # plt.savefig(f'./simout/dfx/CE_mean_dfx.jpg')
                    # plt.pause(1)
                    # plt.close()

    def eqRunCVQKD(self, eqIn, Coe):
        """
          eqIn：输入信号。
          Coe：系数矩阵。
        """
        if eqIn.shape[-1] == 0:
            return eqIn
        # M = array2Matrix(Coe[:, 0])  # avoid overflow
        M = Coe.reshape(2, 2)
        # s, v, d = np.linalg.svd(M)

        # if max(v) > 1:
        #     raise ValueError('SVD error!')

        Vxx = abs(1 - abs(M[0, 0]) ** 2 - abs(M[0, 1]) ** 2)
        Vyy = abs(1 - abs(M[1, 1]) ** 2 - abs(M[1, 0]) ** 2)
        Myx = M[1, 0] * conj(M[0, 0]) + M[1, 1] * conj(M[0, 1])
        Vxy = -conj(Myx)

        Nsig = eqIn.shape[-1]
        ANx = np.random.randn(Nsig) * np.sqrt(self.SENU) + 1j * np.random.randn(Nsig) * np.sqrt(self.SENU)
        ANy = np.random.randn(Nsig) * np.sqrt(self.SENU) + 1j * np.random.randn(Nsig) * np.sqrt(self.SENU)

        TNx = np.sqrt(Vxx) * ANx
        TNy = np.sqrt(abs(Vyy - abs(Vxy) ** 2 / (Vxx + 1e-20))) * ANy + conj(Vxy) / np.sqrt(Vxx + 1e-20) * ANx

        eqOut = np.dot(M, eqIn)
        eqOut[0] += TNx
        eqOut[1] += TNy

        return eqOut

    def eqRunCVQKD_single(self, eqIn, Coe):
        """
          eqIn：输入信号。
          Coe：系数矩阵。
        """
        if eqIn.shape[-1] == 0:
            return eqIn
        # M = array2Matrix(Coe[:, 0])  # avoid overflow
        M = Coe.reshape(2, 2)
        # s, v, d = np.linalg.svd(M)

        # if max(v) > 1:
        #     raise ValueError('SVD error!')

        Vxx = abs(1 - abs(M[0, 0]) ** 2 - abs(M[0, 1]) ** 2)
        Vyy = abs(1 - abs(M[1, 1]) ** 2 - abs(M[1, 0]) ** 2)
        Myx = M[1, 0] * conj(M[0, 0]) + M[1, 1] * conj(M[0, 1])
        Vxy = -conj(Myx)

        Nsig = eqIn.shape[-1]
        ANx = np.random.randn(Nsig) * np.sqrt(self.SENU) + 1j * np.random.randn(Nsig) * np.sqrt(self.SENU)
        ANy = np.random.randn(Nsig) * np.sqrt(self.SENU) + 1j * np.random.randn(Nsig) * np.sqrt(self.SENU)

        TNx = np.sqrt(Vxx) * ANx
        TNy = np.sqrt(abs(Vyy - abs(Vxy) ** 2 / (Vxx + 1e-20))) * ANy + conj(Vxy) / np.sqrt(Vxx + 1e-20) * ANx

        eqOut = np.dot(M, eqIn)
        # eqOut[0] += TNx
        # eqOut[1] += TNy

        return eqOut
    def getCoeQKD_single(self, Coe):
        """
        Coe: 输入的系数矩阵，包含四个复数元素，是在量子密钥分发中使用的纠缠态或基矢的系数。
        """
        H = sum(abs(Coe) ** 2)
        D = abs(Coe[0, 0] * Coe[3, 0] - Coe[1, 0] * Coe[2, 0]) ** 2
        M = Coe.reshape(2, 2)
        self.eta1 = (H + np.sqrt(abs(H ** 2 - 4 * D))) / 2
        self.eta2 = (H - np.sqrt(abs(H ** 2 - 4 * D))) / 2
        # 注意：np.linalg.svd 的返回值分别是 u, sigma, vh
        # 在你的命名中：s 是左奇异向量矩阵(U)，v 是奇异值向量(Sigma)，d 是右奇异向量矩阵(Vh)
        s, v, d = np.linalg.svd(M)
        # is_singular = False
        # if v[0] > 10 * v[1] + 1e-9:  # 简单的阈值判断，防止把噪声值换上来
        #     is_singular = True
        #
        # if not is_singular:
        #     # 原有的逻辑：根据方向判断是否交换
        #     if abs(s[0, 0]) < abs(s[1, 0]):
        #         v = np.array([v[1], v[0]])
        #
        # # 【保护机制】防止除以极小值
        # denominator = v[0]
        # if denominator < 1e-6:  # 阈值可根据实际信号强度调整
        #     denominator = 1e-6

        Coe_out = Coe / np.sqrt(self.eta1)

        # if self.ch_setting.T_com_en == 1:
        #     eta_snr = self.ch_setting.T_snr
        #     if np.sqrt(self.eta1) * np.sqrt(eta_snr) > 1:
        #         Coe_out = Coe / np.sqrt(self.eta1)
        #     else:
        #         Coe_out = Coe * np.sqrt(eta_snr)
        # else:
        #     Coe_out = Coe / np.sqrt(max(self.eta1, 1))

        if self.unitary_en == 1:
            Coe_out[2] = -Coe_out[1].conj()
            Coe_out[3] = Coe_out[0].conj()

        return Coe_out

    def getCoeQKD(self, Coe):
        """
        Coe: 输入的系数矩阵，包含四个复数元素，是在量子密钥分发中使用的纠缠态或基矢的系数。
        """
        H = sum(abs(Coe) ** 2)
        D = abs(Coe[0, 0] * Coe[3, 0] - Coe[1, 0] * Coe[2, 0]) ** 2
        M = Coe.reshape(2, 2)
        s, v, d = np.linalg.svd(M)
        self.eta1 = (H + np.sqrt(abs(H ** 2 - 4 * D))) / 2
        self.eta2 = (H - np.sqrt(abs(H ** 2 - 4 * D))) / 2

        Coe_out = Coe /  np.sqrt(self.eta1)
        # if self.ch_setting.T_com_en == 1:
        #     eta_snr = self.ch_setting.T_snr
        #     if np.sqrt(self.eta1) * np.sqrt(eta_snr) > 1:
        #         Coe_out = Coe / np.sqrt(self.eta1)
        #     else:
        #         Coe_out = Coe * np.sqrt(eta_snr)
        # else:
        #     Coe_out = Coe / np.sqrt(max(self.eta1, 1))

        if self.unitary_en == 1:
            Coe_out[2] = -Coe_out[1].conj()
            Coe_out[3] = Coe_out[0].conj()

        return Coe_out

    def getCoePS(self, Coe):
        """
        Coe: 输入的系数矩阵，包含四个复数元素，是在量子密钥分发中使用的纠缠态或基矢的系数。
        """
        Coe_out = Coe * 1
        if self.unitary_en == 1:
            Coe_out[2] = -Coe_out[1].conj()
            Coe_out[3] = Coe_out[0].conj()

        return Coe_out

    def upd_vector_calc(self, tdErr, eqIn):
        """
        tdErr: 辅助信号与输入信号之间的差
        eqIn: 输入信号
        """
        tdTapNum=1
        # updIn = np.zeros((2, eqIn.shape[-1], tdTapNum), dtype=complex)
        updIn=eqIn
        # for p in range(2):
        #     updIn[p, :] = eqIn[p, :]


        # upd_vector = np.zeros((4, self.tdTapNum), dtype=complex)
        upd_vector = np.zeros((4, 1), dtype=complex)
        # upd_vector[0] = np.dot(tdErr[0, :], updIn[0, ...].conj())
        # upd_vector[1] = np.dot(tdErr[0, :], updIn[1, ...].conj())
        # upd_vector[2] = np.dot(tdErr[1, :], updIn[0, ...].conj())
        # upd_vector[3] = np.dot(tdErr[1, :], updIn[1, ...].conj())
        upd_vector[0] = np.dot(tdErr[0], updIn[0, ...].conj())
        upd_vector[1] = np.dot(tdErr[0], updIn[1, ...].conj())
        upd_vector[2] = np.dot(tdErr[1], updIn[0, ...].conj())
        upd_vector[3] = np.dot(tdErr[1], updIn[1, ...].conj())

        return upd_vector, updIn


# pip install --user numba==0.53.0
# @ jit(nopython=True)
def tdMIMO_Wupd(Coe, tdErr, tdIn, u):
    Coe[0, :] += u * np.dot(tdErr[0, :], tdIn[0, ...].conj())
    Coe[1, :] += u * np.dot(tdErr[0, :], tdIn[1, ...].conj())
    Coe[2, :] += u * np.dot(tdErr[1, :], tdIn[0, ...].conj())
    Coe[3, :] += u * np.dot(tdErr[1, :], tdIn[1, ...].conj())
    return Coe


def tdMIMO_Wupd_vector(Coe, upd_vector, u):
    """
    upd_vector: 更新系数
    u: 更新步长
    """
    Coe[0, :] += u * upd_vector[0]
    Coe[1, :] += u * upd_vector[1]
    Coe[2, :] += u * upd_vector[2]
    Coe[3, :] += u * upd_vector[3]
    return Coe

def tdMIMO_Run0(eqIn, Coe):
    """
      eqIn：输入信号矩阵。
      Coe：系数矩阵。
    """

    if eqIn.shape[-1] == 0:
        return eqIn

    if len(Coe.shape) == 1:
        Coe = Coe.reshape(4, 1)
    eqOut = np.zeros((eqIn.shape[0], 1), dtype=complex)
    # np.convolve don't support para 'same'
    eqOut[0, :] = np.convolve(eqIn[0], Coe[0]) + np.convolve(eqIn[1], Coe[1])
    eqOut[1, :] = np.convolve(eqIn[1], Coe[3]) + np.convolve(eqIn[0], Coe[2])
    # eqOut = np.zeros((eqIn.shape[0], eqIn.shape[-1] + Coe.shape[-1] - 1), dtype=complex)
    # # np.convolve don't support para 'same'
    # eqOut[0:] = np.convolve(eqIn[0], Coe[0]) + np.convolve(eqIn[1], Coe[1])
    # eqOut[1:] = np.convolve(eqIn[1], Coe[3]) + np.convolve(eqIn[0], Coe[2])
    # lenCoe = (Coe.shape[-1] - 1) // 2
    # if lenCoe > 0:
    #     eqOut = eqOut[:, lenCoe:-lenCoe]
    eqOut=np.squeeze(eqOut)
    return eqOut
# @ jit(nopython=True)
def tdMIMO_Run(eqIn, Coe):
    """
      eqIn：输入信号矩阵。
      Coe：系数矩阵。
    """

    if eqIn.shape[-1] == 0:
        return eqIn

    if len(Coe.shape) == 1:
        Coe = Coe.reshape(4, 1)

    eqOut = np.zeros((eqIn.shape[0], eqIn.shape[-1] + Coe.shape[-1] - 1), dtype=complex)
    # np.convolve don't support para 'same'
    eqOut[0, :] = np.convolve(eqIn[0, :], Coe[0, ::-1]) + np.convolve(eqIn[1, :], Coe[1, ::-1])
    eqOut[1, :] = np.convolve(eqIn[1, :], Coe[3, ::-1]) + np.convolve(eqIn[0, :], Coe[2, ::-1])
    lenCoe = (Coe.shape[-1] - 1) // 2
    if lenCoe > 0:
        eqOut = eqOut[:, lenCoe:-lenCoe]

    return eqOut