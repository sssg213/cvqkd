from numpy import ones
import numpy as np
import matplotlib.pyplot as plt

class PTCR:
    def __init__(self ):

        self.cr_en = 1
        self.crState = 1
        self.nBusOvr=0
        self.i_initCarrierIdx = 0
        self.freqPT =0e9
        self.busWidth=1
        self.fbaud=0.5e9
        # self.signalBuffer = np.zeros((2, frame_num), dtype=complex)
        # self.STP_buffer = np.zeros((2, frame_num), dtype=complex)
        # self.pn_ref_buffer = np.zeros((2, (1 + 2 * self.nBusOvr) * self.busWidth), dtype=complex)
        # self.idxOut = np.arange(-self.busWidth, 0)
        # self.pneBuffer = np.zeros((2, 10000),dtype=float)
        # self.ref_pneBuffer = np.zeros((2, 10000),dtype=float)


    def run(self, signal,Ts, STP,MIMO_train,DSP_symbols):
        ptInIdx = np.array([0, 1])
        ptIdx = np.array([0, 1])

        idxCarrier = np.arange(len(signal[0])+len(Ts[0])) + self.i_initCarrierIdx+1
        self.i_initCarrierIdx = idxCarrier[-1]
        pn_ref = np.zeros((2, STP.shape[-1]), dtype=complex)

        for p in range(2):
            carrier = np.exp(-1j * 2 * np.pi * idxCarrier * self.freqPT / self.fbaud)
            pn_ref[p, :] = STP[p, :] * np.conj(carrier)

        # self.signalBuffer = np.hstack((self.signalBuffer[:, self.busWidth:], signal))
        # self.STP_buffer = np.hstack((self.STP_buffer[:, self.busWidth:], STP))
        # self.pn_ref_buffer = np.hstack((self.pn_ref_buffer[:, self.busWidth:], pn_ref))   +2.486 + 1.585

        crOut = np.zeros_like(signal, dtype=complex)
        crTs = np.zeros_like(Ts, dtype=complex)
        phierr = np.zeros_like(Ts, dtype=complex)

        aa=np.zeros_like(STP, dtype=complex)
        aa[0] = np.exp(1j *(np.angle(pn_ref[0])))
        aa[1] = np.exp(1j * (np.angle(pn_ref[1]) ))
        bb =np.exp(1j *np.angle(Ts*np.conj(MIMO_train)))
        cc=np.exp(1j *np.angle(signal*np.conj(DSP_symbols)))

        # fig, (ax1, ax2,ax3) = plt.subplots(3, 1, layout='constrained')
        # ax1.scatter(np.real(aa[0]), np.imag(aa[0]))
        # ax2.scatter(np.real(bb[0]), np.imag(bb[0]))
        # ax3.scatter(np.real(cc[0]), np.imag(cc[0]))
        # ax1.set_ylim(-2, 2)
        # ax1.set_xlim(-2, 2)
        # ax2.set_ylim(-2, 2)
        # ax2.set_xlim(-2, 2)
        # ax3.set_ylim(-2, 2)
        # ax3.set_xlim(-2, 2)
        # plt.ylabel('p')
        # plt.xlabel('x')
        # plt.show()

        phierr = np.mean(np.angle(STP), axis=1)
        crOut[0, :] = signal[0, :] * np.exp(-1j * np.mean(cc[0]))
        crOut[1, :] = signal[1, :] * np.exp(-1j * np.mean(cc[1]))
        crTs[0, :] = Ts[0, :] * np.exp(-1j * np.mean(cc[0]))
        crTs[1, :] = Ts[1, :] * np.exp(-1j * np.mean(cc[1]))



        # if (self.cr_en == 1) and (self.crState == 1):
        #
        #     for p in range(2):
        #         crOut[p, :] = signal[p, :] * (
        #             np.exp(-1j * np.angle(pn_ref[p,-len(signal[0]):])))  # ph_referrence phase
        #         crTs[p, :] = Ts[p, :] * (
        #             np.exp(-1j * np.angle(pn_ref[p,0:len(Ts[0])])))
        #         aa= np.exp(1j * np.angle(MIMO_train[p]*Ts[p, :]))
        #         bb= np.exp(1j * np.angle(pn_ref[p,0:len(Ts[0])]))
        #         # plt.figure()
        #         # plt.scatter(np.real(aa), np.imag(aa))
        #         # plt.scatter(np.real(bb), np.imag(bb))
        #         # plt.ylabel('p')
        #         # plt.xlabel('x')
        #         # plt.ylim(-2, 2)
        #         # plt.xlim(-2, 2)
        #         # plt.title('Constellation of sended QAM Symbols')
        #         # plt.show()
        #
        #     phierr = pn_ref[:, 0:len(Ts[0])]
        #
        # else:
        #     crOut = signal

        return crOut, crTs,phierr
# class PSCR:
#     def __init__(self, sps):
#
#         self.sps = sps
#
#
#         self.deRot = np.zeros(2)
#         self.deRot_old = np.zeros(2)
#         self.en = 1
#         self.state = 0
#         self.mu = 0.1
#         self.mu_steady = 0.02
#
#
#     def run(self, sig,rxPilot,txPilot):
#
#         sig[0, :] *= np.exp(-1j * self.deRot[0])
#         sig[1, :] *= np.exp(-1j * self.deRot[1])
#
#         rxPilot[0] *= np.exp(-1j * self.deRot[0])
#         rxPilot[1] *= np.exp(-1j * self.deRot[1])
#         # self.phiErr = np.angle(np.sum(rxPilot * np.conj(txPilot), axis=1))
#         self.phiErr = np.sum(np.angle(rxPilot * np.conj(txPilot)), axis=1)
#         self.deRot_old = self.deRot * 1
#         self.deRot = self.deRot_old + self.phiErr * self.mu
#         # print(self.phiErr)
#         return sig, rxPilot,self.deRot, self.deRot_old, self.phiErr
#
#         # DFX
#
#         # if self.dfx_en * self.ch_setting.dfx_en_all == 1:
#         #     if self.dfx_cnt == self.dfx_save_len:
#         #         fig = plt.figure('POCR_DFX')
#         #         plt.plot(self.SNR_Pilot)
#         #         plt.legend(["pilot SNR"])
#         #
#         #         fig.tight_layout()
#         #         plt.pause(1)
#         #         plt.savefig(f'./simout/pocr_pilotSNR_dfx.jpg')
#         #
#         #         plt.close()


class PSCR:
    def __init__(self, sps):

        self.sps = sps


        self.deRot = np.zeros(2)
        self.deRot_old = np.zeros(2)
        self.en = 1
        self.state = 0
        self.mu = 0.05
        self.mu_steady = 0.02

    def run(self, sig, rxPilot, txPilot):
        # 创建输入的副本，避免就地修改
        sig_out = sig.copy()
        rxPilot_out = rxPilot.copy()

        sig_out[0, :] *= np.exp(-1j * self.deRot[0])
        sig_out[1, :] *= np.exp(-1j * self.deRot[1])

        rxPilot_out[0] *= np.exp(-1j * self.deRot[0])
        rxPilot_out[1, :] *= np.exp(-1j * self.deRot[1])

        # 使用旋转后的导频计算误差
        # self.phiErr = np.sum((np.angle(rxPilot * np.conj(txPilot))), axis=1)
        self.phiErr = np.sum(np.unwrap(np.angle(rxPilot_out) - np.angle(txPilot)), axis=1)
        # sig_out[0, :] *= np.exp(1j * self.phiErr[0])
        # sig_out[1, :] *= np.exp(1j * self.phiErr[1])
        # ... 你的原版phiErr计算可能需要检查，np.sum后再取angle更常见
        # self.phiErr = np.angle(np.sum(rxPilot_out * np.conj(txPilot), axis=1))
        self.deRot_old = self.deRot * 1
        # self.deRot = self.phiErr
        if self.deRot[0]==0:
            self.deRot = self.phiErr/(len(rxPilot[0,:]))
        else:
            self.deRot = self.deRot_old + self.phiErr * self.mu

        return sig_out, rxPilot_out, self.deRot, self.deRot_old, self.phiErr



class CrPne:
    """
        modified for QKD
        lizibin, 617043, 2024.1.18, v2.0
    """

    # pilot symbols in one period are used to estimate one average phase.
    # one default clk delay (phase interpolation)

    def __init__(self, Nch, busWidth, sps, Frame, fifo):
        self.fifo = fifo
        self.Nch = Nch
        self.busWidth = busWidth
        self.sps = sps
        self.Frame = Frame
        self.mod = Frame.mod
        self.pneEn = zeros(self.Nch)
        self.pneEn[:] = 1
        self.pneState = zeros(self.Nch)

        self.nPrdPerBus = self.busWidth // self.fifo.period  # period number per buswidth
        self.ps_per_clk = int(self.nPrdPerBus * self.fifo.numPilot)  # ps number per buswidth

        self.nPneAvg = 3  # average phase noise estimated in one period
        self.nPneAvgOvr = (self.nPneAvg - 1) // 2
        # number of overlap buswidth since phase average and interpolation
        if self.nPrdPerBus > 0:
            self.nBusOvr = int(self.nPneAvgOvr / self.nPrdPerBus) + (np.mod(self.nPneAvgOvr, self.nPrdPerBus) != 0)
        else:
            self.nBusOvr = 1
        self.buf_clk_num = 30
        self.phi_intrp_buf = np.zeros((2, self.busWidth * self.buf_clk_num, self.Nch), dtype=complex)
        self.pneDataBuf = zeros((2, self.busWidth * self.buf_clk_num, self.Nch), dtype=complex)
        self.freqRotBuf = zeros((self.busWidth * self.buf_clk_num, self.Nch), dtype=complex)
        self.phiErrBuf = zeros((2, self.nPrdPerBus * self.buf_clk_num, self.Nch), dtype=complex)
        self.phi_avg_buf = ones((2, self.nPrdPerBus * self.buf_clk_num, self.Nch), dtype=complex)

        self.deRot = zeros((2, self.busWidth, self.Nch), dtype=complex)
        self.freqRot = zeros(self.Nch)
        self.lastPhi = zeros(self.Nch)
        self.muClofo = ones(self.Nch) * 1e-2 * 0
        self.muFlofo = ones(self.Nch) * 1e-3 * 0
        self.psPos = np.reshape(self.Frame.psIdx, (-1, self.busWidth))
        self.PilotSeq = self.Frame.PilotSeq

        self.intrpMode = 1  # 1: intrp,  0: half repeat, else: repeat
        self.busDly = 0

        self.pn_add_tmp = 0

    def phiIntrp(self, pne, space, shift=0, mode=1):
        """
            modified for QKD
            lizibin, 617043, 2024.1.18, v2.0
        """
        pne1 = pne[0]
        pne2 = pne[1]
        if mode == 1:  # intrp
            delta = np.conj(pne1) * pne2
            deltaPhi = np.angle(delta) / space
            intrpPhi = (np.arange(space) - shift) * deltaPhi
            pneOut = pne1 * np.exp(1j * intrpPhi)
        elif mode == 0:  # half repeat
            pne1 = np.exp(1j * np.angle(pne[0] + pne[1]))
            pneOut = np.repeat(pne1, space)
        else:
            pne1 = np.exp(1j * np.angle(pne[0]))
            pneOut = np.repeat(pne1, space)

        return pneOut

    def run(self, crIn, chIdx, freqErrTs, freqErrPs, clkCnt, clk):
        """
            Pilot only Carry Recovery for QKD
            lizibin, 617043, 2024.1.18, v2.0
        """

        ##
        if 0:
            phi_tmp = np.random.randn(crIn.shape[-1]) * np.sqrt(2 * np.pi * 2 * 10e3 / self.sps.fbaud) * 1
            phi_add = np.cumsum(phi_tmp) + self.pn_add_tmp
            self.pn_add_tmp = phi_add[-1] * 1
            crIn = crIn * np.exp(1j * phi_add)

        pneOut = zeros((2, self.busWidth), dtype=complex)

        # cr LOFO contrl
        phi = self.lastPhi[chIdx] + self.freqRot[chIdx] * np.arange(1, self.busWidth + 1) / self.sps.fbaud
        rotPhi = np.exp(1j * 2 * np.pi * phi)

        self.lastPhi[chIdx] = phi[-1]
        self.freqRot[chIdx] -= (freqErrTs[chIdx] * self.muClofo[chIdx] + freqErrPs[chIdx] * self.muFlofo[chIdx])

        crInRot = zeros((2, self.busWidth), dtype=complex)
        crInRot[0, :] = crIn[0, :] * rotPhi
        crInRot[1, :] = crIn[1, :] * rotPhi
        self.pneDataBuf[:, :, chIdx] = np.hstack((self.pneDataBuf[:, self.busWidth:, chIdx], crInRot))
        self.freqRotBuf[:, chIdx] = np.hstack((np.squeeze(self.freqRotBuf[self.busWidth:, chIdx]), np.conj(rotPhi)))

        idx = np.arange(self.busWidth) + (clkCnt * self.fifo.mimosplitRatio + clk) * self.busWidth
        idx = np.mod(idx, self.Frame.frameLen)
        idxOut = np.arange(-self.busWidth, 0) - (1 + self.nBusOvr) * self.busWidth

        if (self.pneEn[chIdx] == 1) & (self.pneState[chIdx] == 1):
            # phase error
            psPos = self.Frame.psIdx[idx]
            PilotSeq = self.Frame.txFrame[:, idx]

            psDataX = crInRot[0, psPos == True]
            psDataY = crInRot[1, psPos == True]
            psX = PilotSeq[0, psPos == True]
            psY = PilotSeq[1, psPos == True]

            phiErrX = psDataX * np.conj(np.squeeze(psX))
            phiErrY = psDataY * np.conj(np.squeeze(psY))

            phiErrPrd = np.zeros((2, self.nPrdPerBus), dtype=complex)
            for k in range(self.nPrdPerBus):
                idxErr = np.arange(self.fifo.numPilot) + k * self.fifo.numPilot
                phiErrPrd[0, k] = np.sum(phiErrX[idxErr])
                phiErrPrd[1, k] = np.sum(phiErrY[idxErr])

            self.phiErrBuf[0, :, chIdx] = np.hstack(
                (np.squeeze(self.phiErrBuf[0, self.nPrdPerBus:, chIdx]), phiErrPrd[0]))  # bufLen=busWidth*3, output mid
            self.phiErrBuf[1, :, chIdx] = np.hstack(
                (np.squeeze(self.phiErrBuf[1, self.nPrdPerBus:, chIdx]), phiErrPrd[1]))  # delay 1 clk for PNE avg

            # phase error average, one clk delay
            ph_avg = np.zeros((2, self.nPrdPerBus), dtype=complex)
            avgWin = np.arange(-self.nPneAvgOvr, self.nPneAvgOvr + 1)
            for k in range(self.nPrdPerBus):
                ph_avg[0, k] = np.mean(self.phiErrBuf[0, avgWin + k - self.nPrdPerBus * (self.nPneAvgOvr + 1), chIdx])
                ph_avg[1, k] = np.mean(self.phiErrBuf[1, avgWin + k - self.nPrdPerBus * (self.nPneAvgOvr + 1), chIdx])
            self.phi_avg_buf[:, :, chIdx] = np.hstack((self.phi_avg_buf[:, self.nPrdPerBus:, chIdx], ph_avg))

            # phase interpolation, one clk delay
            intrpPhi = np.zeros((2, self.busWidth), dtype=complex)
            for k in range(self.nPrdPerBus):
                intrpWin = np.arange(2)
                idxIntrp = np.arange(self.fifo.period) + k * self.fifo.period
                intrpShift = (self.fifo.numPilot - 1) / 2
                intrpPhi[0, idxIntrp] = self.phiIntrp(
                    np.exp(1j * np.angle(self.phi_avg_buf[0, intrpWin + k - 2 * self.nPrdPerBus, chIdx])),
                    self.fifo.period, intrpShift, self.intrpMode)
                intrpPhi[1, idxIntrp] = self.phiIntrp(
                    np.exp(1j * np.angle(self.phi_avg_buf[1, intrpWin + k - 2 * self.nPrdPerBus, chIdx])),
                    self.fifo.period, intrpShift, self.intrpMode)

            self.phi_intrp_buf[:, :, chIdx] = np.hstack((self.phi_intrp_buf[:, self.busWidth:, chIdx], intrpPhi))
            intrpPhiX = self.phi_intrp_buf[0, idxOut + self.busWidth * (1 + self.nBusOvr), chIdx]
            intrpPhiY = self.phi_intrp_buf[1, idxOut + self.busWidth * (1 + self.nBusOvr), chIdx]

            pneOut[0, :] = self.pneDataBuf[0, idxOut, chIdx] * np.conj(intrpPhiX)
            pneOut[1, :] = self.pneDataBuf[1, idxOut, chIdx] * np.conj(intrpPhiY)

            # pneOut[0, :] = self.pneDataBuf[0, idxOut, chIdx] * np.exp(-1j * np.angle(self.phiErrBuf[0, -(2+self.nBusOvr), chIdx]))
            # pneOut[1, :] = self.pneDataBuf[1, idxOut, chIdx] * np.exp(-1j * np.angle(self.phiErrBuf[1, -(2+self.nBusOvr), chIdx]))
            # pneOut[0, :] = self.pneDataBuf[0, idxOut, chIdx] * np.exp(-1j * np.angle(self.phi_avg_buf[0, -(1 + self.nBusOvr), chIdx]))
            # pneOut[1, :] = self.pneDataBuf[1, idxOut, chIdx] * np.exp(-1j * np.angle(self.phi_avg_buf[1, -(1 + self.nBusOvr), chIdx]))

            self.deRot[0, :, chIdx] = np.squeeze(self.freqRotBuf[idxOut, chIdx]) * intrpPhiX
            self.deRot[1, :, chIdx] = np.squeeze(self.freqRotBuf[idxOut, chIdx]) * intrpPhiY

        else:

            pneOut = self.pneDataBuf[:, idxOut, chIdx]
            self.deRot[0, :, chIdx] = np.squeeze(self.freqRotBuf[idxOut, chIdx])
            self.deRot[1, :, chIdx] = np.squeeze(self.freqRotBuf[idxOut, chIdx])

        return pneOut

    def run_test(self, crIn, chIdx, freqErrTs, freqErrPs, clkCnt, clk):
        """
            Pilot only Carry Recovery for QKD
            lizibin, 617043, 2024.1.18, v2.0
        """
        pneOut = zeros((2, self.busWidth), dtype=complex)

        # cr LOFO contrl
        phi = self.lastPhi[chIdx] + self.freqRot[chIdx] * np.arange(1, self.busWidth + 1) / self.sps.fbaud
        rotPhi = np.exp(1j * 2 * np.pi * phi)

        self.lastPhi[chIdx] = phi[-1]
        self.freqRot[chIdx] -= (freqErrTs[chIdx] * self.muClofo[chIdx] + freqErrPs[chIdx] * self.muFlofo[chIdx])

        crInRot = zeros((2, self.busWidth), dtype=complex)
        crInRot[0, :] = crIn[0, :] * rotPhi
        crInRot[1, :] = crIn[1, :] * rotPhi
        self.pneDataBuf[:, :, chIdx] = np.hstack((self.pneDataBuf[:, self.busWidth:, chIdx], crInRot))
        self.freqRotBuf[:, chIdx] = np.hstack((np.squeeze(self.freqRotBuf[self.busWidth:, chIdx]), np.conj(rotPhi)))

        idx = np.arange(self.busWidth) + (clkCnt * self.fifo.mimosplitRatio + clk) * self.busWidth
        idx = np.mod(idx, self.Frame.frameLen)
        idxOut = np.arange(-self.busWidth, 0) - (2 + self.busDly) * self.busWidth * 0

        if (self.pneEn[chIdx] == 1) & (self.pneState[chIdx] == 1):
            # phase error
            psPos = self.Frame.psIdx[idx]
            PilotSeq = self.Frame.txFrame[:, idx]

            psDataX = crInRot[0, psPos == True]
            psDataY = crInRot[1, psPos == True]
            psX = PilotSeq[0, psPos == True]
            psY = PilotSeq[1, psPos == True]

            phiErrX = psDataX * np.conj(np.squeeze(psX))
            phiErrY = psDataY * np.conj(np.squeeze(psY))

            phiErrPrd = np.zeros((2, self.nPrdPerBus), dtype=complex)
            intrpPhiX = np.zeros(self.busWidth, dtype=complex)
            intrpPhiY = np.zeros(self.busWidth, dtype=complex)
            for k in range(self.nPrdPerBus):
                idxErr = np.arange(self.fifo.numPilot) + k * self.fifo.numPilot
                phiErrPrd[0, k] = np.sum(phiErrX[idxErr])
                phiErrPrd[1, k] = np.sum(phiErrY[idxErr])
                idxPhi = np.arange(self.fifo.period) + k * self.fifo.period
                intrpPhiX[idxPhi] = ones(self.fifo.period) * np.exp(1j * np.angle(phiErrPrd[0, k]))
                intrpPhiY[idxPhi] = ones(self.fifo.period) * np.exp(1j * np.angle(phiErrPrd[1, k]))

            self.phiErrBuf[0, :, chIdx] = np.hstack(
                (np.squeeze(self.phiErrBuf[0, self.nPrdPerBus:, chIdx]), phiErrPrd[0]))  # bufLen=busWidth*3, output mid
            self.phiErrBuf[1, :, chIdx] = np.hstack(
                (np.squeeze(self.phiErrBuf[1, self.nPrdPerBus:, chIdx]), phiErrPrd[1]))  # delay 1 clk for PNE avg

            pneOut[0, :] = self.pneDataBuf[0, idxOut, chIdx] * np.conj(intrpPhiX)
            pneOut[1, :] = self.pneDataBuf[1, idxOut, chIdx] * np.conj(intrpPhiY)

            # pneOut[0, :] = self.pneDataBuf[0, idxOut, chIdx]
            # pneOut[1, :] = self.pneDataBuf[1, idxOut, chIdx]

            self.deRot[0, :, chIdx] = np.squeeze(self.freqRotBuf[idxOut, chIdx]) * intrpPhiX
            self.deRot[1, :, chIdx] = np.squeeze(self.freqRotBuf[idxOut, chIdx]) * intrpPhiY

        else:

            pneOut = self.pneDataBuf[:, idxOut, chIdx]
            self.deRot[0, :, chIdx] = np.squeeze(self.freqRotBuf[idxOut, chIdx])
            self.deRot[1, :, chIdx] = np.squeeze(self.freqRotBuf[idxOut, chIdx])

        return pneOut


class NCO:
    def __init__(self, sps, fifo, ch_setting):
        self.sps = sps
        self.fifo = fifo
        self.ch_setting = ch_setting
        self.fbaud = sps.fbaud
        self.ncoFrq = -0.4e6 * 0
        self.mu = 2e-2
        self.mu_steady = 5e-3
        self.cnt = 0
        self.cnt_steady = 80
        self.lastPhi = 0
        self.state = 0
        self.en = 0

    def run(self, sigIn, ptIn, freqErr=0, flag=0):
        rotPhi = np.arange(1, sigIn.shape[-1] + 1) / self.fbaud * self.ncoFrq + self.lastPhi
        self.lastPhi = rotPhi[-1]

        sigIn *= np.exp(1j * 2 * np.pi * rotPhi)
        ptIn *= np.exp(1j * 2 * np.pi * rotPhi)

        if (self.en == 1) & (self.state != 0) & (flag > 0):
            self.frqUpd(freqErr)

        return sigIn, ptIn

    def frqUpd(self, lofoe):
        self.ncoFrq = self.ncoFrq - self.mu * lofoe
        self.cnt += 1
        if self.cnt == self.cnt_steady:
            print('NCO switched to steady mode.')
            self.mu = self.mu_steady
            self.state = 2