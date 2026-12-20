"""对 26 km、2 sps 前端缓存进行等长窗口定时观测核查。只读，不调用或变更闭环接收机。
在项目根目录运行。标准输出为逐记录 CSV，汇总信息写至 stderr。
本脚本用已有前端波形核查绪论中的观测条件，不用于替代正式接收机的运行结果。
对于 sp2 注入，误差指同条波形上相对未注入估计的变化量减去新增 ppm。
依赖 NumPy。两个固定窗口均不访问 Alice 符号值，使用已有帧起点及分块信息。
"""
from pathlib import Path
import csv
import sys
import numpy as np

BLOCK = 256                    # 符号周期
SPS = 2
WINDOW = 128                   # 连续的实际符号周期数
STARTS = (0, 80)               # 0-127 含训练时段，80-207 为数据区内部，均为零基编号
GROUP_BLOCKS = 128
GROUPS = 18
ROLL_OFF = 0.30
DELTA_PPM = 0.28
ROOT = Path(__file__).resolve().parents[2] / "final" / "cache"
N_BLOCKS = GROUPS * GROUP_BLOCKS
SAMPLES = N_BLOCKS * BLOCK * SPS

def make_interpolator():
    # 以整段观测中心为基准。两个方向分别对原波形施加附加频差。
    # 33 抽头 Kaiser 加窗 sinc，单位直流增益。两个方向使用完全相同的滤波器表。
    radius, scale = 16, 16384
    grid = np.arange(-scale//2, scale//2+1) / scale
    taps = np.arange(-radius, radius+1)
    h = np.sinc(grid[:,None]-taps[None,:]) * np.kaiser(taps.size, 9)
    h = h/h.sum(axis=1,keepdims=True)
    t = np.arange(SAMPLES)-(SAMPLES-1)/2
    lut = {}
    for e in (-DELTA_PPM, DELTA_PPM):
        shift = (1/(1+e*1e-6)-1)*t
        if np.max(abs(shift)) >= .5:
            raise ValueError("附加频差超出本核查的分数内插区间")
        lut[e] = (np.rint(shift*scale).astype(np.int32)+scale//2)
    def at(x,ppm):
        # 两端各保留至少一个整块。不填补真实波形边缘。
        y = x[BLOCK*SPS-radius : BLOCK*SPS+SAMPLES+radius]
        if not ppm:
            return y[radius:-radius]
        v = np.lib.stride_tricks.sliding_window_view(y, len(taps))
        out = np.empty(SAMPLES,dtype=np.complex128)
        for start in range(0,SAMPLES,16384):
            sl = slice(start, start+16384)
            out[sl] = np.einsum('ij,ij->i',v[sl],h[lut[ppm][sl]])
        return out
    return at

def estimate(wave, start):
    # 采用项目 godard_nco_lagrange.py 的 2 sps 频域相关定义。这里仅开环、固定窗。
    blocks = wave.reshape(N_BLOCKS,SPS*BLOCK)
    win = blocks[:,start*SPS:(start+WINDOW)*SPS]
    n = WINDOW*SPS
    bins = np.fft.fft(win, axis=1) / np.sqrt(n)
    bw = round(ROLL_OFF*n/4)
    offsets = np.arange(-bw,bw+1)
    upper, lower = n//4+offsets, (-n//4+offsets)%n
    c = np.mean(np.conj(bins[:,upper])*bins[:,lower],axis=1)
    avg = c.reshape(GROUPS,GROUP_BLOCKS).mean(axis=1)
    ui = np.unwrap(np.angle(avg))/(2*np.pi)
    centres = np.arange(N_BLOCKS)*BLOCK + start + (WINDOW-1)/2
    t = centres.reshape(GROUPS,GROUP_BLOCKS).mean(axis=1)
    slope, b = np.polyfit(t,ui,1)
    residual = ui - slope*t - b
    return float(slope*1e6),float(np.sqrt(np.mean(residual**2)))

def run():
    at = make_interpolator()
    rows = []
    shifts = []
    for batch in (1,2):
        for i in range(1,21):
            name = f'sp{batch*100+i:03d}'
            p = ROOT/f'sp{batch}_baseband_2sps'/f'{name}_10000000_1200000.npy'
            x = np.load(p,mmap_mode='r',allow_pickle=False)
            if x.shape != (1200000,) or not np.isfinite(x).all():
                raise ValueError(str(p))
            # 对所有完整的 256 符号块做样本能量统计，不以最大功率选窗。
            raw = x[:x.size//512*512].reshape(-1,512)
            share = float((abs(raw[:,:64])**2).sum()/(abs(raw)**2).sum())
            for extra in ((0.,-DELTA_PPM,+DELTA_PPM) if batch==2 else (0.,)):
                wave = at(x,extra)
                a,ar = estimate(wave,STARTS[0])
                b,br = estimate(wave,STARTS[1])
                if not extra:
                    a0,b0 = a,b
                    for pos in (64, 80, 96):
                        alt = estimate(wave, pos) if pos != STARTS[1] else (b,br)
                        shifts.append((batch,pos,alt[0],alt[1],ar))
                rows.append(dict(capture=name, added_ppm=extra, first32_energy_fraction=share,
                                 mixed_window_slope_ppm=a, data_window_slope_ppm=b,
                                 mixed_fit_rms_ui=ar, data_fit_rms_ui=br,
                                 mixed_increment_error_ppm=(a-a0)-extra if extra else '',
                                 data_increment_error_ppm=(b-b0)-extra if extra else ''))
    writer=csv.DictWriter(sys.stdout,fieldnames=list(rows[0]),lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
    for tag in (1,2):
        for pos in (64,80,96):
            vs = np.array([s[2:] for s in shifts if s[:2] == (tag,pos)])
            print('CHECK',tag,pos,len(vs),float(np.median(vs[:,0])),float(np.median(vs[:,1])),
                  int((vs[:,1]>vs[:,2]).sum()),file=sys.stderr)
    for batch in ['sp1','sp2']:
        for extra in (0.,-DELTA_PPM,DELTA_PPM):
            use=[r for r in rows if r['capture'].startswith(batch) and r['added_ppm']==extra]
            if not use: continue
            print('SUMMARY',batch,extra,len(use),file=sys.stderr)
            for key in list(rows[0])[2:]:
                if use[0][key]=='':continue
                v=np.array([r[key] for r in use])
                print(key,'min median max medianabs',*(format(a,'.9g') for a in
                       (v.min(),np.median(v),v.max(),np.median(abs(v)))),file=sys.stderr)

if __name__=='__main__':
    run()
