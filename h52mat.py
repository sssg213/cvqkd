import os
import h5py
import numpy as np
from scipy.io import savemat
from pathlib import Path

# 清空变量（Python中不需要clear,clc）
# 设置NumPy显示格式
np.set_printoptions(precision=15)

# 输入数据
file_path = str(Path(__file__).resolve().parent / '26')  # 输入数据路径

# 读取所有.h5文件
h5_files = sorted([f for f in os.listdir(file_path) if f.endswith('.h5')])

# 文件数目
num_files = len(h5_files)

# 处理每个文件
for i, file_name in enumerate(h5_files):
    # 完整文件路径
    full_path = os.path.join(file_path, file_name)

    # 读取HDF5文件
    with h5py.File(full_path, 'r') as f:
        # 读取通道1和通道2的波形数据
        channel1_data = f['/Waveforms/Channel 2/Channel 2Data'][:]
        channel2_data = f['/Waveforms/Channel 3/Channel 3Data'][:]

        # 读取Y轴相关信息（通道1）
        y_origin1 = f['/Waveforms/Channel 2'].attrs['YOrg']
        y_increment1 = f['/Waveforms/Channel 2'].attrs['YInc']

        # 计算通道1的实际信号值
        channel1_volts = y_origin1 + channel1_data.astype(float) * y_increment1

        # 读取Y轴相关信息（通道2）
        y_origin2 = f['/Waveforms/Channel 3'].attrs['YOrg']
        y_increment2 = f['/Waveforms/Channel 3'].attrs['YInc']

        # 计算通道2的实际信号值
        channel2_volts = y_origin2 + channel2_data.astype(float) * y_increment2

    # 转置（如果需要）
    channel1_volts = channel1_volts.flatten()
    channel2_volts = channel2_volts.flatten()

    # 构造新的.mat文件名
    base_name = file_name[:-3]  # 去掉.h5扩展名
    new_file_name1 = f'{base_name}_ch1.mat'
    new_file_name2 = f'{base_name}_ch2.mat'

    # 保存为.mat文件
    savemat(os.path.join(file_path, new_file_name1),
            {'channel1_volts': channel1_volts})
    savemat(os.path.join(file_path, new_file_name2),
            {'channel2_volts': channel2_volts})

    # 打印当前处理的文件
    print(f'Current h5 file: {file_name}')

print('Processing completed!')
