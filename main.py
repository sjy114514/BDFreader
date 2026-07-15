import mne

# 读取BDF文件
raw = mne.io.read_raw_bdf(r'D:\BDF_Recording\Recordings\shortch2.bdf', preload=True)

# 查看文件信息
print(raw.info)
print(f"采样率: {raw.info['sfreq']} Hz")
print(f"通道数: {len(raw.ch_names)}")
print(f"数据时长: {raw.times[-1]:.2f} 秒")

# ==== 第一部分：数据检查与预处理（绘图前的重要步骤）====
import mne
import numpy as np
import matplotlib.pyplot as plt

# 假设您已成功读取数据
# raw = mne.io.read_raw_bdf(r'your_file.bdf', preload=True)

# 1. 检查并确认通道类型
print("所有通道名称及类型:")
for idx, (ch_name, ch_type) in enumerate(zip(raw.ch_names, raw.get_channel_types())):
    print(f"  {idx:2d}: {ch_name:15} -> {ch_type}")

# 2. 【关键】为EEG通道设置电极位置（拓扑图必需）
# 如果您的11个通道中，前8个是EEG电极，需要为它们分配标准位置才能绘制拓扑图。
# 首先，创建一个标准的10-20系统蒙太奇
standard_montage = mne.channels.make_standard_montage('standard_1020')

# 然后，将标准位置映射到您的EEG通道上。
# 您需要根据您的导联帽实际佩戴位置，指定每个'Channel X'对应的标准电极名（如'Fp1', 'Cz'等）
# 以下是一个示例映射，您必须根据实际情况修改：
channel_mapping = {
    'Channel 1': 'Fp1',
    'Channel 2': 'Fp2',
    'Channel 3': 'C3',
    'Channel 4': 'C4',
    'Channel 5': 'T7',
    'Channel 6': 'T8',
    'Channel 7': 'O1',
    'Channel 8': 'O2',
    # 如果'Channel 9','10','11'是加速度计，则无需映射
}
# 应用重命名
raw.rename_channels(channel_mapping)
# 设置蒙太奇 (只对有标准位置的EEG通道生效)
raw.set_montage(standard_montage)

# ==== 第二部分：绘制时序图 (Raw Data Plot) ====
# 调整参数以适配您的11通道、92秒数据
fig = raw.plot(
    n_channels=11,  # 显示全部11个通道
    duration=10.0,  # 初始窗口宽度为10秒，可通过界面缩放调整
    scalings={'eeg': 'auto', 'misc': 0.01},  # 为EEG和加速度计设置合适的缩放比例
    show=True,  # 显示图形
    block=True,  # 在脚本中保持图形窗口打开
    title=f'OpenBCI原始数据 | 时长: {raw.times[-1]:.1f}s, 通道: {len(raw.ch_names)}',
    clipping=None  # 不裁剪时间轴边缘
)
# 在交互窗口中，按 '？' 键可以查看所有缩放、滚动快捷键。

# ==== 第三部分：绘制功率谱密度图 (Power Spectral Density) ====
# 计算并绘制频谱，重点关注0-50Hz
# 使用 `picks='eeg'` 只计算EEG通道的频谱，排除加速度计
psd_fig = raw.compute_psd(fmax=50, picks='eeg').plot(
    average=False,  # 显示所有通道的曲线，不平均
    amplitude=False,  # 显示功率谱密度 (dB/Hz)
    show=True,
    picks='data'  # 选择数据通道进行绘制
)
# 从图中可以检查各通道的噪声水平（如50Hz工频干扰）和信号质量。

# ==== 第四部分：绘制电极位置拓扑图 (Topoplot) ====
# 此图需要先完成上方的蒙太奇设置
try:
    # 绘制2D传感器位置
    raw.plot_sensors(show_names=True, title='电极位置 (2D)')
    # 也可以尝试绘制3D位置（需要pyvista环境）
    # raw.plot_sensors(ch_type='eeg', kind='3d', show=True)
except Exception as e:
    print(f"注意：无法绘制拓扑图，可能原因是电极位置未正确设置。错误信息: {e}")

# ==== 第五部分：基于事件的绘图（如果数据中包含标记）====
# 1. 首先检查并提取数据中已存在的事件标记
events, event_id = mne.events_from_annotations(raw)
if len(events) > 0:
    print(f"找到 {len(events)} 个事件标记。")
    print("事件ID与描述对应关系:", event_id)

    # 2. 绘制叠加了事件标记的时序图
    fig_with_events = raw.plot(
        events=events,
        event_color={v: f'C{i}' for i, v in enumerate(event_id.values())},  # 自动分配颜色
        n_channels=11,
        duration=10.0,
        show=True,
        block=True,
        title='原始数据与事件标记（彩色竖线）'
    )

    # 3. 根据事件分割数据，并绘制Epochs图像（例如，查看事件相关电位ERP的雏形）
    # 定义时间段（事件前0.2秒到事件后0.8秒）
    epochs = mne.Epochs(raw, events, event_id=event_id, tmin=-0.2, tmax=0.8, baseline=(None, 0), preload=True)
    # 绘制所有Epochs在某个通道上的叠加图像
    if 'Fp1' in raw.ch_names:  # 确保该通道存在
        epochs.plot_image(picks='Fp1', combine='mean', title='通道 Fp1 上的Epochs', show=True)
else:
    print("未在数据中找到事件标记。如需分析事件相关电位，请先根据实验日志添加标记。")

plt.show()  # 确保所有图形显示

