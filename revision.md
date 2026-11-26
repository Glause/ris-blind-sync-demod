# Part II · 第 1 轮 · 从脉压定位到回波建模

## 英文原文（新版正文）

A conventional matched filter tests the transmitted pulse as a template at each trial delay. Its output is a linear correlation, which can be computed by multiplying the spectrum of the received record by the conjugate of the reference spectrum and taking the inverse FFT with sufficient zero padding. For a delayed replica of the reference, the correlation peak indicates the pulse onset. Time-varying RIS reflection alters the waveform within the pulse. As a result, a search with the transmitted template alone can produce a weak or misplaced peak.

One way to account for this mismatch is to reconstruct the reflected waveform before evaluating its fit. At a supplied onset, this requires estimating the surface phase sequence and a complex gain from a single aligned window. If the onset is unknown, the reconstructed waveform must also be placed in the received record. We model this placement explicitly so that the quality of the reconstruction can be compared across delays.

## 中文对照

常规匹配滤波器在每个候选时延处用发射脉冲作为模板进行匹配。其输出是线性相关，可通过将接收记录的频谱乘以参考信号频谱的共轭，再进行逆 FFT 来计算。频域计算需留出足够的补零长度。当回波是参考信号的延时副本时，相关峰指示脉冲起点。时变 RIS 反射会改变脉冲内的波形，仅用发射信号作为模板搜索时，可能得到较弱的相关峰，峰的位置也可能出现偏差。

要在拟合时考虑这种失配，可以先重建反射波形。回波起点给定时，只需从一个对准的窗口估计表面的相位序列和复增益。起点未知时，还需要确定重建波形在接收记录中的位置。下面在观测模型中显式表示波形的位置，以便比较各候选时延下的重建质量。
