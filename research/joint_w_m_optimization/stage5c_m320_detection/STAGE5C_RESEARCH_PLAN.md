# Stage 5C 研究计划：M=320 全规模非合作检测实验准备

**分支** `research/joint-w-m-optimization` ｜ **基线 HEAD** `f8756a83503d36b530bedc26951a015ef9977968`
**本轮范围（准备，不启动正式 16603 条）**：① accelerated 设为生产默认 Sweep；② 独立 M=320 协议冻结；③ 独立 seed manifest；④ 可恢复并行 campaign runner；⑤ 独立分析脚本；⑥ H0/H1 并行 pilot；⑦ 资源/时间预算；⑧ 协议与实现测试。
**正式 campaign 须待作者 + ChatGPT 对 protocol 与 pilot 报告 Review 后启动。**

## 1. 保持的模型与算法语义

y=P_k X m+w；T=max_k max_{m∈Q^M}|m^H c_k|²/E_x；samplewise 搜索空间、未知整数时延、完整记录 Profile-ML、精确 QPSK Phase Sweep、B1 Safe BnB、GLRT 统计量与全局最优性认证**均不变**。H1 六模式仅为数据生成设置，非接收机先验；不固定段数/段长、不用真实切换边界、不近似替代精确。

## 2. 生产 Sweep 切换（已完成）

- `glrt_detect` 默认 `sweep_impl=PRODUCTION_DEFAULT_SWEEP="accelerated"`；`reference` 为显式回退；非法值在 `glrt_detect` 与 `solve_inner` 均 **ValueError**（不静默回退）。
- 运行时版本记录于 `inner_route_policy["sweep_impl_used"]`、`R13Result.sweep_impl`、`InnerResult.method`；accelerated counters 逐记录保存。
- 不重复 Stage 5B-C 完整验证、不重跑 81min 旧 H0 基准；仅生产回归确认默认切换不改变统计量/认证。

## 3. 独立协议（stage5c_m320_detection/）

N_calib=4603、N_test=3000、H1=6×6×250=9000，总 16603。五检测器复用 Stage 4A-R1 baselines。Bonferroni α_FW=0.05/5=0.01；p=0.001 最小 n=4603 ⇒ 4603 满足五检测器 family-wise 95%。p=0.05 与 p=0.001 分别校准；per-cell + family-wise 同报；严格 z>η；one-sided order-statistic tolerance bound；无效校准不退回经验分位数。协议冻结 SHA256=`8d1cd3ff…`（见 protocol.json）。

## 4. 种子与完整性

前缀 `stage5c_m320`（pilot 用 `stage5c_m320_pilot`）；root=int(sha256(identity)[:16],16) mod 2^63。16603 根种子唯一；h0calib/h0test 不相交；H0/H1 不相交；与 Stage 4B + M320 benchmark 种子无重叠；五 SeedSequence 子流顺序不变（复用生成器 import）；完整 seed manifest + 逐记录 y/x SHA256。

## 5. 并行与可恢复框架

ProcessPoolExecutor（Fraction 重计算，不用线程）；Windows spawn + 顶层 worker；每 worker 独立初始化/验证 R1.4.1 contract；无共享可变 GLRT 状态；BLAS 线程=1 防过度订阅；主进程统一写 checkpoint。H0 每 ≤25 条、H1 按 mode/SNR 分块；atomic tmp+replace；block SHA256 + protocol hash 绑定；中断恢复跳过已完成块；失败记录单独保留不丢批；重复运行不重算。

## 6. Pilot（非正式）

H0：4/8/16 workers ×≥2 批 ×(2w) 条；H1：6 SNR×6 模式×2=72 条。记录每条 wall、吞吐、CPU%、峰值 RSS、认证。pilot 种子独立、绝不进入正式统计。

## 7. 分析（独立 analysis.py，不改 Stage 4B analysis.py）

calibration（rank/η/achieved conf/per-cell+FW）；P_FA（独立 test，count/rate/exact 单双侧 CP CI/Wilson）；P_D/P_Miss（6 SNR 汇总 + 6 模式分层，95% CI）；配对 exact McNemar（GLRT-T vs MF/Energy/rho/Genie）+ Holm（36 SNR×mode 细胞/族）；恢复（delay acc/MAE、gauge SER、整帧、joint、无条件+条件于检出）；认证/账务/退化计数、运行时间分布、accelerated 调用次数与 counters。

## 8. 停止边界

本轮不生成正式 16603 条；不修改 Stage 4B 冻结协议/结果/checkpoint；不修改 GLRT/B1/Sweep 数学；不引入 Groupwise/近似预筛/重要抽样；不固定段数/段长；不传真实 segmentation；不改 TAES/main/PR#1。旧 reference 完整保留。

## 9. 最终结论（回答任务书 10 问）

1. **样本量/统计保证正确**：4603+3000+9000=16603；Bonferroni α_FW=0.01；p=0.001 最小 n=4603、p=0.05 最小 n=90；严格 z>η + one-sided tolerance bound。
2. **4603 达五检测器 family-wise 95%**：是（minimum_calibration_n(0.001,0.01)=4603，测试固化）。
3. **3000 test 足够**：是；p=0.001 时 0/3000 单侧 95% 上界≈0.00100，p=0.05 时 CI 半宽≈±0.008；0/3000≠真实 0。
4. **H1 与 Stage 4B 可比**：是，250/单元与 Stage 4B M=32 大预算单元一致。
5. **并行效率**：次线性（4/8/16→0.0216/0.0306/0.0388 rec/s）但正确，全 CERTIFIED_UNIQUE、0 失败、无过度订阅。
6. **最优 workers**：16（吞吐最高）；内存受限选 8。
7. **峰值内存/CPU**：w16 ~1.45 GB / ~85%，可承受（需 ≥2 GB 余量）。
8. **完整 16603 条预计**：w16 ≈59 h（~2.4 天）、w8 ≈75 h；H0 主导（~54 h）。
9. **断点续跑/完整性测试**：通过（resume 跳过已完成块、atomic+sha+protocol 绑定、失败保留、种子唯一/不相交/无重叠、篡改拒绝）。
10. **具备启动条件**：是（协议冻结、manifest、runner、analysis、pilot、测试、回归 6841 全过、默认 accelerated）。**待作者 + ChatGPT Review 授权后启动正式 campaign**；本轮不启动。