# Stage 5C 冻结实验协议（M=320/N=3200，独立于 Stage 4B）

**协议 SHA256** `8d1cd3ff730f64b61279fa493f1668042d3afcf5fed75a941b0aef23b364cfd9`（`results/protocol.json`，运行前冻结；`load_frozen_protocol` 校验哈希，篡改即拒绝）。
**独立目录** `stage5c_m320_detection/`；不修改 Stage 4B 冻结 protocol/manifest/checkpoint/结果。

## 1. 几何与接收机

M=320, N=3200, L=N−M+1=2881。接收机 samplewise（S=I_M, B=M），仅获 y 与 x；未知整数时延；完整记录 Profile-ML；精确 QPSK Phase Sweep（生产默认 accelerated）；B1 Safe BnB；GLRT T=max_k max_m |m^H c_k|²/E_x。H1 六模式仅为生成设置。

## 2. 样本量（冻结）

| 集合 | 数量 | 说明 |
|---|---|---|
| H0 calibration | **4603** | 五检测器 family-wise 95% @ p=0.001 |
| H0 independent test | **3000** | 与 calib 完全不同种子身份 |
| H1 | **9000** | 6 模式 × 6 SNR × 250 |
| 总计 | **16603** | |

SNR 网格 {−4,−2,0,2,4,8} dB；模式 {uniform_short, uniform_medium, uniform_long, nonuniform, random_blocks, samplewise}。

### 2.1 Calibration 样本量数学

五检测器、单一几何 ⇒ 每目标 P_FA 的 Bonferroni α_FW = 0.05/5 = **0.01**。
one-sided order-statistic tolerance bound：取最小秩 r 使 P(Bin(n,1−p) ≥ r) ≤ α；存在任何秩的最小 n 为 ceil(log α / log(1−p))。
- p=0.001, α=0.01：ceil(log 0.01 / log 0.999) = **4603**。
- p=0.05, α=0.01：ceil(log 0.01 / log 0.95) = 90。
故 N_calib=4603 ≥ max(4603, 90)，**足以支持每个目标 P_FA 下五检测器 family-wise 95% 校准置信**。每检测器独立阈值、共享同一批 H0；p=0.05 与 p=0.001 分别校准；per-cell 与 family-wise 同报；严格 z>η；无效校准（INSUFFICIENT）不退回经验分位数。

### 2.2 H0 test 3000 的充分性

3000 独立 test 用于实测 P_FA 与 exact CI：p=0.001 时期望虚警 ~3，0/3000 的单侧 95% 上界 = 1−0.05^(1/3000) ≈ 0.00100，可区分"≤0.001"与明显超标；p=0.05 时期望 ~150，CI 半宽 ~±0.008，足以验证校准目标。**0/3000 不代表真实 P_FA=0**（报告 exact 上界）。3000 与 Stage 4B 的 test 规模一致，便于跨阶段比较。

### 2.3 H1 与 Stage 4B 可比性

Stage 4B 在 M=32 每 mode/SNR 用 250；本阶段 M=320 沿用 **250/单元**（6×6×250=9000），与 Stage 4B 的 M=32 大预算单元**样本量一致**，配对 McNemar 的 discordant 分辨率可比。M=320 整帧恢复难度更高，250/单元对整帧率的 CI 半宽 ~±0.03（p≈0.5 时），属描述性+配对检验可接受范围；不据此做强显著性断言超出样本支撑。

## 3. 检测器（复用，不重新设计）

matched_filter、energy_detector、glrt_T、glrt_rho、genie_phase_aware（Stage 4A-R1 baselines 与统计量定义）。所有检测器在**完全相同**的 H1 记录上配对比较；genie 仅用真实序列作 side-info 于其自身统计量，不进入 GLRT。

## 4. 种子与完整性

前缀 `stage5c_m320`；identity：`…|h0calib|i`、`…|h0test|i`、`…|h1|mode|snr|rep`；root=int(sha256[:16],16) mod 2^63。
校验：16603 唯一；h0calib∩h0test=∅；(h0calib∪h0test)∩h1=∅；与 Stage 4B all_seeds_flat + M320 benchmark 种子交集=∅；pilot 前缀 `stage5c_m320_pilot` 独立。五子流 [segmentation,state,delay,gain,noise] 顺序不变（复用 h0_record/h1_record/lfm_reference，import 不修改）。manifest 存全部根种子；逐记录 y/x SHA256 存 checkpoint。

## 5. 分析计划（独立 analysis.py）

- Calibration：每 detector×target 的 rank、η、achieved confidence、per-cell status、family-wise status。
- P_FA：独立 test 的 false-alarm count、P_FA、exact 单侧+双侧 Clopper–Pearson CI、Wilson（辅助）、是否达标、退化/认证失败。
- P_D/P_Miss：6 SNR 汇总 + 6 模式分层 ×5 检测器，95% CI。
- 配对：GLRT-T vs {MF, Energy, rho, Genie}，exact McNemar；检验族=36 (SNR×mode) 细胞/族，Holm 校正；不只看边际差。
- 恢复：delay accuracy/MAE、gauge-aligned SER、whole-frame、joint、无条件+条件于检出（M=320 整帧必报）。
- 认证/复杂度：CERTIFIED_UNIQUE/TIED_MIN_K/UNRESOLVED、degenerate、账务违反、T-norm 边界违反、每条 wall-clock、H0/H1 各 SNR 运行时间分布、accelerated 调用次数与 counters。

## 6. 冻结纪律

协议在正式数据生成前冻结并计 SHA256；**不得**据 pilot 调整 SNR/目标 P_FA/样本量/检测算法。pilot 数据非正式、不混入。