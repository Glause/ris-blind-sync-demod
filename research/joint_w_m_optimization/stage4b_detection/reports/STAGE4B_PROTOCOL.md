# Stage 4B 预注册实验协议（运行前冻结）

**分支** `research/joint-w-m-optimization` ｜ **基线 HEAD** `112c83a8bd2780ac3d09c18dc17e466b4ec58942`
**协议文件** `results/stage4b_protocol.json`
**协议 SHA256** `89996c18a1d7323aa25e0f5244eb497beb0be14dcd806f657dd39f103df967d4`
**状态** 已在生成任何记录**之前**冻结并哈希；campaign 从冻结协议读取配置，运行后不得更改。

> 本文件是预注册（pre-registration）。SNR 网格、几何、样本量、目标 P_FA、种子派生与分析计划在运行前全部定死。
> **不根据 test 结果调整阈值或算法参数。** 复用 Stage 4A-R1 的生成器/认证求解器/基线/标定（import，不改算法）。

---

## 1. 研究问题

**在相同虚警率下，非合作 GLRT 是否比传统 LFM 匹配滤波与非相干能量检测更容易发现 RIS 调制目标？**

并分辨 Stage 4A-R1 的意外观察：M=32 时能量检测器与 GLRT 相当甚至更好（当时每 SNR 格仅 12 条 H1，区间大量重叠，不足以定论）。

## 2. 前置与边界

- 作者"验收通过"确认 Stage 4A/4A-R1 审查与 R2 前置已满足；本轮据此进入 4B。
- 只在 `research/joint-w-m-optimization`；不改 main/TAES/PR#1/expp-i-ii-window-search。
- 不覆盖 Stage 1–3A、R1–R1.4.1、原 Stage 4A/4A-R1 的代码/报告/结果。
- 文献结论归 ChatGPT 的 R2，本轮不做。
- 复用 `stage4_detection_r1`：`simulation`（SeedSequence 五独立子流）、`glrt`（R1.4.1 认证）、`baselines`（五统计量）、`threshold_calibration`（容忍界）。**不改任何算法、统计量、门限规则。**

## 3. 冻结配置

| 项 | 值 |
|---|---|
| 几何 | M∈{8,16,32} × N/M∈{3,5} → (8,24),(8,40),(16,48),(16,80),(32,96),(32,160) |
| SNR 网格 (dB) | **{-4,-2,0,+2,+4,+8}**（过渡区加密） |
| 调制模式 | uniform_short(2), uniform_medium(4), uniform_long(8), nonuniform, random_blocks, samplewise（6 种，沿用 R1，后两者已真正不同） |
| H1 重复/模式 | M=32：**250**；M=8/16：**60** |
| H0 校准/几何 | n_calib = **3000** |
| H0 测试/几何 | n_test = **3000**（独立 seed 身份） |
| 目标 P_FA | **0.05 与 0.001** |
| 置信水平 | 0.95（per detector/geometry/target） |
| σ² | 1.0 |
| 增益 | 复增益，随机公共相位 |
| 接收机模型 | samplewise S=I_M, B=M（无 segmentation 参数） |
| 标定方法 | 单侧次序统计量容忍界（分布无关，R1） |

**SNR 网格说明**：去掉 −6 dB——它在 M=32 最贵（低 SNR 求解窗口最多）且 P_D≈0，H0 已覆盖纯噪声底；+8 dB 保留用于恢复/饱和核对。过渡区 {-4,-2,0,+2,+4} 加密，因为检测性能在此变化最快、对照最有信息量。

### 3.1 样本量（精确核算）

| 几何 | H1/(几何,SNR) | H1/几何 | H0 calib | H0 test |
|---|---|---|---|---|
| M=8 N=24 / N=40 | 360 | 2160 | 3000 | 3000 |
| M=16 N=48 / N=80 | 360 | 2160 | 3000 | 3000 |
| M=32 N=96 / N=160 | **1500** | 9000 | 3000 | 3000 |

- **总 H1 = 26640**，总 H0 = 36000（calib 18000 + test 18000），**总记录 62640**（另 M=320 基准 12 条）。
- M=32 每格 1500 → P_D≈0.7 时边际 95% 半宽 **±0.023**；0.028 量级的 energy-vs-GLRT 差靠**配对分析**分辨（见 §5）。

### 3.2 标定样本量下限（由容忍界秩规则精确算出）

30 格/目标（6 几何 × 5 检测器），Bonferroni family-wise α/30 = 0.001667：

| 目标 | per-cell 95% 最小 n | family-wise(30) 95% 最小 n | n=3000 per-cell 秩 | n=3000 family-wise 秩 |
|---|---|---|---|---|
| 0.05 | 59 | 125 | 2870（VALID, conf 0.951） | 2885（VALID） |
| 0.001 | **2995** | **6394** | 3000=最大值（VALID, conf 0.950） | **None（INSUFFICIENT）** |

**结论**：n=3000 支撑 p=0.001 的 **per-cell** 保证，但 **family-wise p=0.001 需 n≥6394，本轮不满足**。报告只给 per-cell p=0.001 保证，并如实标明 family-wise 不足。n_test=3000 时期望虚警：p=0.05 → 150 次，p=0.001 → 3 次。

## 4. 种子与 provenance

- 派生：`int(sha256("|".join(parts))[:16], 16) % 2**63`（**63-bit**，fits int64）。
  **为何不用 R1 的 31-bit**：R1 的 `seed_for` 取 31 bit，对其 ~1200 种子安全，但本轮 62640 种子的生日碰撞期望 ≈0.9（实测确实撞了）。63-bit 把碰撞期望降到 ~2e-10。这只加宽根种子空间，**R1 生成器 `SeedSequence(root).spawn(5)` 不变**。绝不用 `hash(str)`。
- 身份串：
  - h0calib：`["stage4b","h0calib",M,N,i]`
  - h0test：`["stage4b","h0test",M,N,i]`
  - h1：`["stage4b","h1",M,N,mode,snr_db,rep]`
  - m320：`["stage4b","m320",hyp,M,N,i]`
- **62652 个根种子全局唯一**，h0calib/h0test/h1 三族两两不相交（冻结时校验）。
- 每条记录落盘：5 子流 spawn_key、y/x SHA256、认证状态、退化标记、精确 T_exact。

## 5. 冻结的分析计划

1. **标定**：每 (检测器,几何,目标) 容忍界秩/eta/achieved confidence/状态；另报 family-wise(Bonferroni α/30) 状态。
2. **P_FA**：每 (检测器,几何,目标) 于独立 3000 test，精确单侧 + 双侧 Clopper–Pearson CI。
3. **P_D / P_Miss**：每 (检测器,几何,SNR,目标) 于**同一批 H1**，CI。
4. **配对比较**（同一 H1、匹配目标 P_FA）：GLRT-T vs MF / energy / glrt_rho / genie；McNemar discordant 计数 (b,c) + P_D 差 CI + 精确二项 p 值。**这是分辨 energy 问题的关键**——逐点统计量序关系不蕴含检测概率序关系。
5. **恢复**（proposed GLRT）：delay acc/MAE、gauge-aligned SER、整帧恢复、联合成功；**无条件 + 条件于检出**（检出参考 = glrt_T 在目标 P_FA=0.05），按 (几何,SNR)。
6. **认证**：CERTIFIED_UNIQUE/TIED/UNRESOLVED 计数、退化标记、界/账务/逐点支配违反数。
7. **运行时**：每检测器每几何。
8. **三类量分开**：统计量大小 / 匹配 P_FA 的 P_D / 检测后恢复，不互相替代。

## 6. 执行与存储

- campaign 按块 checkpoint（H0 每 250 条一块，H1 每 (模式,SNR) 一块），共 **360 块**；可中断续跑，已完成块跳过。
- 每块一个压缩 `.npz`（**定宽 unicode + 数值数组，加载不用 `allow_pickle`**，无 Python 对象反序列化）；`_progress.json` 记录完成块与哈希。
- GLRT 每记录**只求解一次**，五统计量与所有阈值复用（`measure_record`）。
- 阈值**不在 campaign 中应用**——分析阶段才从 H0 校准统计量标定，杜绝 test 信息泄漏入门限。
- 保存全部 UNRESOLVED/退化/虚警/漏检记录明细。
- 预计 **~3.5–4 h**（M=32 占 ~90%）。

## 7. M=320/N=3200 基准（本轮纳入，小样本）

12 条（6 H0 + 6 H1），samplewise B=320。仅测**计时/认证/B1 剪枝效率**；**不做全窗口等价**（2881 窗口 × ~1.5s 不可行，等价性已由小 M 证明），**不做检测统计**。预计 ~15–30 min，主 campaign 后单独跑。

## 8. 诚实边界（写入结果报告）

- family-wise p=0.001 不足（需 n≥6394）→ 只给 per-cell。
- 每 SNR 格 M=8/16 为 360、M=32 为 1500；区间仍有限，**不声称超出样本支撑的显著性**。
- 去掉 −6 dB 档；如需可后续补。
- M=320 不做全窗口等价。
- 认证成本随 SNR 升高而降低，预算按低 SNR 最坏情形估。