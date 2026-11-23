# Stage 5A 数学分析：模型、精确 GLRT、B1 上界与 H0 弱剪枝根因

只读分析现有算法（`stage4_detection_r1/glrt.py`、`stage3b_r1_3/{certified_bnb,correlation_bounds}.py`、`stage3b_r1_2/{exact_phase_sweep,exact_rational}.py`），不修改。所有定理给出证明；数值验证见 `verify_small.py` / `results/verify_small.json`。

---

## 1. 接收模型与统计量（不变）

完整记录 `y = P_k X m + w`，未知整数时延 k、未知 QPSK 序列 m、AWGN w。samplewise 接收机 `S=I_M, B=M`（不依赖真实分段）。窗 k 的逐样本相关
`c_{k,r} = conj(x_r) y_{k+r}`（q=1，单个 dyadic 乘积，精确有理）。
内层目标 `J_k(m) = |Σ_r conj(m_r) c_{k,r}|² / E_x`，`E_x = Σ_r |x_r|²`。
GLRT 统计量 `T = max_k max_{m∈Q^M} J_k(m)`；已知方差 `logΛ = T/σ²`；未知方差 `ρ = T/‖y‖²`，`Λ=(1−ρ)^{−N}`。**本轮任何方案不得改变 T 的定义。**

## 2. 内层精确最优的相位扫描表示

**引理 2.1（gauge/相位表示）** `max_{m∈Q^M} |m^H c| = max_{φ∈[0,π/2)} ψ_c(φ)`，其中
`ψ_c(φ) = Σ_r max(|Re(e^{−iφ} c_r)|, |Im(e^{−iφ} c_r)|)`。
*证明*：`|m^H c| = max_φ Re(e^{−iφ} m^H c)`；交换 max 次序，`max_m Σ_r Re(conj(m_r) e^{−iφ}c_r) = Σ_r max_{m_r∈Q} Re(conj(m_r) w_r) = Σ_r max(|R_r|,|I_r|)`（QPSK 四点使实部取 ±R,±I 之最大）。ψ 以 π/2 为周期，故 φ∈[0,π/2)。∎

令 `t=tanφ`，事件点 `t=(b−a)/(a+b)` 或 `(a+b)/(a−b)`（有理）；区间内 `ψ=(A+Bt)/√(1+t²)`；候选 t=0、事件、驻点 t*=B/A（A>0）。`J*_k = max ψ² / E_x` 为精确有理（现 sweep）。复杂度 **O(B²)**（每区间 O(B) 重算系数 ×(B+1) 区间）。

## 3. B1 admissible 上界及其松弛来源

**现界**：`U(k) = (Σ_r |c_{k,r}|)² / E_x`（生产另加 float 误差 outward 膨胀）。
**引理 3.1（admissible）** `max(|R|,|I|) ≤ √(R²+I²)=|w|` 逐项 ⇒ `ψ_c(φ) ≤ Σ|c_r|` ⇒ `J*_k ≤ U(k)`。∎

**定理 3.2（松弛间隙，H0 弱剪枝根因）** 记 `g(θ)=max(|cosθ|,|sinθ|)∈[1/√2,1]`，`θ_r=arg c_r−φ`。则
`ψ_c(φ)=Σ_r |c_r| g(θ_r)`，且
`1 ≤ U(k)/J*_k ≤ 2`；
- 等号 1 当且仅当存在 φ 使所有 θ_r≡0 (mod π/2)（**相位相干，H1 真窗**）；
- 上界 2 当所有 θ_r≡π/4（最坏）；
- 若 θ_r i.i.d. 均匀（**H0 噪声**）且 M 大，`E[g]=2√2/π≈0.9003`，故 `U/J* ≈ (π/(2√2))² ≈ 1.2345`。
*证明*：`ψ=Σ|c|g ≤ Σ|c|` 给下界 1；`g≥1/√2` 给 `ψ≥Σ|c|/√2` ⇒ `U/J*≤2`。相干时 g=1 取 1。均匀相位大数定律给 E[ψ]≈0.9003Σ|c|，平方得 1.2345。∎

**推论 3.3（H0 剪枝弱的机制）** BnB phase2 按 U 降序、序贯 incumbent=已解窗的最大精确 J*。首解窗（U 最大）的 `J*≈U_top/1.23≈0.81·U_top`，故 incumbent≈0.81·U_top。H0 下 `Σ|c|` 跨窗集中（M 大时相对波动 ~O(M^{−1/2})），其余窗 U 落在 `[~0.9,1.0]·U_top`，几乎都 **≥ incumbent** ⇒ 仅下尾可剪 ⇒ 剪枝率低（冻结实测 10.3%）。H1 真窗相干（间隙≈1）且 U 远高于噪声窗 ⇒ incumbent 高 ⇒ 剪枝 94–99%。**故 H0 瓶颈 = 松弛间隙(≈1.23) × 噪声窗 U 集中性，而非 float 误差。**

## 4. 单窗成本核算（M=320）

- 相关/界：O(L·M) float，占比小。
- 内层 sweep：O(B²) 有理，B=320 实测 ~1.5–1.9 s/解窗，占 ~99%。
- H0 解窗数 ≈0.9L ⇒ 总成本 ≈0.9L×1.8s ≈ 76 min（L=2881）。
两个独立杠杆：**(i) 降低单窗 sweep 成本（方向 C）；(ii) 提高 H0 剪枝率以减少解窗数（方向 A/E）**。

## 5. 候选方案数学地位概览

| 方向 | 是否改 T | 认证风险 | 数学地位 |
|---|---|---|---|
| C 增量系数+内剪枝 | 否 | 无（精确等价，已验证） | 定理见 EXACT_PHASE_SWEEP_ACCELERATION.md |
| A 三角模/精确E_x | 否 | 无（admissible） | 命题见 UPPER_BOUND_ANALYSIS.md |
| A 分组松弛 | 否 | 无（admissible，可调） | 定理见 UPPER_BOUND；**R1 净收益负→降可选** |
| B 预筛排序 | 否 | 低（仅排序，精确阶段兜底） | 见 CANDIDATE_COMPARISON.md |
| B 可证明安全筛选 | 否 | 中（需严格误差界） | 见 CANDIDATE_COMPARISON.md |
| E 噪声界/早停 | 否 | 中（须确定性 admissible） | 见 H0_SPECIFIC_ACCELERATION.md |
| E 重要抽样 | 否(标定方法) | 高（不得替代 MC 标定） | 见 H0_SPECIFIC_ACCELERATION.md |
| D 分段先验 | **可能改模型** | 高（须单独适用性分析） | 见 CANDIDATE_COMPARISON.md |

## 6. 数值验证摘要（R1 更新，verify_small.json）

- sweep 等价（加速 vs 参考 vs 4^B 穷举）：M=1–8，240 例，**0 失配**（含零块、|R|=|I|、并列、抵消）。
- **复杂度计数（P1-01）**：B=16…256 时 `n_block_visits==B`（线性，非二次）；加速比 2.1×@16→35.2×@256，证实 O(B²)→O(B log B)。**B=64 计时仅作小规模参考，非 M=320 实测。**
- **严格有理 admissibility（P1-02）**：sum/g2/g4 ≥ J* 在 **Fraction 域**比较，240 例 **0 违反**（无浮点容差）；sqrt_upper 满足 env²≥x（67 例 0 违反，含极大/极小/大分子分母），与 60 位 decimal 参考相对误差 ≤1e-4。
- 紧度 mean U/J*：noise sum≈1.08–1.17、g2≈1.02–1.03、g4≈1.05–1.07（随 M）；signal ≈1.000（大 M 渐近 1.2345，定理 3.2）。
- 三角模 ≤ 分量模：float 64/64 与**认证有理版**均成立。
- **H0/H1 分组对照（P2-02）**：多组独立窗、M=8/16/32、G=2/4；groupwise 更紧且减 S，但**四组合成本模型下净收益为负**（界成本 outweigh）⇒ 分组加速 **UNKNOWN/降可选**；合成剪枝率**不是**正式 M=320 虚警性能证据。
- 测试：test_stage5a.py（26）+ test_stage5a_r1.py（12）=38 项；全量回归见 FIX 报告。