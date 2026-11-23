# 方向 A：更紧的 admissible window upper bound

目标：构造 `U(k) ≥ T*(k) = J*_k` 的更紧上界，提高 H0 剪枝率，**不改变 GLRT 统计量**。所有界以精确 c 计算隔离松弛间隙（生产另加 outward float 误差）。代码 `bounds_lab.py`；验证 `verify_small.json`（240 例 0 违反）。

---

## 1. 现 B1 上界何时松、松弛来自哪一步

现界 `U_sum(k)=(Σ_r|c_r|)²/E_x` 来自引理 3.1 的逐项松弛 `max(|R|,|I|)≤|w|`，即**把每个 QPSK 符号松弛为连续相位**。
- **松的情况**：c_r 相位不相干（H0 噪声、或 H1 的非真窗）。间隙 `U/J*∈[1,2]`，噪声大 M 渐近 ≈1.2345（定理 3.2）。
- **紧的情况**：相位相干（H1 真窗），间隙=1。
- **松弛的数学步骤**：`max(|R|,|I|) ≤ √(R²+I²)` 这一步丢弃了"QPSK 只能旋转 90° 倍数"的离散约束；其次生产 `modulus_upper` 用分量膨胀 `√((|Re|+e)²+(|Im|+e)²)` 比三角模 `|c|+e` 更松（命题 2.1）；再次用 `E_x` 的下界而非精确值使除法偏大（≤1 ulp，次要）。
- **共享结构/噪声统计**：见 §3 分组松弛（利用块间共享的公共相位 φ 的部分保留）与 H0_SPECIFIC_ACCELERATION.md（噪声专用）。

## 2. 免费收紧：三角模 + 精确 E_x

**命题 2.1（三角模更紧）** 设 `e≥|c_float−c_exact|`。则
`|c_exact| ≤ |c_float| + e ≤ √((|Re c_float|+e)² + (|Im c_float|+e)²)`。
*证明*：左为三角不等式。右：令 a=|Re c_float|, b=|Im c_float|, r=√(a²+b²)=|c_float|。需证 `(a+e)²+(b+e)² ≥ (r+e)²` ⇔ `a²+b²+2e(a+b)+2e² ≥ r²+2er+e²` ⇔ `2e(a+b)+e² ≥ 2er` ⇔ `e(a+b−r) + e²/2 ≥ 0`，因 `a+b≥r` 成立。∎
故把生产 `modulus_upper` 换成 `|c_float|+e`（outward）是**严格更紧且 admissible** 的免费收紧。验证：64/64 三角≤分量。幅度：float-err  regime 小（e 相对 |c| 极小），**不是 H0 主杠杆**，但零风险应采纳。

**命题 2.2（精确 E_x）** 用精确有理 `E_x`（而非向下舍入下界）做除法可去掉 ≤1 ulp 的松弛；比较在有理域进行。admissible 不变。收益极小，零风险。

## 3. 主杠杆：分组松弛上界（可调、admissible）

**构造**：把 M 块分成 G 个连续组 g。令 `S_g = max_{φ} Σ_{r∈g} max(|R_r|,|I_r|) = max_{b_g∈Q^{|g|}} |b_g^H c_g|`（组内精确 sweep，e_x=1）。定义
`U_G(k) = (Σ_g S_g)² / E_x`。

**定理 3.1（admissible）** `U_G(k) ≥ J*_k` 对所有 G。
*证明*：`√(J*_k E_x) = max_φ ψ_c(φ) = max_φ Σ_g ψ_g(φ) ≤ Σ_g max_φ ψ_g(φ) = Σ_g S_g`（max 之和不大于和之 max）。平方除 E_x 即得。∎

**定理 3.2（单调夹逼）** `G=1 ⇒ U_1 = J*_k`（最紧）；`G=M ⇒ U_M = U_sum`（现界）；且 G 减小（组变大）界单调不增：`U_{G'} ≤ U_G` 当 G'≤G（更粗分组=更少松弛）。
*证明*：G=1 时 Σ_g S_g = max_φ ψ_c = √(J*E_x)。G=M 时每组单块 S_g=|c_r|，Σ=Σ|c|。单调性：把一组再细分，`max_φ(ψ_a+ψ_b) ≤ max_φ ψ_a + max_φ ψ_b`，故细分使 Σ S_g 不减 ⇒ U 不减。∎

**复杂度（R1 修订）**：G 个组、组大小 ≈M/G。若组内用**原始** sweep：G·O((M/G)²)=**O(M²/G)**；若组内用**加速** sweep（方向 C）：G·O((M/G)log(M/G))=**O(M log(M/G))**。G=M 退化为现界；G=1 为全 sweep。**统一成本模型见 §5。**

**H0/H1 预期**：H0 下组内精确 sweep 捕获组内 0.9 因子，跨组松弛残余随 G 减小而消失 ⇒ U_G/J* 从 1.2345(G=M) 单调降到 1(G=1)。验证（小 M 平均）：noise sum=1.080 → g4=1.060 → g2=1.030 → (g1=1.000)；signal 全≈1.000。**H0 剪枝率随 G 减小而升**（更紧界使更多窗 U<incumbent）。

**净加速条件与 R1 实测结论**：设全解成本 L·C_sweep，用 U_G 预界成本 L·C_bound(M,G) + 解窗 S·C_sweep。净赢当 `C_bound/C_sweep + S/L < 1`。**R1 小规模对照（verify_small.json groupwise_control，M=8/16/32、G=2/4、多组独立 H0/H1 窗）显示：groupwise 虽更紧（U/J* 1.02–1.07 vs sum 1.12–1.18）且减少解窗数 S，但其界计算成本在四种组合（原/加速 sweep × 原/分组界）下均 outweigh 解窗节省，净收益为负**（合成 H0 的 S/L 本就小，不反映生产 M=320 的 0.9）。**故原“H0 加速 1.5–2×”预测不获当前数据支持，标记为 UNKNOWN；Groupwise 降为可选/条件方案**（仅当存在 S/L 大且 sweep 贵的 regimes 被另行证明时才启用）。生产 M=320 是否受益**未知**（本轮不允许大规模 profiling）。

**数值稳定性（R1 修订：严格有理向上包络）**：S_g 由精确有理 sweep 得；其平方根不用 float+单次 ULP，而用 `bounds_lab.sqrt_upper`（isqrt 构造最小整数 v 使 qv²≥pD²，s_upper=v/D≥sqrt(p/q)）；组间累加、最终平方、除 E_x 全为精确 Fraction。**admissibility U_G≥J* 在严格有理域验证（240 例 0 违反，无浮点容差）**。失败情况：G 选择不当使预界成本抵消剪枝收益（R1 实测即为负）；sqrt_upper 对极小值相对松弛 ~2^-64/√x 偏大（仍 admissible）。

## 4. 与现 B1 的数学比较

| 界 | 公式 | admissible | 紧度(H0 大M) | 复杂度/窗 | 风险 |
|---|---|---|---|---|---|
| 现 B1 | (Σ\|c\|)²/E_x | 是 | 1.2345 | O(M) | 基线 |
| +三角模/精确E_x | (Σ(\|c_f\|+e))²/E_x | 是 | ≈1.2345（略紧） | O(M) | 无 |
| 分组 G | (Σ_g S_g)²/E_x | 是 | 1→1.2345 随 G | O(M²/G) 原 / O(M log(M/G)) 加速 | 无 |
| 全 sweep(G=1) | J*_k | 是(=) | 1 | O(M²) 原 / O(M log M) 加速 | 无但=不剪枝 |

**结论（R1 修订）**：方向 A 的**认证**贡献是严格有理向上包络（sqrt_upper）使 U≥J* 可在有理域证明；**三角模/精确 E_x** 是免费收紧。但**分组松弛作为加速手段在 R1 小规模对照中净收益为负**（界成本 outweigh），故降为**可选/条件**方案，原 1.5–2× 预测标 **UNKNOWN**。主加速杠杆为方向 C（加速 sweep + 原界）。不提出启发式剪枝。

## 5. 统一 C+A 成本模型（P2-01，R1）

`C_total(M,G) = L·C_bound(M,G) + S(M,G)·C_sweep(M)`，S 为最终需精确求解的窗数（实测/序贯规则得出）。
- `C_sweep_orig(M)=Θ(M²)`（有理区间重算）；`C_sweep_accel(M)=Θ(M log M)`（R1 事件映射+内剪枝）。
- `C_bound_sum(M)=Θ(M)`（逐块 sqrt 包络）。
- `C_bound_group_orig(M,G)=Θ(M²/G)`；`C_bound_group_accel(M,G)=Θ(M log(M/G))`。

四组合（verify_small.json groupwise_control 以实测 S 代入代理成本）：
1. 原 sweep+原 B1：`L·M + S_sum·M²`；
2. 加速 sweep+原 B1：`L·M + S_sum·M log M`；
3. 原 sweep+分组 B1：`L·M²/G + S_g·M²`；
4. 加速 sweep+分组 B1：`L·M log(M/G) + S_g·M log M`。

**R1 实测（M=8/16/32 合成）**：组合 2 最优；组合 3/4 因 `L·C_bound_group` 项过大而净负（例 M=32 h0：组合2=5440 vs 组合4(G2)=12960）。**不能将 B=64 的 ~6–10× 与“1.5–2×”相乘**；分组加速在当前数据下 **UNKNOWN**。常数因子、Fraction 位数、组间开销未入代理模型，故代理仅作方向性比较；M=320 真实常数需 Stage 5B 实测（本轮不做）。