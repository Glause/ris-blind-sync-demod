# Stage 5C Campaign Integrity Fix 报告

**分支** `research/joint-w-m-optimization` ｜ **基线 HEAD** `d104e18ca53e88b4677256da1a7fdd7c124624f1`
**范围** 仅 `stage5c_m320_detection/` 与专属测试；数据完整性修复，**不**重新设计实验、**不**改协议/算法/检测器/样本量、**不**重跑 pilot/81min 基准/正式数据、**不**启动正式 16603 条 campaign。

## 1. FAILED 记录的状态与恢复机制（P1-01）

- 每记录新增 `record_status ∈ {SUCCESS, FAILED, UNCERTIFIED}` 与 `n_retries`。
  - SUCCESS：生成成功且 GLRT 认证 ∈ {CERTIFIED_UNIQUE, CERTIFIED_TIED_MIN_K}。
  - FAILED：计算异常；统计数组保留零初始化但**绝不**当作真实结果；可重试。
  - UNCERTIFIED：计算完成但认证不在允许集合（如 UNRESOLVED）；保留完整原始计算结果，标记 blocked，**不**自动重试，等待作者。
- `run_block` 恢复时读取既有 partial/blocked checkpoint（先验哈希），**保留 SUCCESS 记录**，**仅对 FAILED（或缺失）记录重算**，重试使用**原始 seed**（recs 不变，不派生替代 seed），`n_retries` 递增。UNCERTIFIED 不重算、不删除、不替换。
- 部分成功+部分失败时保留成功记录，不丢整批。

## 2. UNCERTIFIED 处理规则

保留完整原始结果（stats/T_exact/认证状态等）；block 标记 `blocked`；entry 记录 `uncertified` 列表（seed+cert_status）；resume 不自动重试；analysis 拒绝。CERTIFIED_TIED_MIN_K 属允许集合，**不**误判为失败。

## 3. Block 完成条件

`run_block` 在合并数组后调用 `_completion_violations(a, recs, proto_hash)` **显式校验全部条件**：记录数==协议块大小、seed 列表与协议逐一对应（无缺失/不符）、seed 无重复、无 FAILED、无 UNCERTIFIED、record_status 全 SUCCESS、cert_status 全 ∈ CERTIFIED、stats 全有限、NPZ 逐记录 protocol_sha256 正确。返回违例列表；`status=complete` 当且仅当违例为空且无 FAILED/UNCERTIFIED；否则 partial（FAILED）/ blocked（UNCERTIFIED）/ incomplete（其他违例）。entry 记录 `completion_violations`。**不**仅凭 checkpoint 存在或“无 FAILED”判 complete。resume 跳过 complete 前另经 `verify_checkpoint` 重算 SHA256。

## 4. Resume 时 SHA256 验证（P1-02）

跳过 complete block 前：确认文件存在 → 读 progress manifest SHA → **重算实际文件字节 SHA256** → 比对 → 核对 protocol SHA256 与记录数；全一致才跳过。缺失/哈希不一致 → 抛 `IntegrityError`，不静默跳过、不覆盖损坏文件。partial checkpoint  likewise 先验哈希才恢复成功记录。

## 5. Analysis 时 SHA256 验证与准入（P1-01/02）

`load_all()` 对 H0 calib / H0 test / H1 统一预检：progress 存在且 status=complete；`verify_checkpoint` 重算 SHA256+protocol+记录数；NPZ 元数据（protocol_sha256/block_id/family）交叉核验；seed 列表与协议逐一对应、无缺失、无重复；record_status 全 SUCCESS；cert_status 全 ∈ CERTIFIED；stats 有限。任一不满足抛 `IntegrityError`，**不**删除失败记录后继续、**不**保留零值继续。缺家族块亦拒绝。

## 6. 三个 P2 修复

- **P2-01**：区分 `sweep_impl_requested` / `sweep_impl_selected` / 实际路由计数 `n_accelerated_sweep_calls` / `n_reference_sweep_calls` / `n_tightness_certificate_calls`。accelerated 调用数由 counters `n_blocks // M` 精确得出（每次 accelerated sweep 贡献恰好 M）；tightness 直接解决的窗**不**计入 sweep（为残差）。数学求解逻辑未改。报告分别列请求/选择/实际执行/非 sweep 路径。
- **P2-02**：family-wise 完整保存 status/rank/eta/achieved_confidence/achieved_tail_probability/minimum_n_required/rank_is_sample_max/alpha；INSUFFICIENT 时 eta/置信度为 None（不伪造）。JSON 明确 per-cell 95% 与五检测器 family-wise 95%、两 P_FA 目标分别计算。
- **P2-03**：T_exact 改**动态 Unicode 宽度**（取所有非 FAILED 值最大长度），不截断、不用 object dtype、保持 allow_pickle=False；含 >1024 字符（1500）一致性测试通过。

## 7. 测试结果

- 新增 `test_stage5c_integrity.py` **23 项**：P1-01 十项 + 完成门三项（SUCCESS 但 cert 越界/统计 NaN/seed 不符 均不得 complete）；P1-02 八项；P2-03 长 T_exact；P2-02 family-wise 字段；P2-01 路由计数自洽。
- 更新 `test_stage5c.py`（7 项）适配新状态/路由列/协议不符拒绝。
- 全量 `tests/joint_w_m_optimization`：**6864 passed / 0 failed**（含 Stage 4B、Stage 3B 精确求解回归）。
- 未重跑 81min 旧 H0 基准、Stage 5B-C 性能验证、pilot、正式 H0/H1。

## 8. Protocol SHA256 保持不变核验

`results/protocol.json` SHA256 = `8d1cd3ff730f64b61279fa493f1668042d3afcf5fed75a941b0aef23b364cfd9`，与冻结值一致；`protocol.py` 未修改（git diff 空）。

## 9. 16603 条 seed manifest 保持不变核验

`results/seed_manifest.json` 未修改（git diff 空）；16603 根种子、家族不相交、与 Stage 4B 无重叠等性质由 `test_stage5c.py::test_seed_integrity` 持续固化。

## 10. 正式 campaign 仍未启动确认

本轮仅 mock/fake worker + 小规模合成记录验证恢复/哈希/准入；`results/checkpoints/` 无正式 block（测试用 tmp 目录）；未生成任何正式 H0/H1；正式 16603 条 campaign **未启动**，待作者授权。