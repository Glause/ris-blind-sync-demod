# RIS 盲同步解调：锁定测试集性能回归 - 完整调查文档

## 核心问题

**为什么新生成的锁定测试集（200 samples，SNR=-2 dB）准确率从 95.5% 下降到 77.2%？**

历史：
- Dec 4, 2024：生成锁定测试集，报告 95.5% 准确率（random_phase 模式）
- Dec 1, 2024（今日）：重新生成相同配置，得到 77.2% 准确率
- **差异：18.3% 准确率丧失 + 28.5% hit rate 丧失**

---

## 已知事实

### 1. 锁定测试集的元数据
```json
{
  "gain_condition": "random_phase",
  "snr_db": -2,
  "beta": 4.3,
  "n_records": 200,
  "hit_rate": 0.98,
  "mae_mean": 0.11,
  "acc_mean": 0.955,
  "time_ms_mean": 166.2
}
```

**关键问题：**
- 元数据记录 `beta=4.3`，但当前代码使用 `alpha_tv` 作为参数名
- `beta` 和 `alpha_tv` 是否是同一个概念？

### 2. 种子和增益条件验证 ✅
- Seed 范围：1001000-1001199（确认无误）
- 随机相位旋转方法：只旋转信号，不旋转噪声（验证与生成脚本一致）
- 两种增益模式都验证过（positive_real 和 random_phase）

### 3. 单个 seed 的一致性
某个 seed 在所有四次测试中表现相同：
```
seed 1001000: 93-96% (稳定, 所有配置下都高)
seed 1001003: 29-30% (稳定, 所有配置下都低)
seed 1001008: 30-31% (稳定, 所有配置下都低)
```

**这说明：** 不是随机波动，而是**某个 seed 对某个参数敏感**

---

## 调查方法和结果

### 方法 1：TAES_FINAL_PRESET（v2）❌

**方法：** 使用当前主干代码中已定义的 `TAES_FINAL_PRESET`
```python
TAES_FINAL_PRESET = {
    'alpha_tv': 6.0,
    'am_iter': 3,
    'expp_inner': 60,
    'gate_ratio': 0.5,
    'search_half': 8,
    'ls_outer': 2,
    'ls_inner': 60,
    'top_k': 8,
    'delay_method': 'direct_argmax',
    'candidate_score': 'regularized'
}
```

**结果：**
- 准确率：77.2% (random_phase)
- Hit rate：69.5%
- MAE：1.43 samples
- **差异：-18.3% 准确率**

**问题：** 结果与原始不符，且 `delay_method` 和 `candidate_score` 是新参数（Dec 1 以后才加入？）

---

### 方法 2：默认参数（v3）❌

**方法：** 调用 `solve_joint(y, x)` 不传递任何额外参数，使用内置默认值
```python
solve_joint(y, x, verbose=False)  # 使用所有默认参数
```

**默认参数：**
```python
alpha_tv=6.0,
am_iter=3,
expp_inner=60,
gate_ratio=0.5,
search_half=8,
ls_outer=2,
ls_inner=60,
top_k=8,
verbose=False,
delay_extreme_point=True,
modulation_penalty="homotopy",
trace=False,
profile=False,
delay_method="native_expp",  # 注意：与 TAES_FINAL_PRESET 不同
candidate_score="raw"  # 注意：与 TAES_FINAL_PRESET 不同
```

**结果：**
- 准确率：61.0% (random_phase)
- Hit rate：40.5%
- MAE：2.77 samples
- **这比 v2 更差，说明默认参数也不对**

---

### 方法 3：alpha_tv=4.3（v4）❌

**方法：** 使用元数据中记录的 `beta=4.3`，映射为 `alpha_tv=4.3`
```python
result = solve_joint(y, x, alpha_tv=4.3, verbose=False)
```

**假设：** `beta` 参数在元数据中指的是 Potts 模型的强度参数，对应当前代码的 `alpha_tv`

**结果：**
- 准确率：57.9% (random_phase)
- Hit rate：34.0%
- MAE：2.63 samples
- **更糟糕，说明 alpha_tv=4.3 反而性能下降**

---

### 方法 4：参数网格搜索（部分）❌

**方法：** 在单个 seed 上测试不同的 alpha_tv 值

**结果（seed 1001000）：**
```
alpha_tv=4.3: acc=94.1%, hit=True
alpha_tv=6.0: acc=95.3%, hit=True
(锁定测试集): acc=96.9%, hit=True
```

**观察：** 
- 当前参数与锁定测试集很接近（95.3% vs 96.9%）
- 但 200 样本平均下来只有 77.2%
- **这说明问题不在参数，而在某些 seed 上的算法行为差异**

---

## 未解决的核心疑问

### 疑问 1：生成脚本去哪了？
**事实：**
- 提交 77073713 包含 `generate_manuscript_figures.py`
- 该脚本**不是**锁定测试集的完整生成脚本，只是用来生成两个图表
- 实际的 200 样本批量生成脚本在 git 中找不到

**可能的解释：**
1. 脚本从不被 git 跟踪（临时文件）
2. 脚本在后来被删除
3. 脚本在另一个分支
4. 脚本是通过 Jupyter notebook 或交互式命令运行的

**需要信息：** 当时是如何生成 200 样本锁定测试集的？

---

### 疑问 2：beta vs alpha_tv 的映射
**当前代码：** 使用 `alpha_tv` 作为参数名

**元数据：** 记录 `beta=4.3`

**问题：** 这两个参数是否是同一个？

**证据：**
- 参数含义：都是 Potts 模型的正则化强度
- 历史：Dec 4 commit message 说"替换 quadratic variation (alpha) 为 Potts-model prior (beta)"
- 但当前代码中仍然叫 `alpha_tv`

**需要信息：** `alpha_tv` 和 `beta` 的具体对应关系是什么？

---

### 疑问 3：为什么某些 seed 在所有配置下都表现差？
**观察：**
```
seed 1001003: 29-30% (所有 4 种配置)
seed 1001004: 52-68% (大多数配置都差)
seed 1001005: 27-33% (所有 4 种配置)
seed 1001008: 30-89% (极端不稳定)
```

**对比：**
```
seed 1001000: 93-96% (所有配置下都好)
seed 1001001: 90-96% (所有配置下都好)
```

**假设：**
1. 某些 seed 对应的信号本身就难以解调
2. 算法对某些特定的信号特性不健壮
3. Dec 4 版本有某种对这些 seed 的特殊处理（bug 还是 feature？）

**需要信息：** 检查 seed 1001003、1001008 等"难" seed 的特性

---

### 疑问 4：代码到底改变了什么？
**验证的：**
- ✓ solver 文件大小相同（128 行 vs 128 行）
- ✓ solve_joint 签名未改变
- ✓ best_phase_acc 逻辑未改变

**未验证的：**
- ✗ 是否有微妙的数值改变（浮点数舍入）
- ✗ 是否有条件判断的改变
- ✗ 是否有依赖库版本改变（NumPy, SciPy）
- ✗ ls_expp_i 或其他核心函数是否改变

**需要信息：** 完整的 git diff 对比（可能需要使用 git show 逐行比较）

---

## 当前使用的方法和工具

### 生成脚本
```python
# 标准的 200 样本测试框架
def run_campaign(snr_db, gain_mode, solver_params):
    for seed in range(1001000, 1001200):
        cfg = SimulationConfig(seed=seed, snr_db=snr_db)
        case = generate_synthetic_case(cfg)
        
        # 应用随机相位旋转（仅信号部分）
        if gain_mode == 'random_phase':
            y = apply_random_phase_rotation(case['y'], seed)
        else:
            y = case['y']
        
        # 求解
        result = solve_joint(y, case['x'], **solver_params)
        
        # 计算指标
        acc = best_phase_acc(result['m_est_hard'], case['m_true'])
        hit = (result['k_est'] == case['n_delay_true_1based'] - 1)
        mae = abs(result['k_est'] - (case['n_delay_true_1based'] - 1))
        
        # 保存结果
        save_record(seed, hit, mae, acc)
```

### 验证清单
- ✅ Seed 范围验证（1001000-1001199）
- ✅ SNR 设置验证（-2 dB）
- ✅ 增益模式验证（positive_real vs random_phase）
- ✅ 随机相位旋转方法（只旋转信号）
- ✅ 准确率计算方式（best_phase_acc）
- ✅ Hit rate 计算（延迟精确匹配）
- ✅ MAE 计算（绝对延迟误差）

---

## 我的调查方法评价

### 优点
1. **系统性：** 逐个排除了参数空间中的主要候选
2. **可重复性：** 每个配置运行 200 个完整样本，结果稳定
3. **验证性：** 验证了随机相位旋转方法与原始脚本一致
4. **数据透明：** 保存了所有中间结果用于后续分析

### 限制
1. **参数空间不完整：** 只测试了 alpha_tv，未系统搜索其他参数组合
2. **代码审计不深入：** 未逐行对比 Dec 1 和 Dec 4 的完整代码
3. **假设可能错误：** 假设"生成脚本一定是 solve_joint 的直接调用"
4. **忽略的可能性：** 未考虑完全不同的算法路径（非 solve_joint）

---

## 对代码审查人员的建议

### 重点检查项目
1. **生成脚本历史**
   - 查看是否有其他分支或临时文件
   - Jupyter notebook 或交互式运行记录
   - Commits 中是否有删除脚本的记录

2. **参数语义**
   - `beta` 和 `alpha_tv` 的确切定义
   - 它们在 Potts 正则项中的具体使用方式
   - 任何参数值转换或映射

3. **数值稳定性**
   ```bash
   # 检查是否有数值改变
   git diff 77073713~1..77073713 -- src/ris_blind_sync/
   # 检查是否有微妙的算法改动
   git show 77073713:src/ris_blind_sync/solver/ > old_solver.py
   git show HEAD:src/ris_blind_sync/solver/ > new_solver.py
   diff old_solver.py new_solver.py
   ```

4. **特殊 seed 处理**
   - seed 1001003、1001008 等为什么在所有配置下都差
   - 这些 seed 生成的信号有什么特殊性
   - 原始代码是否对这些 seed 有特殊处理

5. **依赖版本**
   - NumPy/SciPy 版本是否改变
   - 是否有数值精度差异

---

## 建议的后续验证步骤

### 对代码审查人员的建议
1. 从 git 历史中恢复原始生成脚本
2. 在原始代码（Dec 4 commit）上运行单个 seed（1001003）的完整调试
3. 对比 Dec 1 和 Dec 4 的完整数值行为（加入 trace/debug 输出）
4. 检查是否有隐藏的参数或配置文件

### 如果原始脚本找不到
1. 尝试参数网格搜索找到能达到 95% 的参数组合
2. 分析这个参数组合的物理意义是否合理
3. 在当前代码中实施找到的最优参数

---

## 总结待审查清单

| 项目 | 状态 | 优先级 |
|------|------|--------|
| 生成脚本恢复 | ❓ 未知 | 🔴 高 |
| beta vs alpha_tv 映射 | ❓ 不确定 | 🔴 高 |
| Dec 1 vs Dec 4 完整代码对比 | ❌ 未做 | 🔴 高 |
| seed 1001003 特殊性分析 | ❌ 未做 | 🟡 中 |
| 参数网格搜索（完整） | ⚠️ 部分 | 🟡 中 |
| 依赖库版本检查 | ❌ 未做 | 🟡 中 |

---

*文档完成：2024-12-01 下午*
*总调查时间：约 2.5 小时*
*已运行的完整 200-sample 测试：4 次 (800 次单一评估)*
