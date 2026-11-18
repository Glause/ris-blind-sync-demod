# TAES 英文稿独立审稿式自查

审查日期：2026-11-18。审查人：Codex，独立核对本轮源稿、实现和已有结果；未参与本轮结果选择。

## 1. 审查结论与边界

**未确认影响当前正式配置和正式结果的 P0 数学或正确性阻断。确认 9 项 P1、10 项 P2，另列 4 项待人工核实事项。建议作者完成 P1 的证据与报告补全后，再进入正式投稿审查。** 这不是联合优化全局正确性或论文可接收性的认证。

当前最重要的问题是：英文稿没有公开实际调制生成分布；中文对应稿仍指向旧实验；CNN 训练细节在活动正文中缺失；AM-DP 所谓五个 optimizer seed 实际重复同一确定性搜索；基线与时间测量协议不足以由论文独立复现。已有主要性能数字没有发现篡改或重算不一致，不建议更换结果、改变统计口径或为解决这些问题重跑实验。

### 审查对象

- 仓库：`Glause/ris-blind-sync-demod`；分支：`refactor/taes-paper-and-cleanup`。
- 本地 HEAD 与本地远端跟踪引用均为 `5d7d7ea660eeaa45c7fcf3423d1db360160c8982`。没有在线 fetch；此处“最新”指本次工作区及其跟踪引用中的最新版本。
- 活动英文主文件：`manuscript/IEEE_TAES_regular_template_latex/pc_drlu_draft.tex`，以及它实际引入的 `sections/01` 至 `09` 文件。模板示例 `IEEE_TAES_regular_template_latex.tex` 不是待审论文。
- 现有英文 PDF：`manuscript/IEEE_TAES_regular_template_latex/pc_drlu_draft.pdf`，578205 字节、24 页，PDF 元数据创建时间 2026-11-17；摘要及主要结果与当前源稿相符。
- 正式实验依据：`results/taes_baseline_redesign_campaign_4f604720fec2/`；锁定 ID：`4f604720fec2`。
- 实现依据：`src/ris_blind_sync/`、`research/taes_baseline_redesign/`，以及现有 checkpoint 训练来源 `reports/taes_final_review/cnn_study.py`。
- 中文核对对象：`manuscript/中文论文.md`、`manuscript/中文学位论文扩展稿.md`。

下文 `T/` 表示 `manuscript/IEEE_TAES_regular_template_latex/`。位置均为本次审查时的源文件行号，公式同时给出 label，避免以后排版改号失去定位。

### 操作限制与执行情况

本轮只新增本报告。没有修改论文、代码、参数、数据、checkpoint、图片或既有结果，没有提交、切换分支、训练或运行正式性能实验。没有把 alpha=0 Exact-ML 诊断作为正式比较依据，没有给接收机添加调制段数、段边界或其他真值先验。

只进行了静态推导、现有输出的只读汇总、哈希核对、PDF 文本/图像检查和六项数值原语单元测试。临时文本与 PDF 页面预览放在 `/tmp`，未重新编译或覆盖论文 PDF。开始时已有三个未跟踪 `.log` 文件，均予以保留。

## 2. 已完成的独立核验

### 2.1 数学链条：目前成立的部分

1. **完整记录 Profile-LS。** 令 `t = X m`、`c = t^H y_k`、`d = t^H t > 0`，由 `P_k^H P_k=I` 得
   \[
   \|y-gP_kt\|^2=\|y\|^2-2\Re(\bar g c)+|g|^2d,
   \quad \hat g=c/d,
   \quad \min_g\|y-gP_kt\|^2=\|y\|^2-|c|^2/d.
   \]
   `eq:profile_likelihood` 正确；候选排名必须保留完整记录公共常数，不能把不同窗口的局部残差直接当完整记录残差。当前 `score_candidate(..., mode='regularized')` 做到了这一点。正文也已正确区分有限 epsilon 更新与零 epsilon 解析 profile。
2. **复梯度与 Hessian。** 在 `2∂/∂m*` 约定下，数据项梯度为 `|g|² X^H X m - conj(g) X^H y_k`，差分项与负范数项的符号和二分之一因子均正确。对固定代数向量作独立实方向差分，误差约 `2.07e-8`，未发现共轭或因子错误。
3. **QPSK 凸包与投影。** 轴向 QPSK 的凸包确为 `|Re z|+|Im z|≤1`；乘 `exp(jπ/4)` 后为半边长 `1/√2` 的正方形。旋转、分量裁剪和逆旋转是该菱形的欧氏投影。它不是未经证明的实虚部独立原坐标裁剪。
4. **Proposition 1。** `H_g-λI` 负定使复变量的实表示 Hessian 负定；严格凹函数在紧多面体上的每个全局极小点都是顶点，证明成立。结论仅针对固定增益的全局极小点，不证明投影迭代能找到该点，也不证明联合接收机全局收敛。当前正文明确限定了这些范围。
5. **同伦终值条件。** `λmax(D^H D)≤4`，故 `C_g` 确为保守曲率上界；alpha=6 时末值 `2.5C_g-1 > C_g`，满足固定增益充分条件。它不是有限迭代离散化或全局最优的证书。
6. **门控精确相关峰。** 固定调制时，相关平方加非负范数奖励的 simplex 最大化存在最优顶点；最佳顶点与最大相关能量一致。当前主方法直接 argmax 的推导成立。历史投影加速迭代没有相应全局保证，当前稿也没有再赋予它这个保证。
7. **正则候选评分。** `eq:refined_candidate_score` 是连续模板的完整记录零稳定项 profile 加同一二次变化先验的负值，差一个公共常数。它没有被误称为独立候选之间的裸相关排名；也未将候选特有 lambda 带入跨候选排名。
8. **复杂度与收敛范围。** 显式复制窗口、STCI、全窗口相关、候选排序和每次 O(M) 差分梯度与当前渐近表达一致。O(NM) 是窗口复制的有效上界，更紧的量为 O(LM)。当前稿没有线性总复杂度、固定目标全程单调下降或联合全局收敛的过度结论。

### 2.2 公式—Algorithm 1—代码对照

| 环节 | 活动稿位置 | 实际实现 | 审查结果 |
|---|---|---|---|
| STCI | `T/sections/04_mathematical_solver.tex:26` 起，`eq:stci_statistic` | `solver/core.py:69` | M=320、W=6 正确；独立直接求和最大误差 `2.73e-12`；W=1 的另一个分支见 P2-02 |
| 门控相关 | 同文件 `eq:delay_correlation`、`eq:raw_delay` | `core.py:gated_correlation_argmax` | 共轭、合法 gate、最小索引 argmax 一致；实现的“零能量”实际为 `<1e-20` 数值阈值 |
| 局部与 Top-K | `eq:local_candidate_set`、`eq:fast_candidate_score` | `candidate_search.py:_refine_candidates` | H=8、最多17个局部窗口、最多8个精细候选；同轮共享当前连续 m |
| 候选初始化 | Algorithm 1 候选循环 | `core.py:m_sign_init` | 每个候选重新初始化，并非从上一候选复制拟合输出 |
| LS-EXPP-I | `eq:gain_update` 至 `eq:ls_step_size`；Algorithm 1 内循环 | `core.py:ls_expp_i` | 初始 gain→固定 gain 下60步→更新 gain，共两遍；lambda 每遍重启、曲率每遍固定，一致 |
| 最终评分 | `eq:refined_candidate_score` | `core.py:score_candidate`、`candidate_search.py:TAES_FINAL_PRESET` | 主配置明确 direct_argmax/regularized；Python 历史默认不同，但 README 已说明、正式 campaign 显式传 preset，不构成主方法错跑 |
| 三轮反馈与量化 | Algorithm 1 最后部分 | `candidate_search.py:solve_joint` | 连续 m 反馈、三轮后最终量化；局部文字歧义见 P2-05 |
| CNN | `T/sections/05_cnn_residual.tex`、Algorithm 2 | `learning/features.py`、`cnn.py`、`inference.py`、campaign worker | 2×321、总体标准差、17类、偏移±8、合法时延裁剪、重新初始化解调一致 |

### 2.3 数字、统计及完整性核验

- 从 **2400 个现有 base JSON** 逐记录重新汇总所有主方法/消融/CNN 的 Hit、Accuracy、MAE；与 `analysis/summary.json` 比较，无大于 `1e-9` 的差异。这是输出审计，不是重新运行接收机。
- 例如 Proposed 正实增益得到 `84.083333% / 88.264062% / 0.613333`，随机相位得到 `82.333333% / 87.441927% / 0.747500`；按表精度分别为 `84.08 / 88.26 / 0.613`、`82.33 / 87.44 / 0.748`。
- 原始评分正实准确率为 `83.066146%`，因此真实差为 `5.197916` 点，正文写 `5.20` 点成立；不能用已四舍五入的 `88.26-83.07=5.19` 判定为数值错误。
- Oracle 准确率独立汇总为 `93.885677% / 94.099740%`，与正文相符；没有把它当严格上界或可实现盲接收机。
- Table II 与 `analysis/matched_natural_scan_cohort.json`、八项效应量/区间与 `analysis/primary_tests.json` 核对相符；本轮没有再次完整重建所有独立基线的硬序列目标值或重新计算全部 bootstrap 区间。
- 正式自然 AM-DP 的 **936 条匹配条件观测**，各自五个 seed 的 `(k, accuracy, objective)` 完全相同；原因已由代码确定，见 P1-04。
- Proposed 与历史 delay 迭代变体的逐记录 `(k, accuracy, objective)` 在两种增益条件下各1200条一致，支持正文对该 campaign 的有限经验结论；不据此推出任意输入上的算法等价。
- 冻结的 **51/51 个代码哈希、6/6 个 checkpoint 哈希** 匹配当前文件。没有用旧报告的“通过”代替本次哈希检查。
- 对统计实现独立读码：先在记录内部平均 optimizer/training seed，再按 record seed 聚类，保留六 SNR；AM-DP 主检验实际用78簇、GA用200簇。八项主检验共同 Holm 校正，`1/10001` 的 p 值分辨率及 `8/10001` 校正值与输出一致。没有发现把优化器重复当独立信号的伪重复。
- 当前活动主源包含79个标签，无重复标签、无未解析的 `ref/eqref` 目标；所有直接引用的实验图文件均存在。现有 PDF 的主要数字、Fig.3 等图表编号与源稿相符；抽查第12–14页表格与曲线，并检查全稿页面缩略图。没有把上一轮15页编译报告作为本版24页的合格证据。
- 六项已有数值原语测试通过：`tests/test_solver_primitives.py` 四项，以及 `tests/test_taes_confirmed.py` 的 gate 和 profile 两项（`6 passed in 3.08s`）。没有运行其中会生成完整新案例并执行接收机的 preset 性能路径。

## 3. P0：数学／正确性阻断

**本轮未确认 P0。** 下面的模型解释缺口、报告不足和边界代码错误不能据此升级成当前 M=320 正式结果无效。尤其不应重新指控已经正确修复的复增益 profile、差分正则类型、菱形几何或固定增益极点证明。

## 4. P1：重要论证、实验报告与可复现问题

### P1-01　实际调制生成分布被“configured modulation process”省略

- **位置：** `T/sections/07_experiments.tex:4`；`src/ris_blind_sync/simulation.py:27–45`；`src/ris_blind_sync/config.py` 的 `f_modulation`、`module_type` 默认值。
- **问题及证据：** 正文只声明 samplewise QPSK，读者无法知道样本之间的相关结构。当前生成器默认 `f_modulation=1e6`、`module_type=1`，以 `n_split=int(2Tp f_modulation)`、`n_meta=int(M/n_split)` 构造固定更新间隔，再独立抽取相位；当前值对应每20个采样重新抽取一次。相邻抽取可相同，所以实际相位变化次数也不等于抽取次数。这是二次变化先验和 STCI 局部相干收益的关键数据条件。
- **影响：** 无法判断结果对什么调制源分布有效，复现者若误用逐采样独立 QPSK 会获得另一个任务。优良结果不能自动外推到任意 samplewise 序列。
- **建议：** 只如实补全已有生成过程、随机状态分布和参数，并明确“这是实验数据生成机制；接收机不接收段数、更新位置或边界”。不得把这些条件加为求解器先验，也不改数据或重跑实验。

### P1-02　两份中文稿仍作为对应版本，却保留旧确认实验

- **位置：** `manuscript/中文论文.md:3–7` 及其结果章节；`manuscript/中文学位论文扩展稿.md:7,808–874`；对照英文摘要、`T/sections/07_experiments.tex:6,31,178–191`。
- **问题及证据：** 中文摘要为数学准确率87.26%、参考82.51%、CNN91.44%；扩展稿使用测试 seeds130000–130199，随机相位 CNN 为74.05%/90.16%。当前英文为数学88.26%/87.44%，正式 seeds1001000–1001199，CNN随机相位70.08%/90.60%，基线角色也已更新。中文仍自称英文稿“中文对应版本”，不是明确标记的旧队列档案。
- **影响：** 同一项目出现两个“当前最终结论”；摘要、基线身份、置信区间和定性案例均可能被错引。这不是简单精度舍入。
- **建议：** 作者先决定中文稿定位，再完整同步当前 campaign 或明确标为历史版本并注明提交/队列；不要把两批样本、区间或图表拼接。同步需覆盖全文及摘要，不只替换三个百分数。本轮不代改。

### P1-03　正文交叉承诺的 CNN 训练预算和选模规则并未出现

- **位置：** `T/sections/05_cnn_residual.tex:52` 称细节见实验节；`T/sections/07_experiments.tex:12` 只有 checkpoint 来源概述。来源为 `reports/taes_final_review/cnn_study.py:27–67`。
- **问题及证据：** 活动英文稿缺训练 SNR、样本量、85/15划分、训练/验证视图量、优化器、学习率、batch size、epoch预算、损失和首次最高验证准确率规则。现存 `T/sections/generated_training.tex` 没有被活动主文件引入，且其单seed/单checkpoint描述不能直接代表六模型。
- **影响：** CNN 是摘要主要结果之一，却无法由论文判断其训练条件和高SNR测试是否属于训练分布外；记录隔离声明本身不能替代训练协议。
- **建议：** 根据现有训练源码及六份 summary 补一张真实训练表：每家族2400原始记录，训练SNR为−4/−2/0/2 dB、各600，2040/360记录扩展成4080/720视图，Adam lr0.001、batch64、交叉熵、15 epochs、固定划分、初始化0/1/2及逐模型选模规则。注明训练墙钟未知，保持未知；不重新训练，不照搬旧单模型生成段。

### P1-04　AM-DP 的五个 optimizer seed 没有产生五条不同搜索路径

- **位置：** `T/sections/07_experiments.tex:8,217`；`research/taes_baseline_redesign/campaign_fast.py:66–86`；正式 `locked_config.json` 的 `AM`；`campaign_worker.py:run_independent`。
- **问题及证据：** 锁定 AM 配置为 `starts=1, iterations=6`。起点0总是 `observed_sequence(reference,k)`；只有 `s>0` 才抽随机起点。当前 RNG 不参与自然完整扫描的候选解构造。936条自然扫描观测各自五个 seed 的时延、准确率和目标值完全相同。
- **影响：** 写成“五个优化器seed”易被误读为多起点或搜索随机性覆盖。五次运行主要增加计时重复；预算结果可能因墙钟停止位置不同而不同，但不能把这种差异叫随机初始化收益。现有均值及按信号簇推断不因重复本身变错。
- **建议：** 如实说明确定性单起点、最多6次交替，五次重复用于执行/计时记录，没有搜索多样性；区分自然完成与预算截断。保留全部原始输出、当前均值和分母，不能事后换随机多起点或重选结果。

### P1-05　独立基线仅列名称和少量预算，缺少决定结果的算法定义

- **位置：** `T/sections/07_experiments.tex:8–10,72` 附近；`research/taes_baseline_redesign/methods/ga.py`、`initialization.py`、`campaign_fast.py`、`objective.py`。
- **问题及证据：** 论文没有给 AM-DP 的递推、边代价、单起点和6次交替；GA没有给染色体、选择/交叉/变异、warm start、精英和精确gain消去目标。Full-delay EXPP-I 的硬序列评分与主方法连续正则评分虽已披露不同，但没有公式化其完整含变化代价的硬决策目标。MF/STCI的“直接切片”也先做了四次方相位补偿，并非直接对原始去chirp数据量化。
- **影响：** GA/AM-DP 是主要显著性比较对象，却难以由正文重现；读者可能错误理解成一个强多起点DP或另一类通用GA。该问题与已披露的单验证seed局限不同。
- **建议：** 增加简明基线定义/补充附录，并提供固定源码版本及配置入口。固定g的DP应明确 unary 为 `0.5|y_i-gx_iq|²`、transition 为 `alpha|q-q'|²/2`，只对该条件问题精确。完整扫描、warm start和目标均按现有实现说明，不调整任何预算或算法。

### P1-06　ambient backscatter/RIS 系统名称与单乘性通道模型的物理映射不足

- **位置：** 主文件题名、`T/sections/01_introduction.tex:3–7,36`；`T/sections/02_physical_model.tex:44–59`；`src/ris_blind_sync/simulation.py:16–19`。
- **问题及证据：** 当前代数模型内部一致，但没有解释发射源、RIS、接收机的几何角色，空间反射系数为何可归并为一个g，或直达照射/未调制回波在本缩减模型中如何处理。生成器以 `2R/c` 定时，论文只写“range converted to delay”，未说明它是等效往返距离设定；一般双基地传播不能无说明地把R当几何单程距离。
- **影响：** 审稿人可能把理想单回波恢复误认为对一般环境反散射接收或实际阵面链路的系统验证。这是物理解释边界问题，目前没有证据认定现有信号方程本身错误。
- **建议：** 用一段文字/系统示意明确等效通道、已知参考来源及直达分量是否被假设不存在、隔离或预消除；只有作者确认后才能声称具体处理。说明当前R只对应生成器等效往返时延，零多普勒和理想状态条件继续保留。不要增加未经测试的新模型，也不要声称已有直达抑制实验。

### P1-07　运行时间缺少平台、测量模式和诊断开销的完整交代

- **位置：** `T/sections/07_experiments.tex:217–225`；`campaign_worker.py:initialize,run_record`，尤其第86行 `trace=True, profile=True`；正式锁定文件 `environment`。
- **问题及证据：** 正文只称“campaign CPU / single-thread worker”，没有CPU型号、库版本、worker并发/绑定、预热和计时边界。Proposed自然计时实际包括trace构造、profile及采样器相关开销，不能默认理解为关闭诊断的最简推理延迟。正文约258ms对应正实条件258.13ms；随机相位为252.26ms，不是两个条件各258ms。
- **影响：** 计算代价是论文中心结论之一；复现者缺少关键条件，约值和测量模式也可能被误用为通用部署延迟。现有跨子集、非严格deadline的限制写得正确，应保留。
- **建议：** 从锁定environment和worker记录补充Xeon Gold5317、单线程/绑定/并发、CPU推理、库版本、预热排除、初始化/诊断开销纳入及两个条件的时间摘要。报告现有时间，不估算无诊断速度，不重跑来得到更有利数字。明确5次GA耗时是每次seed还是五次合计。

### P1-08　承诺的条件准确率分母和共同目标证据没有可定位的论文出口

- **位置：** `T/sections/07_experiments.tex:26,198`；Table I–V；来源 `analysis/all_summary.csv`、`analysis/FINAL_REPORT.md`、`analysis/summary.json`。
- **问题及证据：** 正文写 own-hit/common-hit 分母“reported separately”，但活动论文没有相应表或可定位补充材料。也没有呈现已存在的共同硬决策完整记录目标值，用来区分真值准确率与优化目标。条件集合不同的问题虽被文字声明，读者不能看到实际分母和数值。
- **影响：** “CNN只是改同步、共同精确窗口解调相同”和误差来源论证欠缺可审核的数值链；不能由各自命中集准确率直接推断解调器优劣。
- **建议：** 链接或附上现有结果的条件准确率、对应 Proposed common-hit 指标、记录数/运行数分母和共同离散目标表。明确CNN三初始化及GA五seed汇总下的run分母不等于独立记录数。仅公开现成分析，不重新定义条件集合或统计量。

### P1-09　固定窗口 trust-constr 控制的“共同路径”需要精确说明

- **位置：** `T/sections/07_experiments.tex:10,200–214`；`research/taes_baseline_redesign/fmincon_math.py:control_path`；`methods/trust_expp.py:24–50`。
- **问题及证据：** 控制先运行原投影路径得到数值lambda序列，再给trust-constr使用。两者初始g相同，但trust-constr在每遍后用自己的m更新g，因此第二遍的固定g子问题不保证与原路径相同；后续lambda仍来自原投影路径。正文只写共同窗口和初始化，缺少这项设计、maxiter/gtol以及路径准备开销的说明。
- **影响：** 读者可能将结果理解为每个固定 `(g,lambda)` 的同题求解器公平竞赛，或认为trust-constr按自己的曲率自适应同伦。实际是共享数值lambda、各自交替gain的有限控制。正文已正确限制为诊断、披露非收敛，因而不是主结果失效。
- **建议：** 按已有实现交代“同数值lambda路径、同gain更新公式、后续gain值可不同”，列出预算和容差，注明原路径准备成本已计入，不把它称作逐阶段完全相同子问题。不重做控制、不改变lambda或结论数字。

## 5. P2：表达、边界定义与排版问题

### P2-01　统计段把所有 pooled 区间统一写成200簇，且未说明p值构造

- **位置：** `T/sections/07_experiments.tex:28`；`campaign_analysis.py:92–104`。
- **问题/影响：** AM-DP匹配扫描实际为78簇，固定窗口控制为3簇；不能全部写200簇。实现用零中心化配对cluster bootstrap近似p值，不是精确置换检验。正文95%区间为逐项percentile区间，不是Holm同时置信区间。
- **建议：** 明确按各比较实际簇数重采样，区分逐项区间与八项Holm检验，补一句p值计算及有限B分辨率。已有数值无需更改。

### P2-02　STCI 的 W=1 实现不符合公式，但不影响当前实验

- **位置：** `T/sections/04_mathematical_solver.tex:eq:stci_statistic`；`src/ris_blind_sync/solver/core.py:69–81`。
- **问题/证据：** 当W=1，公式为 `sum_i |z[i]|²`；代码else分支却令 `moving=cumulative`，得到前缀相干和的能量。代数例 `Y=[[1,0],[0,1]], x=[1,1]` 公式两列均为1，代码为2和1。
- **影响：** 只影响M<100时触发W=1的通用实现范围；当前M=320/W=6不受影响，不能据此否定当前表格。
- **建议：** 后续独立修复该边界并添加针对公式的原语检查，或明确当前论文算法验证域；本轮只报告，不改代码或实验。

### P2-03　同伦公式未声明 I_L≥2

- **位置：** `T/sections/03_joint_formulation_relaxation.tex:eq:homotopy_schedule`；`core.py:ls_expp_i`。
- **问题/影响：** 分母为 `I_L-1`，正文伪代码未限制；代码允许inner_iterations=1且 `linspace(-1,5,1)` 只产生−1。该边界不具备正文末值5的性质。正式I_L=60不受影响。
- **建议：** 论文明确I_L≥2，末值条件只用于该条件；未来如支持单步，需要另行定义，不在本轮动预算。

### P2-04　可辨识性论述遗漏 g≠0 和时延支持的条件

- **位置：** `T/sections/02_physical_model.tex:61–69`。
- **问题/影响：** 四向相位等价式正确，但“only up to”应附非零信号条件。若g=0，任意k和m均不可辨识；g≠0且参考/离散状态单位模、完整单脉冲支持已观测时，才可从无噪支持确定k，再将g/m歧义限制为QPSK旋转。统计可辨识不等于低SNR稳定恢复。
- **建议：** 加上这些限定及一两句理由；不要声称所有噪声样本中都可唯一正确恢复。

### P2-05　调制子节的“After refinement”让量化位置产生局部歧义

- **位置：** `T/sections/04_mathematical_solver.tex:161–183`。
- **问题/影响：** 该段先说精细化后各分量量化，下一子节却正确说候选用连续m排名、反馈且第三轮后才量化。Algorithm1、架构图和代码一致，但只读本段可实现成每个候选先量化。
- **建议：** 在硬量化公式前直接说明它只作用于最终第三轮所选m；候选排名和轮间反馈始终连续，不改算法。

### P2-06　四次方初始化只给文字，缺少精确公式和数值分支

- **位置：** `T/sections/04_mathematical_solver.tex:159`；Algorithm1第一个初始化及候选初始化；`core.py:m_sign_init`。
- **问题/影响：** “signs of real and imaginary components”没有写清是二者相加，容易被误实现为硬QPSK切片；实际初始化可为 `±1±j`，确实在菱形外。门控fallback也用 `<1e-20`，不只是严格零。
- **建议：** 给出 `phi=arg(sum z_i^4)/4` 和 `m0=sign(Re(z exp(-jphi)))+j sign(Im(...))`，零向量置1+j，说明第一步投影恢复可行。统一数值epsilon和fallback阈值；有精确并列时记录候选排序规则，避免伪代码暗示未实现的唯一排序。

### P2-07　标准 EXPP 应用与论文新增贡献的措辞可以更明确

- **位置：** `T/sections/01_introduction.tex:11,31,37`；`T/sections/03_joint_formulation_relaxation.tex:Proposition 1`。
- **问题/影响：** 命题是正确的标准严格凹最小化原理在当前固定gain二次模型上的应用；“is developed”单独出现可能使读者误以为新的通用EXPP精确性定理。引言前半与Related Work对RIS、同步和EXPP的内容重复较多，削弱具体研究缺口。
- **建议：** 明确归属于已引用EXPP原理的模型特化，新增点聚焦未知时延下的候选搜索、评分与验证。可压缩重复背景。不要为了强调创新而补“首次”或不存在的理论保证。

### P2-08　SNR 与随机相位配对描述尚有歧义

- **位置：** `T/sections/07_experiments.tex:4`；`campaign_support.py:case`；`simulation.py:50–52`。
- **问题/影响：** 现在可从gain和噪声公式推断SNR，但没有明确它是脉内单采样SNR；若按完整3200样本记录平均，因M/N=0.1会差10dB。“preserving the clean pulse”字面上也与旋转干净信号不符；实际保留的是基础调制/时延/幅度和同一噪声。随机phase同一seed跨SNR复用，不是每条SNR独立抽取。
- **建议：** 明写 `10log10(|g|²/sigma_w²)` 的脉内定义，说明只旋转同一无噪模板的常相位，噪声原样保留，phase在seed内跨SNR共用。参数和数据不变。

### P2-09　图中的程序键名、拥挤图例与正文统计表达不协调

- **位置：** 现有PDF第13页Fig.3，以及后续消融图；`research/taes_baseline_redesign/campaign_plots.py:curves`。
- **问题/影响：** 图轴/图例直接显示 `Modulation_Accuracy`、`Hit_percent`、`CNN-mean:uniform_phase` 等实现键名，部分图例覆盖数据曲线。正文已使用正式方法名称，读者仍需自己映射；密集三子图在当前字号下阅读负担较高。第16–22页中多页为单个居中浮动图并有较大留白；Fig.9第19/20页的两个子图均显示为(a)，续页随机相位子图没有接续为(b)。这些是版式问题，不代表24页违反投稿页限。
- **建议：** 后续仅做图形展示层重排与正式术语映射，明确CNN家族均值、百分比单位，接续跨页子图编号；可在图注指向已有不确定性表，并检查浮动页布局。所有点值、坐标范围及统计定义保持不变，不删不利曲线。本轮没有重绘。

### P2-10　投稿元数据占位符仍未清理

- **位置：** `T/pc_drlu_draft.tex:19–33` 及PDF第1页。
- **问题/影响：** 作者单位、城市、邮箱、收稿日期、DOI等仍为占位符；其中单位/通信邮箱是作者必须确认的信息。24页本身不在本报告中判为违规，当前投稿类别和页限另见待核实项。
- **建议：** 作者按实际投稿流程补全需要填写的信息，模板自动生成的出版字段按投稿说明处理。不能编造单位、基金、作者身份或已获接收信息。

## 6. 待人工核实：不得当成已证实错误

| 编号／潜在等级 | 待核实事项与位置 | 为什么尚不能下结论 | 需要的确认／建议 |
|---|---|---|---|
| U1／P1 | 原创性边界；`T/sections/01_introduction.tex:22–31` 及COA/HMO/EXPP/DCFT相关段 | 本轮直接阅读了仓库COA/HMO作者稿及EXPP-I相关正文，并检查已有文献审计；没有完成覆盖该领域的最新系统检索，也没有逐一重读35篇全文 | 作者按最接近论文逐项确认“已知chirp、未知整数delay、未知gain、序列结构、先验和可用观测”的差别。当前没有足够依据声称缺了某一篇关键论文或该方法已被完整发表 |
| U2／P1 | 独立验证选择与预冻结时间顺序；`locked_config.json`、`validation/`、协议提交 | 代码/输出哈希相符，锁定文件和数据审计证据存在；本轮未对每项参数选择的完整历史人工重建，也无法从最终指标独立证明作者从未看过测试结果 | 作者确认锁定提交、首次生成/查看测试输出、基线选择记录的时间链。不能把“没发现泄漏”写成绝对无泄漏认证；也不能无证据指控泄漏 |
| U3／P1 | ambient/RIS拓扑、直达路径处理；P1-06所列位置 | 单通道缩减模型可成立，但具体物理场景和前端处理未给出 | 作者确认系统设定，只补真实假设，不宣称未运行的物理验证 |
| U4／P2 | 本版24页的投稿类别、页限、补充材料与开放代码入口；主PDF和论文末尾 | 本轮没有查询并核对当前TAES投稿政策；24页不自动代表超限，历史15页报告也不是当前合规依据 | 作者按实际文章类别、当前官方规定及投稿系统确认。若需缩短，只重排/精简表达或转移已有证据到明确补充材料，不删除不利结果或改统计口径 |

## 7. 已披露的局限：应保留，不重复包装成新发现

- GA初始配置只用一个独立验证seed簇选择，后续九seed审计显示另一初始化更好。当前正文和Conclusion已披露；这确实限制对“GA一般能力”的结论，但不允许事后用已观察测试集调参。本轮没有把冻结GA结果视为充分调参GA的上限。
- Full-delay EXPP-I在同一子集上略高hit、近似accuracy，且其硬决策排名不同于Proposed连续正则排名。当前稿已明确不能把这一比较归因于单一搜索覆盖因素，也没有宣称局部方法准确率普遍更优。
- trust-constr有28/36次运行至少一个阶段非正常收敛，81/4320阶段非success；可行不等于收敛，正文已正确限定诊断角色。
- CNN正实训练到随机相位的性能下降和fix/harm记录已如实保留。家族均值不是集成、训练seed SD不是记录bootstrap区间，当前表述大体正确。
- 正式数据只含单脉冲、常复增益、零脉内多普勒、理想状态及圆高斯噪声。随机常相位不等于时变相位鲁棒性；当前限制段已写清楚。
- 预算为合作式停止，可能没有可行incumbent；失败记录未删除，MAE/目标对可行输出有独立分母。当前自然运行与硬deadline没有混为严格同预算比较。

## 8. 建议修改顺序与作者审查清单

1. **先确认版本和数据身份：** 处理P1-02，指定英文当前稿和中文稿的准确关系；保留旧队列为档案，不混表。由作者确认U2时间链。
2. **补全可复现实验事实：** P1-01、P1-03、P1-04、P1-05优先；直接引用现有生成器、训练summary、锁定配置和基线定义，不更换算法、数据、checkpoint或结果。
3. **完善物理与创新边界：** 作者确认P1-06/U3，处理P2-04与P2-07，再完成U1针对性文献人工核实。保留现有正确的Profile-LS、EXPP证明和有限算法范围。
4. **补齐证据出口和控制细节：** P1-08/P1-09及P2-01；把已有条件分母、共同目标、统计方法和数值lambda控制规则写清楚。
5. **明确计算成本条件：** P1-07；用现有平台、worker、计时和预算记录说明258ms等数字的含义，不生成更有利的替代时间。
6. **最后处理局部文字、展示和投稿材料：** P2-05/P2-06/P2-08/P2-09/P2-10及U4。P2-02/P2-03作为后续独立边界修复项，明确不影响当前固定配置；本轮不动代码。

完成以上修改后的复核应检查“稿件表述是否对应已锁定事实”，不以提高accuracy、改变统计显著性或重新选择测试记录为目标。**本轮到本报告交付为止，等待作者Review；不自动执行任何建议修改。**

## 9. 审查方法来源

本报告采用 [scientific-critical-thinking 技能](/home/gzh/.agents/skills/scientific-critical-thinking/SKILL.md) 的证据提取、区分已知与未知、保持推断范围和可追溯建议方法；没有将它当作正式期刊审稿标准或统计正确性的替代。方法来源：Timothy Kassis, Vinayak Agarwal, Yuhuan He, Darshil Patel, Aubrey M. Brueckner (2026), [Scientific Agent Skills: A Library of Procedural Knowledge for Research Agents](https://arxiv.org/abs/2609.00065)，本轮核对当前arXiv记录。此署名仅为审查工具方法归属，未加入论文参考文献。
