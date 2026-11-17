# FMINCON 本轮验收报告（原生执行环境阻塞）

基线 `195e053815b39596c2757ec1ebc1eedd14f94868`，工作区原本干净，fetch 后确认远端与本地一致。日期2026-11-17。本轮交付实现、数学审查和受限验证，**不称 FMINCON 已完成原生正确性验收**。

## 研究决策与改动

活动矩阵已改为 Proposed、GA、Full-delay AM-DP、FMINCON-EXPP、Full-delay EXPP-I、MF/STCI、Proposed+CNN。FMINCON仅为固定窗口通用连续优化器控制，不是独立端到端盲同步算法。HMO退出活动集合；原映射、原文材料及历史审查字节不变。IMPLEMENTATION_PLAN更新，未改论文。

实现文件：methods/fmincon/ 下的 fmincon_expp.m、objective_gradient.m、build_diamond_constraints.m、default_config.m、make_context.m、evaluate_output.m、README.md；correctness/ 下的原生梯度、约束、枚举、跨语言控制及run_fmincon_checks.m；Python只含代数镜像与原PG控制，不含替代连续优化器。

## 环境与可执行性

PATH、/opt、/usr/local、/usr/local/MATLAB、/home/gzh/MATLAB及Python Engine探测未找到MATLAB；Octave也不存在。无法在没有MATLAB时判断Optimization Toolbox安装/许可证，不能写成已经核验许可证不可用。

MATLAB版本、Optimization Toolbox版本、原生fmincon路径/退出、原生函数和梯度计数、原生内存及求解计时均 **未运行/BLOCKED**。没有自动改用SciPy或其他求解器。

原生执行命令（具备环境后）：`matlab -singleCompThread -batch "addpath('research/taes_baseline_redesign/correctness'); run_fmincon_checks('<独立输出目录>')"`。先执行数学/约束/跨语言控制，再执行M=1…4两种初值的真实fmincon与枚举对照及M=320有限调用。输出JSON和MAT，失败检查在保存证据后报错；不删失败样本。

## 实际运行证据

命令：`OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=.:src /home/gzh/miniconda3/envs/radardiffusion/bin/python -m pytest research/taes_baseline_redesign/tests -q`。**137 passed**，日志见fmincon_pytest.txt。

运行 correctness/collect_fmincon_evidence.py 生成 fmincon_checks.json，export_control_fixture.py生成独立输入和原Python核控制夹具 fmincon_python_control.json。没有打开正式测试集或checkpoint来构造对照。

- Python独立实矩阵目标与复目标一致，解析梯度45组中心差分检查，最大缩放误差 **1.328e-08**。另有137项套件中的逐项容差断言。
- α固定6，覆盖不同复增益、负/零/正λ、近菱形边界、M=1及小尺寸。没有实现解析Hessian，不声称已验证Hessian。
- 四组线性不等式与绝对值菱形等价；M=320为1280×640、2560非零元。测试明确拒绝方形/圆内但菱形外的点。
- 这些是Python代数实现的实际结果，**不等于对应MATLAB代码已经执行**。

| M | Python控制与原PG连续输出最大差 | 原PG硬判决对离散枚举差 | FMINCON对照 |
|---|---|---|---|
| 1 | 0.0 | 0.0 | BLOCKED |
| 2 | 0.0 | 0.0 | BLOCKED |
| 3 | 0.0 | 0.0 | BLOCKED |
| 4 | 0.0 | 4.728947159377155 | BLOCKED |
| 320 | 0.0 | None | BLOCKED |

M320不做离散穷举。上表枚举差仅属于原Python EXPP-I，不冒充FMINCON结果；FMINCON枚举差、连续目标、准确率、退出和性能数字全部保持空值。测试不要求非凸求解器命中离散全局最优，枚举仅在测试器使用，优化器不调用它。

首次补充检查发现M=1控制连续输出偏差约9.57e-5，其他尺寸一致。确认是浮点求值顺序（倒数乘法、共轭乘积及模平方标量）的差异在退化单样本迭代中被放大后，只对齐新控制端的原核运算顺序；**未改原核、目标或误差阈值**，当前五个尺寸误差均0。MATLAB跨语言仍待真实执行，不因Python一致而宣布通过。

## 同初值与λ配对的控制范围

原λ的曲率随各轮g变化；求解器结果不同将导致自然自适应λ路径不同。本轮将原PG数值λ矩阵作为共享对照上下文，初始m/g完全相同，每阶段温启动，各自外层仍按相同稳定LS公式更新g。中间g数值不强行相同。参考路径准备耗时/PG工作量单列，并计入FMINCON含准备总耗时，不是未计费的Proposed解初始化。

最终连续目标除自身g外，另提供共享参考g、终端λ下的诊断，避免拿不同固定目标不加说明比较。最终采用原实轴优先QPSK量化，再用实际模板能量无稳定项精确refit，评价完整记录离散目标。原内部稳定项仍为1e-8，未改现有EXPP-I。

默认m_sign_init可能不在菱形内；两端接收同一原初值，不只替一方投影。每阶段保留before/after、λ、g、exitflag、约束残差、调用数与时间。初值不可行时不要求after≤before；不同λ阶段也不当作同一个单调目标。非有限/不可行输出显式失败，不用事后投影伪造可行性；正常退出不是全局证书。

## M=320 profiling及未决项

**原生profiling阻塞，未产生MATLAB速度/内存结论。** 已交付640变量/1280线性约束入口，α6、2轮/60同伦不变，每阶段interior-point设置SpecifyObjectiveGradient=true、容差1e-6/1e-8/1e-10、100迭代/1000函数评价；另设包含准备成本的60秒合作式总上限。上述数值是未标定的正确性/可行性默认设置，不是正式benchmark锁定参数。时间上限只能在求解器回调边界生效，不是硬实时保证。

原生脚本将记录MATLAB/工具箱版本、CPU/线程、退出状态、函数/梯度评价、retained-array字节数；whos不等于求解器原生峰值内存，真正峰值测量仍待环境验证。Python控制端耗时只用于记录执行，不与未来MATLAB跨语言耗时比较来声称优化器优势。

尚需在真实MATLAB环境执行：语法/API兼容性、实际稀疏约束、解析梯度、跨语言初值/λ/PG控制、FMINCON各阶段可行性、M=1…4枚举差及M320有限求解。原生不通过时保留失败，不进入B/C。

## ScanConfig修正与保护

ScanConfig按method自动给出AMConfig或EXPPConfig，并在入口拒绝不匹配类型/未知method；对应测试已通过。未修改原EXPP、GA或AM-DP目标。

共743个基线文件复核；只有计划、full_delay.py配置类型、test_scan.py这3个既有文件改变，其余基线文件字节不变。所有新内容均在研究目录。论文、原默认算法、仿真器、checkpoint、已有实验数据与HMO档案均不变；只对既有文件做原始字节完整性哈希，不加载/解析性能数据。main与两条W研究分支的引用与本轮开始快照一致，见fmincon_protection.json。

分批提交：8693210（计划/设计）、fd94cf0（MATLAB主实现）、d3c367b（数学/约束测试）、e2bd74e（配对控制与ScanConfig）、本报告所在提交（有限证据与阻塞验收）。修复和新增回归也收录在最后一批，原生执行仍不作通过结论。

**退出状态：实现交付、Python数学及接口审查PASS；真实MATLAB FMINCON正确性、小尺寸性能对照、M320 profiling为BLOCKED_ENVIRONMENT。完成本轮后停止等待研究审查，不进入B/C，不改论文结论。**
