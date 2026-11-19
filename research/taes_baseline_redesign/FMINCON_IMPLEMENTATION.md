# FMINCON-EXPP 实施契约

这是固定候选窗口内通用连续优化器控制，不是端到端盲同步基线。HMO 退出活动集合，历史映射与原文不删除。

对 z=[u;v]，m=u+jv，原目标三项系数严格为 1/2、α/2、−λ/2。解析梯度为 [Re(h);Im(h)]，h=|g|²|x|²m−conj(g)conj(x)y+αDᴴDm−λm。D 为开放端点一阶差分；M=1 时差分项为零。无解析Hessian，使用求解器自身拟牛顿机制，不声称核验了Hessian。

A=[I I; I −I; −I I; −I −I]，b=ones(4M,1)，稀疏存储。M=320 对应1280×640、2560非零元。没有额外非线性约束、圆约束或方形近似。

重要控制细节：原核每个gain pass冻结C=|g|²max|x|²+4α+1e-8，ρ=linspace(-1,5,R)，λ=ρC/2−1。FMINCON 每阶段充分优化而PG只做一步，因此后续增益一般不同；若各自重新构造C，将不能称作数值λ相同。本实现先由只读原PG路径生成数值λ矩阵，严格配对时双方共享该矩阵。FMINCON继续按其自身解更新g；相同的是公式和初始g，不声称中间g数值始终相同。准备路径的时间与PG计数单列，FMINCON总成本含准备成本；它不是免费暖启动。

原 m_sign_init 的±1±j可能在菱形外。为保持相同原始初值，双方收到同一未投影m0；FMINCON的初始不可行与求解器内部处理明确记录，不只为一方投影。允许显式传入同一个替代初值做敏感性检查，但不按真值挑初值。最终不修补或投影失败输出来伪造可行性；超过ConstraintTolerance或负exitflag的阶段保留并停止。

默认外层2、同伦60，α=6。interior-point、SpecifyObjectiveGradient=true；容差与迭代上限为待验证的实现设置，不是正式benchmark参数。每阶段温启动、内部稳定gain公式和原实轴优先硬量化均明确实现。最终精确拟合硬序列gain，外部全记录离散目标补回窗口外能量。各阶段目标在不同λ之间不可当作同一个单调序列。

没有 MATLAB 时：Python 只做独立代数镜像的中心差分和原Python EXPP控制路径核对，不运行连续优化器；镜像通过不等于MATLAB代码已执行或fmincon已验证。原生M=1…4枚举差、不同初值、stage退出、M=320 profiling必须由真实MATLAB脚本产生，不能用空值填充成通过。

官方API依据：https://www.mathworks.com/help/optim/ug/fmincon.html 。当前环境的Context7检索返回了不相关fminbnd片段，故以MathWorks fmincon官方页面为准。固定目标局部收敛不作全局保证。
