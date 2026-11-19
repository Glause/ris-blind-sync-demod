# Stage B 输入与边界审计

固定协议：[profiling_protocol.json](../../research/taes_baseline_redesign/samplewise_exact_ml/profiling_protocol.json)。

仅使用record seeds **120010、120011**、SNR **0dB**，尺寸M160/M320、正实及随机常相位两物理条件，共8个条件观测、只有**两个record-seed簇**。每方法每条件三次新进程计时，总84次运行；重复计时不是新的独立信号。没有六SNR性能比较，也没有生成新正式测试seed。

## M320：复用已有验证数组

从`results/taes_final_review/validation/{positive_real,uniform_phase}.inputs.npz`取第110、111行，以对应samplewise方法的历史记录核对seed、SNR、真实时延、phi及完整sample SHA。实际数组身份逐一匹配。只读取验证身份与输入，不调用旧blockwise/oracle实验代码。

这些seed属于明确声明的历史validation范围120000–120049，与已知正式test范围9999–10198、130000–130199、1001000–1001199及原训练20000–22399分离。它们**曾参与早期TAES评分/相位验证**，因此不是未观察确认集；只是当前campaign单seed GA调参120000及九seed补审计120001–120009之外的验证记录。没有把这种使用历史抹去，也没有基于本次数据选参数。

## M160：现有API自然支持

原SimulationConfig允许bandwidth参数。使用未修改的`generate_synthetic_case(SimulationConfig(bandwidth=5e6,snr_db=0,seed=...))`，保持默认tp=8us、prt=80us，其原有fs=4B规则自然得到fs20MHz、M160、N1600、L1441。没有修改仿真器、默认配置文件或冻结campaign。

这是**新的validation配置变体**，不是新正式测试集。M320为B10MHz/fs40MHz、N3200/L2881，不能把跨尺寸差异表述成仅改变M、其他物理参数全相同。保持生成器既有调制过程，不向优化器提供段数、保持时间或边界。

两种增益相位在同一尺寸/seed内配对：只旋转干净脉冲，保留噪声、真实序列和距离。phi来自历史规则SeedSequence([seed,271828])，M160生成后独立检查噪声一致性。正实约束诊断只运行于正实物理条件，复增益诊断运行两种相位，未把正实假设与任意复增益混称。

完整来源、配置、原文件/样本SHA见[input_manifest.json](stage_b/input_manifest.json)；8个输入快照在stage_b/inputs/。源代码和协议在Stage B前锁定为[source_lock.json](stage_b/source_lock.json)。结果汇总代码在推理结束后新增，不被锁定推理路径调用。

## 执行与计费

串行、绑定逻辑CPU0、BLAS/OMP/MKL各一线程；每条记录/方法/重复为新进程。初始化、相关矩阵、全窗口优化计入推理计时；解释器/导入、读盘、写盘及独立微型代数warmup排除，setup/warmup另存，不伪称冷启动总延迟。Full-delay EXPP-I的只读适配使用原LS-EXPP-I及既有gain/cost辅助函数，先用独立M3代数输入warmup，未免费调用Proposed最终解。

每个推理全扫描访问所有1441/2881窗口。复增益full_window每窗口恰一次Phase Sweep；其后单独重建获胜窗口的事件轨迹，不用于选解、不计入推理时间，必须与推理计数区分：

- 推理Phase Sweep：**51,864**次，与其全部合法窗口数相同。
- 计时后单独的获胜窗口轨迹重建：**24**次，故这些worker进程实际总调用为**51,888**，不能把51,864称为整个进程的全部调用。
- 正实闭式推理：**25,932**次，无公共相位Sweep。
- Full-delay参考另有192个独立微型代数warmup窗口，不使用validation初始化；warmup成本已披露。

详情见[CALL_ACCOUNTING.json](stage_b/CALL_ACCOUNTING.json)。120s安全watchdog未触发；没有预算截断、早停、上界或省略窗口。84/84完成，失败数0，所有完整扫描coverage=1。没有实现B1来加速。
