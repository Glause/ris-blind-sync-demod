# 内容与引用完整性检查

基线`23ae781`；机器证据：[verification.json](verification.json)；检查脚本：[verify_integrity.py](verify_integrity.py)。

## 本轮修正项

- 单记录正文与Fig.11 caption均写为**positive-only**；与冻结生成代码的positive_real家族、训练seed0一致。没有换checkpoint或生成新实验。
- Table I caption不再提及并不存在的CNN行；CNN结果仍在Table V。
- 第VII节明确Full-delay EXPP-I对照是描述性，而Proposed–AM-DP匹配子集比较属于预定主要检验，未再将后者误归为描述性比较。
- Full-delay EXPP-I与Proposed同时存在**搜索覆盖**和**跨窗口评分规则**差异的说明完整保留：前者为hard-decision exact-gain objective，后者为continuous regularized profile；没有宣称是单因素搜索范围消融。
- Fig.3–11的九个总图label都存在且有正文引用。Candidate-count和Search-radius分别为Fig.5、6，旧合并图label没有遗留引用。Fig.9同号续图不引入重复label，子图(a)/(b)正常。

## 数值、引用与比较范围

- 五张表的全部数值行按稿件显示精度与既有JSON对照通过；Table IV按作者压缩后的五列检查，没有补回已删列。
- Proposed正实/随机相位Accuracy仍为88.264%/87.442%；GA为65.043%/64.789%；Full-delay EXPP-I匹配子集Hit两条件均85.684%；随机相位下phase-augmented/positive-only CNN为90.599%/70.082%。稿件两位小数显示与之匹配。
- 全量每条件1200观测/200簇与匹配扫描子集468观测/78簇分开；固定窗口NLP36条单独诊断，未混入盲同步主表。
- 35个citation keys全部解析，参考文献编号[1]–[35]连续；没有未定义ref/citation、重复label或双重方括号。保留实际[编译标签](compiled_labels.aux)与[参考文献](compiled_bibliography.bbl)。
- 所有17个实验图PDF路径都存在并成功载入，文件SHA在verification.json。公式编号、Algorithm1/2及Proposition1正常。
- 未发现活跃英文源文件中的旧130000–130199测试范围、Oracle Block-Structure Control或固定16块作为一般模型先验的遗留。

## 修改边界与保护

相对23ae781，仅改变两个既有跟踪文件：

1. `sections/07_experiments.tex`：Fig.9分页为同号续图，实验末尾增加clearpage；不改作者正文。
2. `pc_drlu_draft.pdf`：新编译产物。

全部其他跟踪文件逐个SHA核验保持一致。对实验源文件另做结构比较：移除figure*块及新增clearpage/注释后，正文、公式、表格与23ae781相同；所有17条includegraphics的路径、选项、顺序逐项相同。

实验数据、数学模型、算法、checkpoint、原图PDF/EPS/PNG、绘图源文件及IEEEtaes.cls/IEEEtaes.bst均未修改。详见[protection.json](protection.json)。没有运行训练、生成测试数据或重新选择配置。

main、research/expp-i-ii-window-search、research/joint-w-m-optimization的原ref保持不变；本地原本不存在的joint-w分支未创建。PR#1仅作只读状态检查，保持Open、Draft、未合并。

本轮判定：**内容/引用及Table IV技术检查通过；图片小字与24页版面的紧凑度保留意见**，见[编译报告](COMPILE_REPORT.md)。
