# TAES 第二轮版式验收

基线`23ae781`；日期2026-11-17；分支`refactor/taes-paper-and-cleanup`。

最新PDF：**24页**，完整TeX/BibTeX流程成功。Table IV、所有总图引用、CNN家族归属和比较范围说明通过核验；Fig.9页高溢出及实验图排在参考文献后的问题已通过浮动分页修复。**不将本轮标为无保留的出版版式通过**：原图中的小图例仍偏小，通栏纵排造成较多图版页和留白。

- [最新PDF](https://github.com/Glause/ris-blind-sync-demod/blob/bd18d24/manuscript/IEEE_TAES_regular_template_latex/pc_drlu_draft.pdf)
- [编译和逐图版式报告](COMPILE_REPORT.md)
- [内容、引用和保护完整性报告](INTEGRITY_REPORT.md)
- [24张逐页截图](PAGES.md)、[全文缩略图](https://github.com/Glause/ris-blind-sync-demod/blob/13f8f74d6f3db81fbb160882b6ba0213c85ec276/reports/taes_layout_23ae781/layout_overview.png)
- [完整编译控制台](compile_console.txt)、[最终TeX日志](latex_engine.log)、[BibTeX日志](bibtex.log)
- [机器核验结果](verification.json)、[变更保护](protection.json)

仅新增Fig.9的同号续图分页及实验末尾clearpage；未缩小任何includegraphics尺寸，未修改正文论述、实验数字、公式、算法、checkpoint、图像源文件或IEEE官方模板。
