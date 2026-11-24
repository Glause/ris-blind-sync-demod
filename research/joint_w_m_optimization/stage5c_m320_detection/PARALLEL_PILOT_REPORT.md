# Stage 5C 并行 Pilot 报告（非正式数据）

**数据** `results/pilot.json`（`non_formal=true`，前缀 `stage5c_m320_pilot`，**绝不进入正式 calib/test/H1 统计**）。
**机器** 16 逻辑核（Windows，spawn）；BLAS/OpenMP 线程=1；每 worker 独立 R1.4.1 contract；主进程写 checkpoint（pilot 不写正式 checkpoint）。
**方法** H0：workers∈{4,8,16}×2 批×(2w) 条；H1：6 SNR×6 模式×2=72 条（workers=8）。采样系统 CPU% 与主+子进程峰值 RSS。

## 1. H0 吞吐 / 资源 / 认证

| workers | batch | n | wall(s) | 吞吐(rec/s) | CPU% | 峰值RSS(MB) | 认证 | 失败 |
|---|---|---|---|---|---|---|---|---|
| 4 | 0 | 8 | 386.3 | 0.0207 | 26.8 | 432 | 8×CERTIFIED_UNIQUE | 0 |
| 4 | 1 | 8 | 355.0 | 0.0225 | 24.9 | 402 | 8×CERTIFIED_UNIQUE | 0 |
| 8 | 0 | 16 | 479.0 | 0.0334 | 51.8 | 815 | 16×CERTIFIED_UNIQUE | 0 |
| 8 | 1 | 16 | 577.1 | 0.0277 | 55.9 | 841 | 16×CERTIFIED_UNIQUE | 0 |
| 16 | 0 | 32 | 848.1 | 0.0377 | 87.2 | 1394 | 32×CERTIFIED_UNIQUE | 0 |
| 16 | 1 | 32 | 801.5 | 0.0399 | 82.1 | 1453 | 32×CERTIFIED_UNIQUE | 0 |

- 全部记录 **CERTIFIED_UNIQUE**，0 失败 ⇒ 并行不破坏认证。
- 吞吐随 workers 次线性增长：4→8→16 ≈ 0.0216→0.0306→0.0388 rec/s（16 核疑为 8 物理×超线程 + Fraction/内存带宽瓶颈），**不假设 16 workers 线性最优**。
- CPU% 与 workers/16 吻合（~25/50/85%），无过度订阅（BLAS=1）。
- 峰值 RSS：w4 ~0.4GB、w8 ~0.84GB、w16 ~1.45GB（主+workers），可承受。

## 2. H1 pilot（72 条，workers=8）

wall=157.2s，CPU 53.7%，RSS 833MB，0 失败。
按 SNR 平均单条 wall(s)：−4:33.72、−2:23.68、0:17.63、2:13.34、4:9.43、8:4.06。
按模式平均(s)：uniform_short 17.65、uniform_medium 18.18、uniform_long 14.79、nonuniform 18.00、random_blocks 17.63、samplewise 15.60（模式间差异小，SNR 主导）。

## 3. 结论

- 并行框架正确（认证全过、0 失败、无过度订阅、内存可控）。
- **最优 worker 数=16**（吞吐最高 0.0388 rec/s），但相对 8 仅 +27% 而内存 +73%；若内存受限选 8。详见 RESOURCE_ESTIMATE。
- pilot 仅用于预算与框架验证，**非正式**；正式 campaign 待授权。