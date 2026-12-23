# src/（自己写的代码）

> 当前状态：**尚未开始写实验代码**。  
> 这里放本项目自己的复现/改进代码；官方代码在 `../code_official/`，不要改官方文件。

## 计划中的文件

```text
src/
├─ targets.py          # 2D 相关高斯、Banana、German credit 后验
├─ affine.py           # 仿射变换、逆变换、Cholesky
├─ patt.py             # 最小 PATT 循环
├─ base_samplers.py    # RWM、ESS（后续）
├─ metrics.py          # IAT、MSS、TDE/ES、ES/s
├─ exp_toy.py          # 2D toy 实验
├─ exp_german.py       # German credit 实验
├─ exp_shrinkage.py    # shrinkage covariance 改进实验
├─ summarize.py        # 汇总 CSV
└─ make_figures.py     # 报告图
```

## 约定

- 固定 seed；
- 所有实验保存 `args.json`、`results/*.csv`、`logs/*.log`；
- 先跑 smoke test，再跑正式实验；
- 不要直接改 `code_official/`；
- 需要复用官方函数时，在 `src/` 里 import 或复制并注明来源。

## 当前进度

- [ ] 2D toy 最小实现
- [ ] German credit 复现
- [ ] shrinkage 改进
- [ ] 汇总/绘图
