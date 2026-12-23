# PATT 复现实验代码

> 本 README 是 GitHub 代码仓库版。  
> 本仓库只包含**代码与数据**；实验报告、结果、agent 日志和 workflow 说明在课程提交文件夹中，不在本仓库内。  
> 最后更新：2026-12-24 01:30

## 原论文与代码

- 论文：**Parallel Affine Transformation Tuning of Markov Chain Monte Carlo**
- 作者：Philip Schär, Michael Habeck, Daniel Rudolf
- 会议：ICML 2024
- 原论文代码：https://github.com/microscopic-image-analysis/patt_mcmc
- 原论文：https://proceedings.mlr.press/v235/schar24a.html

`code_official/code/` 是从原论文代码中保留的运行所需模块，方便本仓库直接运行；原始实现和 notebook 请见上面的原论文代码链接。

## 本仓库内容

```text
.
├─ src/                     # 本实验新增代码
├─ code_official/code/      # 原论文运行所需模块
├─ data/                    # 五个数据集
├─ README.md
└─ requirements.txt
```

### `src/`：本实验新增代码

| 文件 | 作用 |
|---|---|
| `src/exp_toy.py` | 2D 相关高斯：No PATT vs PATT-ESS |
| `src/exp_german.py` | German credit 预实验（1 seed） |
| `src/exp_shrinkage.py` | shrinkage covariance 改进实验 |
| `src/exp_full.py` | 补全实验：3 seeds × 5 数据集 × 5 方法 |
| `src/targets_full.py` | German/Pima/Wine/GP census/50D MVE 的目标函数 |
| `src/nuts_targets.py` | NumPyro NUTS 的模型定义 |
| `src/seed_utils.py` | 固定官方代码中的随机种子 |
| `src/make_figures.py` | 生成 2D toy / shrinkage 图 |
| `src/make_full_tables.py` | 生成补全实验表、热力图 |
| `src/speed_gpss.py` | PATT-GPSS 测速 |
| `src/speed_nuts.py` | NumPyro NUTS 测速 |
| `src/test_official_patt.py` | 官方 PATT-ESS 接口测试 |
| `src/smoke_full.py` | 补全实验冒烟测试 |

核心文件是：

```text
src/exp_full.py
src/targets_full.py
src/nuts_targets.py
src/exp_shrinkage.py
```

### `data/`：数据集

| 文件 | 内容 |
|---|---|
| `german_credit_data_numeric.txt` | German credit，1000×25（24 特征 + 标签） |
| `pima_diabetes.csv` | Pima diabetes，768×9 |
| `red_wine_quality.csv` | Red wine quality，1599×12 |
| `breast_cancer_wisconsin_diagnostic.csv` | Breast cancer，569×33 |
| `acs2015_county_data.csv` | ACS census，3220×37 |

数据来自 PATT 官方仓库。`breast_cancer` 数据集在原始代码中存在，但本次补全实验没有使用它。

## 运行环境

```text
Python 3.13（实测）
numpy
scipy
pandas
matplotlib
scikit-learn
tqdm
numpyro
jax
```

安装：

```bash
pip install -r requirements.txt
```

## 运行顺序

在仓库根目录运行：

```bash
python src/exp_toy.py
python src/exp_german.py
python src/exp_shrinkage.py
python src/exp_full.py
python src/make_figures.py
python src/make_full_tables.py
```

说明：

- `exp_full.py` 会跑 75 个 run（5 数据集 × 5 方法 × 3 seeds），本次机器上约 17 分钟；
- `exp_full.py` 需要 `numpyro` 和 `jax`；如果只跑 PATT-ESS / PATT-GPSS / HRUSS / AdaRWM，可以先把 NUTS 部分注释掉；
- 实验输出会写到 `results/`，图会写到 `report/figures/`；这些输出目录在运行时会自动创建；
- `make_full_tables.py` 依赖 `results/full_summary.csv`，所以要在 `exp_full.py` 之后运行。

## 实验设置

- 数据集：German credit、Pima diabetes、Red wine quality、GP census、50D multivariate exponential；
- 方法：PATT-ESS、PATT-GPSS、HRUSS、AdaRWM、NumPyro NUTS；
- 主实验：3 seeds × 4 chains × 5000 iterations；
- AdaRWM：25000 iterations；
- NUTS：4 chains，1000 warmup + 2000 samples；
- GESS 未运行；
- NUTS 使用 NumPyro 实现，原论文使用 Stan；
- 原论文的迭代规模为 20k/50k/100k，本仓库统一使用 5000，绝对数值不能逐项对齐论文。

## 本次实验的改进

`src/exp_shrinkage.py` 实现了 shrinkage covariance PATT：

```text
Σ_shrink = (1 - λ) Σ_n + λ μ I
μ = tr(Σ_n) / d
```

在 50D 相关高斯上比较了 standard PATT 与 shrinkage-PATT。

## 其他材料在哪里

以下内容保留在课程提交文件夹中，**不在本 GitHub 仓库内**：

```text
report/         # 实验报告 LaTeX 源码、PDF、报告图
results/        # 实验结果 CSV、表格、总结
paper/          # 论文 PDF、论文笔记
agent日志/      # agent 对话与决策记录
workflow/       # SKILL.md、复现 SOP
```

课程提交文件夹的 `README.md` 或对应说明文件会解释这些材料。

## 已知限制

- GESS 未运行；
- NUTS 使用 NumPyro，不是论文的 Stan；
- 迭代规模小于论文原始规模；
- Wine 在 5000 次迭代下 PATT-GPSS 没有显示论文 100000 次迭代中的优势；
- 2D toy 和 shrinkage 仍是单 seed 预实验；
- 原论文代码没有在本仓库中完整复制，只保留运行所需模块。

## 引用

```text
Schär P, Habeck M, Rudolf D.
Parallel Affine Transformation Tuning of Markov Chain Monte Carlo.
ICML 2024, PMLR 235: 43571–43607.
```
