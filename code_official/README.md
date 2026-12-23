# PATT 官方代码与数据

> 来源：https://github.com/microscopic-image-analysis/patt_mcmc  
> 来源 commit：`8a2aaf7e5e5c6b8aa09fb819bce496c3b0aafd05`（记录于 2026-12-23）  
> 用途：课程报告复现与改进的参考实现；**未修改官方代码**。

## 目录

```text
code_official/
├─ code/          # 官方 Python 模块
├─ notebooks/     # 官方 6 个主实验 notebook
└─ data/          # 官方数据（下载后放入；根目录 data/ 也会放一份）
```

## 已下载的官方模块

- `patt_mcmc.py`：并行 PATT 主流程；
- `att_mcmc.py`：单链 ATT；
- `affine_transformations.py`：仿射变换与逆变换；
- `mcmc_utils.py`：IAT/MSS/TDE 等指标；
- `gibbsian_polar_slice_sampling.py`：GPSS base sampler；
- `elliptical_slice_sampling.py`：ESS base sampler；
- `random_walk_metropolis.py`：RWM；
- `parallel_plain_sampling.py`：朴素并行采样；
- `README.md`：官方代码说明；
- `requirements.txt`：官方依赖清单。

### 已补齐的官方辅助模块

以下模块主要服务于 NUTS/GESS/绘图/HRUSS/RSUSS 实验，已经下载：

- `stan_utils.py`
- `sampling_utils.py`
- `standard_sampling_functions_gen.py`
- `random_scan_uniform_slice_sampling.py`
- `hit_and_run_uniform_slice_sampling.py`
- `generalized_elliptical_slice_sampling.py`
- `plotting_functions.py`

## 已下载的官方主实验 notebook

- `BLR_German_credit_data.ipynb`
- `BLR_breast_cancer_data.ipynb`
- `BLR-FE_Pima_diabetes_data.ipynb`
- `BLR-FE_wine_quality_data.ipynb`
- `Bayesian_hyperparameter_inference_for_GP_regression_census_data.ipynb`
- `Bayesian_inference_with_multivariate_exponential_distributions.ipynb`

## 官方数据

数据文件已下载到：

- `code_official/data/`
- 根目录 `data/`

文件：

- `german_credit_data_numeric.txt`
- `pima_diabetes.csv`
- `red_wine_quality.csv`
- `breast_cancer_wisconsin_diagnostic.csv`
- `acs2015_county_data.csv`

## 注意

- 官方 notebook 使用 Stan 做 NUTS/GESS 对比；如果本机没有 Stan，可以先跳过这两类方法。
- 官方 notebook 的完整实验规模较大（例如 10 条链 × 20k/100k 迭代 × 6 个采样器），第一次跑请先缩小 `n_its` / `n_chains`。
- 本项目自己的实验代码放在根目录 `src/`，不要直接改 `code_official/` 里的文件；需要修改时复制到 `src/` 或单独记录 diff。
- 官方仓库未声明 license；课程学习用途请保留出处和引用。
