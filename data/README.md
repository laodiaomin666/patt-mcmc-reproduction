# data/（数据）

> 当前状态：**数据已下载**；本目录与 `code_official/data/` 保留相同副本。

## 计划数据

- `german_credit_data_numeric.txt`：German credit，1000 条、24 特征；
- `pima_diabetes.csv`：Pima diabetes，768 条、8 原始特征；
- `red_wine_quality.csv`：Red wine quality，1599 条、11 原始特征；
- `breast_cancer_wisconsin_diagnostic.csv`：Breast cancer，569 条、30 特征；
- `acs2015_county_data.csv`：US census，GP 回归实验用。

## 说明

- 这些数据来自 PATT 官方仓库；
- 本项目只使用其中的 German credit（必需）和 Pima/Wine（可选）；
- 不修改原始数据，预处理在 `src/targets.py` 或实验脚本里完成。
