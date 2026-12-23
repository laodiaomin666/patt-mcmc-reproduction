"""Build full-experiment tables and heatmaps from results/full_summary.csv."""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
FIG = ROOT / "report" / "figures"

DATASET_ORDER = ["German credit", "Pima diabetes", "Red wine quality", "GP census", "50D multivariate exponential"]
METHOD_ORDER = ["PATT-ESS", "PATT-GPSS", "HRUSS", "AdaRWM", "NUTS"]


def fmt(mean, std):
    if pd.isna(mean):
        return "-"
    if pd.isna(std):
        return f"{mean:.2f}"
    return f"{mean:.2f} ± {std:.2f}"


def pivot_text(df, metric):
    p = df.pivot_table(index="dataset_label", columns="method", values=[f"{metric}_mean", f"{metric}_std"])
    lines = []
    header = "| 数据集 | " + " | ".join(METHOD_ORDER) + " |"
    lines.append(header)
    lines.append("|---" * (len(METHOD_ORDER) + 1) + "|")
    for ds in DATASET_ORDER:
        if ds not in p.index:
            continue
        cells = []
        for m in METHOD_ORDER:
            if m not in p.columns.get_level_values(1):
                cells.append("-")
            else:
                cells.append(fmt(p.loc[ds, (f"{metric}_mean", m)], p.loc[ds, (f"{metric}_std", m)]))
        lines.append(f"| {ds} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def heatmap(df, metric, fname, title):
    p = df.pivot_table(index="dataset_label", columns="method", values=f"{metric}_mean")
    p = p.reindex(index=DATASET_ORDER, columns=METHOD_ORDER)
    vals = p.to_numpy(dtype=float)
    logvals = np.log10(vals)
    fig, ax = plt.subplots(figsize=(9, 4.8))
    im = ax.imshow(logvals, aspect="auto", cmap="viridis")
    ax.set_xticks(range(len(METHOD_ORDER)))
    ax.set_xticklabels(METHOD_ORDER, rotation=20, ha="right")
    ax.set_yticks(range(len(DATASET_ORDER)))
    ax.set_yticklabels(DATASET_ORDER)
    for i in range(vals.shape[0]):
        for j in range(vals.shape[1]):
            ax.text(j, i, f"{vals[i, j]:.2f}", ha="center", va="center", color="white", fontsize=8)
    ax.set_title(title)
    fig.colorbar(im, ax=ax, label=f"log10({metric})")
    fig.tight_layout()
    fig.savefig(FIG / fname, dpi=220)
    plt.close(fig)


def main():
    df = pd.read_csv(RES / "full_summary.csv")
    (RES / "full_tables.md").write_text(
        "\n\n".join([
            "# 补全版实验汇总表（3 seeds，均值 ± 标准差）",
            "## Mean IAT（越低越好）",
            pivot_text(df, "Mean IAT"),
            "## TDE/ES（越低越好）",
            pivot_text(df, "TDE/ES"),
            "## ES/s（越高越好，受运行时间影响）",
            pivot_text(df, "ES/s"),
            "## Accuracy（仅 BLR 数据集）",
            pivot_text(df, "Accuracy"),
        ]),
        encoding="utf-8",
    )
    heatmap(df, "Mean IAT", "fig_full_iat.png", "Mean IAT (lower is better)")
    heatmap(df, "TDE/ES", "fig_full_tdees.png", "TDE per effective sample (lower is better)")
    print("full tables and heatmaps written")


if __name__ == "__main__":
    main()
