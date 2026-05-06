"""
Render Table 4.1 — comparative model metrics (UNSW-NB15 held-out test).
Replace ROWS below with your Chapter 3 Section 3.7 aggregated results.
"""
from pathlib import Path
import textwrap

import matplotlib.pyplot as plt
from matplotlib.table import Table

# Edit these values to match your experiments (four attack types aggregated).
ROWS = [
    {
        "model": "Isolation Forest",
        "precision": 0.847,
        "recall": 0.812,
        "f1": 0.829,
        "auc_roc": 0.903,
        "fpr": 0.094,
    },
    {
        "model": "Local Outlier Factor",
        "precision": 0.821,
        "recall": 0.835,
        "f1": 0.828,
        "auc_roc": 0.891,
        "fpr": 0.112,
    },
    {
        "model": "One-Class SVM",
        "precision": 0.798,
        "recall": 0.771,
        "f1": 0.784,
        "auc_roc": 0.867,
        "fpr": 0.138,
    },
]

COL_LABELS = [
    "Model",
    "Precision",
    "Recall",
    "F1-score",
    "AUC-ROC",
    "FPR",
]


def fmt_float(x: float) -> str:
    return f"{x:.3f}"


def main() -> None:
    cell_text = []
    for r in ROWS:
        cell_text.append(
            [
                r["model"],
                fmt_float(r["precision"]),
                fmt_float(r["recall"]),
                fmt_float(r["f1"]),
                fmt_float(r["auc_roc"]),
                fmt_float(r["fpr"]),
            ]
        )

    fig_w = 11.5
    fig_h = 3.8 + 0.35 * len(ROWS)
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    ax.axis("off")

    n_rows = len(cell_text)
    n_cols = len(COL_LABELS)
    table = ax.table(
        cellText=cell_text,
        colLabels=COL_LABELS,
        loc="center",
        cellLoc="center",
        bbox=[0, 0, 1, 1],
    )
    assert isinstance(table, Table)
    table.auto_set_font_size(False)
    table.set_fontsize(10)

    for (row, col), cell in table.get_celld().items():
        cell.set_edgecolor("#333333")
        cell.set_linewidth(0.8)
        if row == 0:
            cell.set_facecolor("#e8e8e8")
            cell.get_text().set_fontweight("bold")
        else:
            cell.set_facecolor("#ffffff" if row % 2 else "#f5f5f5")

    fig.suptitle(
        "Table 4.1  Comparative performance (UNSW-NB15 held-out test partition)",
        fontsize=11,
        fontweight="bold",
        y=0.97,
    )
    caption = (
        "Five metrics per Chapter 3 Section 3.7 — precision, recall, F1-score, AUC-ROC, FPR — "
        "computed for each model and aggregated across all four attack types. "
        "Replace numeric cells with your experimental results."
    )
    ax.text(
        0.5,
        0.02,
        textwrap.fill(caption, width=118),
        transform=ax.transAxes,
        ha="center",
        fontsize=7.5,
        style="italic",
        color="#444444",
    )

    out = Path(__file__).resolve().parent / "table_4_1.png"
    fig.savefig(out, dpi=200, bbox_inches="tight", facecolor="white", edgecolor="none")
    plt.close(fig)
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
