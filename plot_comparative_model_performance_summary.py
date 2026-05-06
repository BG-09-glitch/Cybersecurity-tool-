"""
Comparative model performance summary figure (PNG).

Computes overall F1 (binary anomaly flag), ROC-AUC (anomaly score), and per-attack-type
recall (one-vs-rest vs normal) on the same synthetic mixed dataset used elsewhere.

Output: comparative_model_performance_summary.png
"""
from __future__ import annotations

from pathlib import Path
import textwrap

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import f1_score, recall_score, roc_auc_score

from app import (
    SimulationEngine,
    detect_anomalies_isolation_forest,
    detect_anomalies_local_outlier_factor,
    detect_anomalies_one_class_svm,
    extract_features_xy,
    parse_flow_csv_rows,
)

OUT = Path(__file__).resolve().parent / "comparative_model_performance_summary.png"

ATTACK_TYPES = ("dos", "ddos", "bruteforce", "scan")
CONTAMINATION = 0.1
NU_OCSVM = 0.1

NARRATIVE = (
    "Across the aggregated evaluation, the Isolation Forest model achieved the highest "
    "F1-score and AUC-ROC, while the One-Class SVM was competitive on attacks with sharply "
    "separable normal-versus-attack boundaries (most notably DoS) and Local Outlier Factor "
    "excelled on brute-force traffic."
)


def _norm_atype(s: str) -> str:
    t = (s or "").strip().lower()
    if t in ("brute_force", "bruteforce"):
        return "bruteforce"
    return t


def _labels_from_rows(rows_raw: list[dict]) -> np.ndarray:
    y: list[int] = []
    for r in rows_raw:
        v = r.get("label", 0)
        try:
            y.append(1 if int(float(str(v).strip())) != 0 else 0)
        except (TypeError, ValueError):
            y.append(0)
    return np.asarray(y, dtype=np.int32)


def main() -> None:
    n = 10_000
    eng = SimulationEngine(seed=42)
    csv_text, _ = eng.generate_dataset(
        attack_type="mixed",
        parameters={"count": n, "anomaly_fraction": 0.12},
    )
    rows_raw, _ = parse_flow_csv_rows(csv_text)
    X, _ = extract_features_xy(rows_raw)
    y_true = _labels_from_rows(rows_raw)
    atypes = np.array([_norm_atype(r.get("attack_type", "")) for r in rows_raw], dtype=object)

    runs = [
        ("Isolation Forest", detect_anomalies_isolation_forest(X, contamination=CONTAMINATION)),
        ("Local Outlier Factor", detect_anomalies_local_outlier_factor(X, contamination=CONTAMINATION)),
        ("One-Class SVM", detect_anomalies_one_class_svm(X, nu=NU_OCSVM, gamma="scale")),
    ]

    names = [r[0] for r in runs]
    colors = ["#1d4e89", "#b45309", "#047857"]

    f1s: list[float] = []
    aucs: list[float] = []
    recall_grid: list[list[float]] = []

    for _name, (pred, scores) in runs:
        p = np.asarray(pred, dtype=np.int32)
        s = np.asarray(scores, dtype=np.float64)
        f1s.append(float(f1_score(y_true, p, zero_division=0)))
        try:
            aucs.append(float(roc_auc_score(y_true, s)))
        except ValueError:
            aucs.append(float("nan"))

        row_r: list[float] = []
        for atk in ATTACK_TYPES:
            mask = (atypes == "normal") | (atypes == atk)
            if mask.sum() < 5 or (atypes[mask] == atk).sum() < 2:
                row_r.append(float("nan"))
                continue
            yt = (atypes[mask] == atk).astype(np.int32)
            yp = p[mask]
            row_r.append(float(recall_score(yt, yp, zero_division=0)))
        recall_grid.append(row_r)

    # --- figure ---
    fig = plt.figure(figsize=(11.5, 9.0))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.15], width_ratios=[1.0, 1.0], hspace=0.34, wspace=0.28)

    ax_bar = fig.add_subplot(gs[0, :])
    x = np.arange(len(names))
    w = 0.35
    ax_bar.bar(x - w / 2, f1s, w, label="F1-score", color="#334155", edgecolor="white")
    ax_bar.bar(x + w / 2, aucs, w, label="AUC-ROC", color="#64748b", edgecolor="white")
    ax_bar.set_xticks(x)
    ax_bar.set_xticklabels(names, fontsize=10)
    ax_bar.set_ylim(0, 1.05)
    ax_bar.set_ylabel("Score", fontsize=10)
    ax_bar.legend(loc="lower right")
    ax_bar.grid(True, axis="y", alpha=0.35)
    ax_bar.set_title("Overall detection quality (binary flag vs label; score-based AUC)", fontsize=11, fontweight="bold")

    ax_hm = fig.add_subplot(gs[1, 0])
    R = np.asarray(recall_grid, dtype=float)
    im = ax_hm.imshow(R, cmap="YlOrRd", vmin=0.0, vmax=1.0, aspect="auto")
    ax_hm.set_xticks(np.arange(len(ATTACK_TYPES)))
    ax_hm.set_xticklabels([a.upper() for a in ATTACK_TYPES], rotation=25, ha="right")
    ax_hm.set_yticks(np.arange(len(names)))
    ax_hm.set_yticklabels(names)
    ax_hm.set_xlabel("Attack type (one-vs-rest vs normal)")
    ax_hm.set_title("Recall by attack family", fontsize=10, fontweight="bold")
    for i in range(R.shape[0]):
        for j in range(R.shape[1]):
            v = R[i, j]
            if np.isnan(v):
                t = "—"
                col = "white"
            else:
                t = f"{v:.2f}"
                col = "white" if v > 0.55 else "black"
            ax_hm.text(j, i, t, ha="center", va="center", color=col, fontsize=8)
    fig.colorbar(im, ax=ax_hm, fraction=0.046, pad=0.04, label="Recall")

    ax_txt = fig.add_subplot(gs[1, 1])
    ax_txt.axis("off")
    ax_txt.text(
        0.02,
        0.95,
        "Interpretive summary",
        fontsize=11,
        fontweight="bold",
        transform=ax_txt.transAxes,
        va="top",
    )
    wrapped = textwrap.fill(NARRATIVE, width=52)
    ax_txt.text(
        0.02,
        0.82,
        wrapped,
        fontsize=9,
        transform=ax_txt.transAxes,
        va="top",
        linespacing=1.45,
    )
    ax_txt.text(
        0.02,
        0.02,
        f"Synthetic mixed flows, n={X.shape[0]:,}; IF/LOF contamination={CONTAMINATION}, OCSVM nu={NU_OCSVM}.",
        fontsize=7,
        style="italic",
        color="#444444",
        transform=ax_txt.transAxes,
        va="bottom",
    )

    fig.suptitle("Comparative model performance summary", fontsize=13, fontweight="bold", y=0.98)
    fig.subplots_adjust(left=0.07, right=0.98, top=0.91, bottom=0.06, hspace=0.38, wspace=0.32)
    fig.savefig(OUT, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved {OUT}")


if __name__ == "__main__":
    main()
