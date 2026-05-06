"""
Detection performance vs contamination (Isolation Forest, LOF) and vs nu (One-Class SVM).

Contamination / nu shape how many points the model treats as outliers; this sweep shows
global F1 and recall against synthetic ground-truth labels on mixed flow traffic.

Output: detection_performance_vs_contamination.png
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import f1_score, recall_score

from app import (
    SimulationEngine,
    detect_anomalies_isolation_forest,
    detect_anomalies_local_outlier_factor,
    detect_anomalies_one_class_svm,
    extract_features_xy,
    parse_flow_csv_rows,
)

OUT = Path(__file__).resolve().parent / "detection_performance_vs_contamination.png"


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
    # LOF cost grows sharply with n; keep moderate size for sweep plots.
    n = 5_000
    eng = SimulationEngine(seed=42)
    csv_text, _ = eng.generate_dataset(
        attack_type="mixed",
        parameters={"count": n, "anomaly_fraction": 0.12},
    )
    rows_raw, _ = parse_flow_csv_rows(csv_text)
    X, _ = extract_features_xy(rows_raw)
    y_true = _labels_from_rows(rows_raw)

    if len(np.unique(y_true)) < 2:
        raise SystemExit("Need both normal and attack labels.")

    ratios = np.linspace(0.02, 0.45, 12)
    f1_if: list[float] = []
    f1_lof: list[float] = []
    rec_if: list[float] = []
    rec_lof: list[float] = []

    for c in ratios:
        p_if, _ = detect_anomalies_isolation_forest(X, contamination=float(c))
        p_lof, _ = detect_anomalies_local_outlier_factor(X, contamination=float(c))
        p_if = np.asarray(p_if, dtype=np.int32)
        p_lof = np.asarray(p_lof, dtype=np.int32)
        f1_if.append(float(f1_score(y_true, p_if, zero_division=0)))
        f1_lof.append(float(f1_score(y_true, p_lof, zero_division=0)))
        rec_if.append(float(recall_score(y_true, p_if, zero_division=0)))
        rec_lof.append(float(recall_score(y_true, p_lof, zero_division=0)))

    f1_ocsvm: list[float] = []
    rec_ocsvm: list[float] = []
    for nu in ratios:
        p, _ = detect_anomalies_one_class_svm(X, nu=float(nu), gamma="scale")
        p = np.asarray(p, dtype=np.int32)
        f1_ocsvm.append(float(f1_score(y_true, p, zero_division=0)))
        rec_ocsvm.append(float(recall_score(y_true, p, zero_division=0)))

    fig, axes = plt.subplots(3, 1, figsize=(9.5, 9.0), sharex=False)
    fig.suptitle(
        "Detection performance under varied contamination / nu\n"
        f"synthetic mixed flows (n={X.shape[0]:,}; ~12% attacks); anomaly prediction vs binary label",
        fontsize=11,
        fontweight="bold",
        y=0.99,
    )

    axes[0].plot(ratios, f1_if, "o-", color="#1d4e89", lw=2, markersize=4, label="Isolation Forest")
    axes[0].plot(ratios, f1_lof, "s-", color="#b45309", lw=2, markersize=4, label="Local Outlier Factor")
    axes[0].set_ylabel("F1-score", fontsize=10)
    axes[0].set_xlabel("Contamination", fontsize=10)
    axes[0].set_ylim(-0.05, 1.05)
    axes[0].legend(loc="best", fontsize=9)
    axes[0].grid(True, alpha=0.35)

    axes[1].plot(ratios, rec_if, "o-", color="#1d4e89", lw=2, markersize=4, label="Isolation Forest")
    axes[1].plot(ratios, rec_lof, "s-", color="#b45309", lw=2, markersize=4, label="Local Outlier Factor")
    axes[1].set_ylabel("Recall", fontsize=10)
    axes[1].set_xlabel("Contamination", fontsize=10)
    axes[1].set_ylim(-0.05, 1.05)
    axes[1].legend(loc="best", fontsize=9)
    axes[1].grid(True, alpha=0.35)

    axes[2].plot(ratios, f1_ocsvm, "^-", color="#047857", lw=2, markersize=4, label="F1-score")
    axes[2].plot(ratios, rec_ocsvm, "v--", color="#0f766e", lw=2, markersize=4, label="Recall")
    axes[2].set_ylabel("Score", fontsize=10)
    axes[2].set_xlabel("One-Class SVM nu (upper bound on fraction of outliers)", fontsize=10)
    axes[2].set_ylim(-0.05, 1.05)
    axes[2].legend(loc="best", fontsize=9)
    axes[2].grid(True, alpha=0.35)

    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(OUT, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved {OUT}")


if __name__ == "__main__":
    main()
