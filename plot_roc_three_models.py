"""
ROC curves for the three unsupervised detectors (Isolation Forest, LOF, One-Class SVM).

Uses labeled synthetic flow data from ``SimulationEngine`` and the same feature extraction
and scoring as ``app.py``. Scores are anomaly rankings (higher = more suspicious); ROC uses
ground-truth ``label`` (0 normal, 1 attack).

Output: roc_curves_three_models.png
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import auc, roc_curve

from app import (
    SimulationEngine,
    detect_anomalies_isolation_forest,
    detect_anomalies_local_outlier_factor,
    detect_anomalies_one_class_svm,
    extract_features_xy,
    parse_flow_csv_rows,
)

OUT = Path(__file__).resolve().parent / "roc_curves_three_models.png"

# Match typical UI defaults
CONTAMINATION = 0.1
NU_OCSVM = 0.1


def main() -> None:
    rng_seed = 42
    n = 10_000
    eng = SimulationEngine(seed=rng_seed)
    csv_text, _ = eng.generate_dataset(
        attack_type="mixed",
        parameters={"count": n, "anomaly_fraction": 0.12},
    )
    rows_raw, _ = parse_flow_csv_rows(csv_text)
    X, parsed = extract_features_xy(rows_raw)

    y_list: list[int] = []
    for pl in parsed:
        if "label" not in pl:
            raise SystemExit("Missing labels in parsed rows — need labeled flow CSV.")
        y_list.append(int(pl["label"]))
    y_true = np.asarray(y_list, dtype=np.int32)

    if len(np.unique(y_true)) < 2:
        raise SystemExit("ROC needs both normal and attack rows.")

    models = [
        (
            "Isolation Forest",
            lambda: detect_anomalies_isolation_forest(X, contamination=CONTAMINATION),
            "#1d4e89",
        ),
        (
            "Local Outlier Factor",
            lambda: detect_anomalies_local_outlier_factor(X, contamination=CONTAMINATION),
            "#b45309",
        ),
        (
            "One-Class SVM",
            lambda: detect_anomalies_one_class_svm(X, nu=NU_OCSVM, gamma="scale"),
            "#047857",
        ),
    ]

    fig, ax = plt.subplots(figsize=(8.5, 7.5))
    for name, run, color in models:
        _pred, scores = run()
        s = np.asarray(scores, dtype=np.float64)
        fpr, tpr, _ = roc_curve(y_true, s)
        roc_auc = auc(fpr, tpr)
        ax.plot(fpr, tpr, lw=2.2, color=color, label=f"{name} (AUC = {roc_auc:.3f})")

    ax.plot([0, 1], [0, 1], "k--", lw=1.0, alpha=0.55, label="Chance (AUC = 0.500)")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.05)
    ax.set_xlabel("False positive rate", fontsize=11)
    ax.set_ylabel("True positive rate", fontsize=11)
    ax.set_title(
        "ROC curves — three detection models\n"
        f"(synthetic mixed flows, n={X.shape[0]:,}; scores from unsupervised detectors vs label)",
        fontsize=11,
        fontweight="bold",
    )
    ax.legend(loc="lower right", fontsize=9)
    ax.grid(True, alpha=0.35)
    ax.set_aspect("equal", adjustable="box")
    fig.tight_layout()
    fig.savefig(OUT, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved {OUT}")


if __name__ == "__main__":
    main()
