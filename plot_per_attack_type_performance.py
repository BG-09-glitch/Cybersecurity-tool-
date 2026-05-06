"""
Per-attack-type detection performance (F1 and recall) for the three models.

For each attack type, we take the subset of rows that are **normal** or **that attack** only
(one-vs-rest), and treat the detector’s anomaly flag as a binary classifier (attack = positive).
This matches common IDS reporting: “how well do we catch DoS when only comparing to normal traffic?”

Input: synthetic mixed flows with ``attack_type`` and ``label`` from ``SimulationEngine``.
Output: per_attack_type_detection_performance.png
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

OUT = Path(__file__).resolve().parent / "per_attack_type_detection_performance.png"

ATTACK_TYPES = ("dos", "ddos", "bruteforce", "scan")
CONTAMINATION = 0.1
NU_OCSVM = 0.1


def _norm_atype(s: str) -> str:
    t = (s or "").strip().lower()
    if t in ("brute_force", "bruteforce"):
        return "bruteforce"
    return t


def main() -> None:
    n = 12_000
    eng = SimulationEngine(seed=42)
    csv_text, _ = eng.generate_dataset(
        attack_type="mixed",
        parameters={"count": n, "anomaly_fraction": 0.15},
    )
    rows_raw, _ = parse_flow_csv_rows(csv_text)
    X, _ = extract_features_xy(rows_raw)
    atypes = np.array([_norm_atype(r.get("attack_type", "")) for r in rows_raw], dtype=object)

    models: list[tuple[str, object, str]] = [
        (
            "Isolation Forest",
            detect_anomalies_isolation_forest(X, contamination=CONTAMINATION)[0],
            "#1d4e89",
        ),
        (
            "Local Outlier Factor",
            detect_anomalies_local_outlier_factor(X, contamination=CONTAMINATION)[0],
            "#b45309",
        ),
        (
            "One-Class SVM",
            detect_anomalies_one_class_svm(X, nu=NU_OCSVM, gamma="scale")[0],
            "#047857",
        ),
    ]

    f1_m: dict[str, list[float]] = {name: [] for name, _, _ in models}
    rec_m: dict[str, list[float]] = {name: [] for name, _, _ in models}

    for name, pred_arr, _color in models:
        pred = np.asarray(pred_arr, dtype=np.int32)

        for atk in ATTACK_TYPES:
            mask = (atypes == "normal") | (atypes == atk)
            if mask.sum() < 5 or (atypes[mask] == atk).sum() < 2:
                f1_m[name].append(float("nan"))
                rec_m[name].append(float("nan"))
                continue
            y_true = (atypes[mask] == atk).astype(np.int32)
            y_pred = pred[mask]
            f1_m[name].append(float(f1_score(y_true, y_pred, zero_division=0)))
            rec_m[name].append(float(recall_score(y_true, y_pred, zero_division=0)))

    x = np.arange(len(ATTACK_TYPES))
    width = 0.25
    fig, (ax0, ax1) = plt.subplots(2, 1, figsize=(10.0, 8.0), sharex=True)
    fig.suptitle(
        "Per-attack-type detection performance (one-vs-rest vs normal only)\n"
        f"synthetic mixed flows, n={X.shape[0]:,}; IF/LOF contamination={CONTAMINATION}, OCSVM nu={NU_OCSVM}",
        fontsize=11,
        fontweight="bold",
        y=0.98,
    )

    for i, (name, _, color) in enumerate(models):
        off = (i - 1) * width
        ax0.bar(
            x + off,
            f1_m[name],
            width,
            label=name,
            color=color,
            edgecolor="white",
            linewidth=0.5,
        )
        ax1.bar(
            x + off,
            rec_m[name],
            width,
            label=name,
            color=color,
            edgecolor="white",
            linewidth=0.5,
        )

    ax0.set_ylabel("F1-score", fontsize=10)
    ax0.set_ylim(0, 1.05)
    ax0.legend(loc="lower right", fontsize=9)
    ax0.grid(True, axis="y", alpha=0.35)

    ax1.set_ylabel("Recall (detection rate)", fontsize=10)
    ax1.set_ylim(0, 1.05)
    ax1.set_xticks(x)
    ax1.set_xticklabels([a.upper() for a in ATTACK_TYPES])
    ax1.set_xlabel("Attack type", fontsize=10)
    ax1.grid(True, axis="y", alpha=0.35)
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    fig.savefig(OUT, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved {OUT}")


if __name__ == "__main__":
    main()
