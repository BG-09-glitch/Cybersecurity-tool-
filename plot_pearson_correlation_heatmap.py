"""
Pearson correlation heat map across candidate flow-CSV features (this tool's 15-D vector).

Uses the same synthetic generator + ``extract_features_xy`` as ``app.py`` so labels match
the anomaly-detection feature space. Saved as PNG for thesis / reports.
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

# Import after matplotlib init avoids AGG backend issues in some environments
from app import FEATURE_NAMES_FLOW, SimulationEngine, extract_features_xy, parse_flow_csv_rows

OUT = Path(__file__).resolve().parent / "pearson_correlation_candidate_features.png"


def main() -> None:
    rng_seed = 42
    n = 8_000
    eng = SimulationEngine(seed=rng_seed)
    csv_text, _rows = eng.generate_dataset(parameters={"count": n, "anomaly_fraction": 0.15})
    rows_raw, _ = parse_flow_csv_rows(csv_text)
    X, _ = extract_features_xy(rows_raw)
    if X.shape[0] < 2:
        raise SystemExit("Need at least 2 rows for correlation.")

    # Variables = columns of X
    R = np.corrcoef(X, rowvar=False)
    # numerical noise can yield NaN on constant cols; replace with 0 for plotting
    R = np.nan_to_num(R, nan=0.0, posinf=1.0, neginf=-1.0)

    names = list(FEATURE_NAMES_FLOW)
    d = len(names)
    assert R.shape == (d, d), (R.shape, d)

    fig, ax = plt.subplots(figsize=(10.5, 9.0))
    im = ax.imshow(R, cmap="coolwarm", vmin=-1.0, vmax=1.0, aspect="equal")

    ax.set_xticks(np.arange(d))
    ax.set_yticks(np.arange(d))
    ax.set_xticklabels(names, rotation=75, ha="right", fontsize=7)
    ax.set_yticklabels(names, fontsize=7)

    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Pearson r", rotation=270, labelpad=18)

    for i in range(d):
        for j in range(d):
            v = R[i, j]
            col = "white" if abs(v) > 0.55 else "black"
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", color=col, fontsize=5.2)

    fig.suptitle(
        "Pearson correlation heat map across candidate features\n"
        f"(synthetic flow logs, n={X.shape[0]:,} rows; feature extraction matches /api/analyze flow mode)",
        fontsize=11,
        fontweight="bold",
        y=0.98,
    )

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(OUT, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved {OUT}")


if __name__ == "__main__":
    main()
