"""
Illustrative plot: feature distributions before vs after StandardScaler (z-score).
Synthetic features use different scales/skews so the effect of scaling is visible.
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.preprocessing import StandardScaler

OUT = Path(__file__).resolve().parent / "feature_distribution_before_after_standardscaler.png"


def main() -> None:
    rng = np.random.default_rng(42)
    n = 6_000

    # Deliberately mixed scales / shapes (typical of raw engineered features)
    f_a = rng.normal(8_500.0, 900.0, n)
    f_b = rng.uniform(0.0, 1.0, n)
    f_c = rng.lognormal(mean=0.0, sigma=0.55, size=n)
    f_d = rng.poisson(lam=12.0, size=n).astype(np.float64)

    X = np.column_stack([f_a, f_b, f_c, f_d])
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    titles = [
        "Feature A\n(~large magnitude)",
        "Feature B\n(~uniform [0, 1])",
        "Feature C\n(lognormal)",
        "Feature D\n(Poisson counts)",
    ]

    fig, axes = plt.subplots(2, 4, figsize=(13.5, 6.0), sharey=False)
    fig.suptitle(
        "Feature distribution before and after StandardScaler normalisation\n"
        "(illustrative synthetic features — different raw scales, comparable after scaling)",
        fontsize=11,
        fontweight="bold",
        y=1.02,
    )

    for j in range(4):
        axes[0, j].hist(
            X[:, j],
            bins=45,
            color="#2c5282",
            edgecolor="white",
            linewidth=0.4,
            alpha=0.92,
        )
        axes[0, j].set_title(titles[j], fontsize=9)
        axes[0, j].set_xlabel("Raw value", fontsize=8)
        if j == 0:
            axes[0, j].set_ylabel("Count", fontsize=9)

        axes[1, j].hist(
            X_scaled[:, j],
            bins=45,
            color="#c05621",
            edgecolor="white",
            linewidth=0.4,
            alpha=0.92,
        )
        axes[1, j].set_title("After StandardScaler", fontsize=9)
        axes[1, j].set_xlabel("Scaled value (z-score)", fontsize=8)
        if j == 0:
            axes[1, j].set_ylabel("Count", fontsize=9)

    plt.tight_layout()
    fig.savefig(OUT, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved {OUT}")


if __name__ == "__main__":
    main()
