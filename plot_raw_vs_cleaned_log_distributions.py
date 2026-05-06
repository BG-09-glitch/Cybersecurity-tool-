"""
Comparison of raw versus cleaned log distributions (illustrative).

Cleaning pipeline (common for ML preprocessing):
  - strip leading/trailing whitespace per line
  - remove UTF-8 BOM from blob if present
  - collapse runs of whitespace to a single space (within each line)
  - drop lines that are empty after cleaning

Distributions shown: per-line character length and per-line word count.
"""
from __future__ import annotations

import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

OUT = Path(__file__).resolve().parent / "raw_vs_cleaned_log_distributions.png"

_WS = re.compile(r"\s+")


def clean_log_blob(text: str) -> list[str]:
    t = text.strip().lstrip("\ufeff")
    lines = []
    for raw in t.splitlines():
        s = _WS.sub(" ", raw.strip())
        if s:
            lines.append(s)
    return lines


def synthetic_noisy_syslog(n_lines: int, rng: np.random.Generator) -> str:
    """Generate messy multi-line text (extra spaces, tabs, blank lines)."""
    facilities = ("kern", "auth", "daemon", "user", "mail")
    verbs = ("Accepted", "Failed", "session", "connection", "refused", "GET", "POST")
    ips = [f"{rng.integers(1,223)}.{rng.integers(0,255)}.{rng.integers(0,255)}.{rng.integers(1,254)}" for _ in range(80)]

    parts: list[str] = []
    for _ in range(n_lines):
        pad_l = " " * int(rng.integers(0, 8))
        pad_r = "\t" * int(rng.integers(0, 3))
        mid_space = " " * int(rng.integers(1, 5))
        fac = rng.choice(facilities)
        v = rng.choice(verbs)
        ip = rng.choice(ips)
        # Messy spacing inside line
        line = (
            f"{pad_l}<{(rng.integers(12, 31))}> {fac}.{rng.integers(0,7)}: "
            f"{mid_space}{v}{mid_space}publickey  for  {ip}   port  {rng.integers(22, 65535)}  ssh2{pad_r}"
        )
        parts.append(line)
        if rng.random() < 0.08:
            parts.append("   \t  \n")  # junk blank line
    return "\n".join(parts)


def stats(lines: list[str]) -> tuple[np.ndarray, np.ndarray]:
    lens = np.array([len(s) for s in lines], dtype=np.int32)
    words = np.array([len(s.split()) for s in lines], dtype=np.int32)
    return lens, words


def main() -> None:
    rng = np.random.default_rng(7)
    blob = synthetic_noisy_syslog(12_000, rng)
    raw_lines = [ln for ln in blob.splitlines() if ln.strip()]
    cleaned = clean_log_blob(blob)

    raw_lens, raw_words = stats(raw_lines)
    cl_lens, cl_words = stats(cleaned)

    fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.0))
    fig.suptitle(
        "Comparison of raw versus cleaned log distributions\n"
        "(illustrative noisy syslog-like lines; cleaned = strip, BOM remove, whitespace collapsed, empty dropped)",
        fontsize=11,
        fontweight="bold",
        y=1.01,
    )

    bins_len = 55
    bins_w = np.arange(0, max(raw_words.max(), cl_words.max()) + 2) - 0.5

    axes[0, 0].hist(raw_lens, bins=bins_len, color="#1d4e89", alpha=0.85, edgecolor="white", linewidth=0.4)
    axes[0, 0].set_title("Line length (characters) — raw", fontsize=10)
    axes[0, 0].set_xlabel("Length")
    axes[0, 0].set_ylabel("Count")

    axes[0, 1].hist(cl_lens, bins=bins_len, color="#b45309", alpha=0.85, edgecolor="white", linewidth=0.4)
    axes[0, 1].set_title("Line length (characters) — cleaned", fontsize=10)
    axes[0, 1].set_xlabel("Length")
    axes[0, 1].set_ylabel("Count")

    axes[1, 0].hist(raw_words, bins=bins_w, color="#1d4e89", alpha=0.85, edgecolor="white", linewidth=0.4)
    axes[1, 0].set_title("Word count per line — raw", fontsize=10)
    axes[1, 0].set_xlabel("Words")
    axes[1, 0].set_ylabel("Count")

    axes[1, 1].hist(cl_words, bins=bins_w, color="#b45309", alpha=0.85, edgecolor="white", linewidth=0.4)
    axes[1, 1].set_title("Word count per line — cleaned", fontsize=10)
    axes[1, 1].set_xlabel("Words")
    axes[1, 1].set_ylabel("Count")

    fig.text(
        0.5,
        0.02,
        f"Raw non-empty lines: {len(raw_lines):,}   |   Cleaned lines: {len(cleaned):,}",
        ha="center",
        fontsize=8,
        style="italic",
        color="#444444",
    )

    plt.tight_layout(rect=[0, 0.04, 1, 0.96])
    fig.savefig(OUT, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved {OUT}")


if __name__ == "__main__":
    main()
