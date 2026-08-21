#!/usr/bin/env python3
import argparse
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib import font_manager as fm

LABEL = {
    "text": "Text",
    "text_cot": "Text CoT",
    "gen_1": "Gen 1",
    "gen_2": "Gen 2",
}

def pick_sans_font():
    preferred = ["Helvetica", "Arial", "Nimbus Sans", "DejaVu Sans"]
    available = {f.name for f in fm.fontManager.ttflist}
    for name in preferred:
        if name in available:
            return name
    return "DejaVu Sans"

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--out_pdf", default="scaling_gpu_hours.pdf")
    ap.add_argument("--out_png", default="scaling_gpu_hours.png")
    ap.add_argument("--x_label", default="GPU hours")
    ap.add_argument("--logx", action="store_true")
    args = ap.parse_args()

    df = pd.read_csv(args.csv).dropna(subset=["dataset", "method", "acc", "time"]).copy()
    df["dataset"] = df["dataset"].astype(str).str.strip()
    df["method"]  = df["method"].astype(str).str.strip()

    # Keep dataset order stable as they appear in file (avoid pandas sorting surprises)
    datasets = list(dict.fromkeys(df["dataset"].tolist()))

    sans = pick_sans_font()
    plt.rcParams.update({
        "text.usetex": False,
        "font.family": "sans-serif",
        "font.sans-serif": [sans, "DejaVu Sans", "Arial"],
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 11,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "axes.linewidth": 0.9,
        "lines.linewidth": 2.4,   # thicker lines for paper readability
        "legend.fontsize": 10,    # legend larger
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.bbox": "tight",
    })

    # --- Paper-friendly muted palette (ColorBrewer-ish) ---
    c_base = "#8f8f8f"  # baseline gray
    # Text scaling (blue gradient)
    c_cot_light = "#9ecae1"
    c_cot_dark  = "#08519c"
    # Visual scaling (orange gradient)
    c_gen_light = "#fdd0a2"
    c_gen_dark  = "#e6550d"

    # Markers (distinct but consistent)
    m_text = {"text": "o", "text_cot": "s"}
    m_gen  = {"gen_1": "^", "gen_2": "D"}

    # Slightly wider to fit a bottom legend
    fig, axes = plt.subplots(1, len(datasets), figsize=(8.0, 2.6), sharey=False)
    if len(datasets) == 1:
        axes = [axes]

    for ax, ds in zip(axes, datasets):
        sub = df[df["dataset"] == ds].set_index("method")

        def pt(m):
            return float(sub.loc[m, "time"]), float(sub.loc[m, "acc"])

        # Points
        x_text, y_text = pt("text")
        x_cot,  y_cot  = pt("text_cot")
        x_g1,   y_g1   = pt("gen_1")
        x_g2,   y_g2   = pt("gen_2")

        # --- Text curve: baseline -> CoT (blue gradient) ---
        ax.plot([x_text, x_cot], [y_text, y_cot], color=c_cot_dark, alpha=0.9)
        ax.scatter([x_text], [y_text], color=c_base, marker=m_text["text"], s=55, zorder=3, edgecolors="none")
        ax.scatter([x_cot],  [y_cot],  color=c_cot_dark, marker=m_text["text_cot"], s=55, zorder=3, edgecolors="none")

        # --- Visual curve: Gen×1 -> Gen×2 (orange gradient) ---
        ax.plot([x_g1, x_g2], [y_g1, y_g2], color=c_gen_dark, alpha=0.9)
        ax.scatter([x_g1], [y_g1], color=c_gen_light, marker=m_gen["gen_1"], s=55, zorder=3, edgecolors="none")
        ax.scatter([x_g2], [y_g2], color=c_gen_dark,  marker=m_gen["gen_2"], s=55, zorder=3, edgecolors="none")

        # Titles / labels
        ax.set_title(ds, pad=4, fontweight="bold")
        ax.set_xlabel(args.x_label)

        if ax is axes[0]:
            ax.set_ylabel("Accuracy (%)")
        else:
            ax.set_ylabel("")
            ax.tick_params(labelleft=False)

        # Clean axes: light horizontal grid only + remove top/right spines
        ax.grid(axis="y", linestyle="--", linewidth=0.6, alpha=0.25)
        ax.grid(axis="x", visible=False)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        # Limits with padding
        xs = np.array([x_text, x_cot, x_g1, x_g2], dtype=float)
        ys = np.array([y_text, y_cot, y_g1, y_g2], dtype=float)

        x_min, x_max = xs.min(), xs.max()
        if args.logx:
            ax.set_xscale("log")
            ax.set_xlim(x_min * 0.85, x_max * 1.15)
        else:
            ax.set_xlim(x_min - 0.06 * (x_max - x_min + 1e-9), x_max + 0.06 * (x_max - x_min + 1e-9))

        ax.set_ylim(max(0.0, ys.min() - 6.0), min(100.0, ys.max() + 6.0))

    # ---- Single shared legend BELOW the plots ----
    legend_elements = [
        Line2D([0], [0], color=c_base, marker=m_text["text"], linestyle="None", markersize=7, label="Text"),
        Line2D([0], [0], color=c_cot_dark, marker=m_text["text_cot"], linestyle="None", markersize=7, label="Text CoT"),
        Line2D([0], [0], color=c_gen_light, marker=m_gen["gen_1"], linestyle="None", markersize=7, label="Gen 1"),
        Line2D([0], [0], color=c_gen_dark, marker=m_gen["gen_2"], linestyle="None", markersize=7, label="Gen 2"),
    ]

    fig.legend(
        handles=legend_elements,
        loc="lower center",
        ncol=4,
        frameon=False,
        bbox_to_anchor=(0.5, -0.03),
        columnspacing=1.2,
        handletextpad=0.6,
    )

    plt.subplots_adjust(wspace=0.28, bottom=0.25)  # extra room for legend
    fig.savefig(args.out_pdf)
    fig.savefig(args.out_png, dpi=300)
    plt.close(fig)
    print(f"Saved {args.out_pdf} and {args.out_png}")

if __name__ == "__main__":
    main()
