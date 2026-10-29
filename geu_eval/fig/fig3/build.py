"""Figure 3: failure attribution by task and model."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from figure_utils import figure_args, require_arial, assemble_policy
args = figure_args("Render Figure 3.")
require_arial()


import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.font_manager import FontProperties
from matplotlib.lines import Line2D
from matplotlib.textpath import TextPath
from matplotlib.transforms import Bbox, blended_transform_factory

# (benchmark, Qwen [hint, generation, inference], Gemini [hint, generation, inference])
DATA = [
    ("ChartQAPro", [.4, .5, .1], [.3, .6, .1]),
    ("VSTAR", [.3, .7, 0], [.1, .9, 0]),
    ("ERQA", [.9, .1, 0], [.8, .2, 0]),
    ("MathVista", [.9, .1, 0], [.9, .1, 0]),
    ("Rover", [.9, .1, 0], [.7, .3, 0]),
    ("SAT", [.9, 0, .1], [.5, .2, .3]),
    ("VisualPuzzles", [1, 0, 0], [.7, .2, .1]),
]
ORDER = ["ChartQAPro", "VisualPuzzles", "VSTAR", "Rover", "MathVista", "SAT", "ERQA"]
HEADERS = ["Hint", "Generation", "Inference"]
COLORS = ["#D07D99", "#5194DA", "#94A95C"]  # soft pink, blue, green
LINK = "#C9C9C9"
GRID = "#E4E4E4"
GUIDE = "#F1F1F1"
TEXT = "#1A1A1A"
KEY = "#6E6E6E"

FONT_PT = 8.5  # caption size: key, headers, tick labels
NAME_FONT_PT = 7.0  # benchmark names, a step smaller
WIDTH_TEX_PT = 194.76982
AXES_HEIGHT_TEX_PT = 100.82301
TICKS_HEIGHT_TEX_PT = 11.5
LEGEND_HEIGHT_TEX_PT = 22.5
LEGEND_GAP_TEX_PT = 4.0
LABEL_GAP_TEX_PT = 3.0
RIGHT_MARGIN_TEX_PT = 4.5  # room for half of the last "100" tick label
COLUMN_GAP_TEX_PT = 9.0
XLIM = (-0.1, 1.1)
OPEN_PT = 4.4    # Gemini: open ring
FILLED_PT = 3.1  # Qwen: filled dot, drawn on top, so equal values show as a dot in a ring


def text_width_pt(text, size):
    """Width of a single line of Arial text at the given size, in TeX points."""
    path = TextPath((0, 0), text, size=size, prop=FontProperties(family="Arial"))
    return path.get_extents().width * 72.27 / 72


def main():
    plt.rcParams.update({"font.family": "Arial", "font.style": "normal",
                         "pdf.fonttype": 42, "ps.fonttype": 42,
                         "svg.fonttype": "none", "text.color": TEXT,
                         "font.size": FONT_PT})
    height = (TICKS_HEIGHT_TEX_PT + AXES_HEIGHT_TEX_PT
              + LEGEND_GAP_TEX_PT + LEGEND_HEIGHT_TEX_PT)
    fig = plt.figure(figsize=(WIDTH_TEX_PT / 72.27, height / 72.27), facecolor="white")
    rows = sorted(DATA, key=lambda r: ORDER.index(r[0]))
    ys = np.arange(len(rows))[::-1]
    # Longest name, the gap to the first column, and a small left margin, since glyph
    # outlines slightly underestimate the set width.
    label_w = (max(text_width_pt(name, NAME_FONT_PT) for name, _q, _g in rows)
               + LABEL_GAP_TEX_PT + 2.5)
    col_w = (WIDTH_TEX_PT - label_w - RIGHT_MARGIN_TEX_PT - 2 * COLUMN_GAP_TEX_PT) / 3
    axes = []
    for k in range(3):
        x0 = label_w + k * (col_w + COLUMN_GAP_TEX_PT)
        ax = fig.add_axes([x0 / WIDTH_TEX_PT, TICKS_HEIGHT_TEX_PT / height,
                           col_w / WIDTH_TEX_PT, AXES_HEIGHT_TEX_PT / height])
        ax.set_xlim(*XLIM)
        ax.set_ylim(-0.6, len(rows) - 0.4)
        for xv in (0, .5, 1):
            ax.axvline(xv, color=GRID, linewidth=.35, zorder=0)
        for y, (_name, qwen, gemini) in zip(ys, rows):
            ax.axhline(y, color=GUIDE, linewidth=.35, zorder=0)
            ax.plot([qwen[k], gemini[k]], [y, y], color=LINK, linewidth=.9,
                    solid_capstyle="butt", zorder=1)
            ax.scatter([gemini[k]], [y], s=OPEN_PT ** 2, facecolors="white",
                       edgecolors=COLORS[k], linewidths=.8, zorder=3)
            ax.scatter([qwen[k]], [y], s=FILLED_PT ** 2, color=COLORS[k],
                       linewidths=0, zorder=4)
        ax.set_yticks([])
        # Only 0 and 100 are labeled (the 50 line stays as a light guide), held inside
        # the column so neighbouring columns' scales don't run together.
        ax.set_xticks([0, 1], ["0", "100"], fontsize=FONT_PT)
        zero, hundred = ax.get_xticklabels()
        zero.set_horizontalalignment("left")
        hundred.set_horizontalalignment("right")
        ax.tick_params(axis="x", length=2.0, width=.4, pad=1.2, color=TEXT)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_linewidth(.4)
        axes.append(ax)
    # Benchmark names, right-aligned just left of the first column.
    names = blended_transform_factory(axes[0].transAxes, axes[0].transData)
    for y, (name, _q, _g) in zip(ys, rows):
        axes[0].text(-LABEL_GAP_TEX_PT / col_w, y, name, transform=names, ha="right",
                     va="center", fontsize=NAME_FONT_PT, clip_on=False)

    axes_top = TICKS_HEIGHT_TEX_PT + AXES_HEIGHT_TEX_PT
    legend_bottom = axes_top + LEGEND_GAP_TEX_PT
    # One header row, each header centered on its column's 50 mark, just above the plot.
    for k in range(3):
        x_mid = (label_w + k * (col_w + COLUMN_GAP_TEX_PT)
                 + col_w * (0.5 - XLIM[0]) / (XLIM[1] - XLIM[0])) / WIDTH_TEX_PT
        fig.text(x_mid, (legend_bottom + 1.0) / height, HEADERS[k], ha="center",
                 va="bottom", fontsize=FONT_PT, color=TEXT)
    # Qwen/Gemini key on the top line, centered over the three columns.
    key = [Line2D([], [], linestyle="none", marker="o", markersize=FILLED_PT,
                  markerfacecolor=KEY, markeredgewidth=0, label="Qwen"),
           Line2D([], [], linestyle="none", marker="o", markersize=OPEN_PT,
                  markerfacecolor="white", markeredgecolor=KEY,
                  markeredgewidth=.8, label="Gemini")]
    columns_mid = (label_w + (WIDTH_TEX_PT - RIGHT_MARGIN_TEX_PT - label_w) / 2) / WIDTH_TEX_PT
    fig.legend(handles=key, loc="upper center",
               bbox_to_anchor=(columns_mid, 1.0),
               ncol=2, frameon=False, fontsize=FONT_PT, handlelength=.9,
               handletextpad=.4, columnspacing=1.6, borderaxespad=0, borderpad=0)

    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    for text in fig.findobj(matplotlib.text.Text):
        if text.get_visible() and text.get_text():
            box = text.get_window_extent(renderer)
            assert fig.bbox.contains(box.x0, box.y0), text.get_text()
            assert fig.bbox.contains(box.x1, box.y1), text.get_text()
    out = args.out_dir / "fig3b"
    strips = {"-plot": (TICKS_HEIGHT_TEX_PT, axes_top),
              "-ticks": (0, TICKS_HEIGHT_TEX_PT),
              "-legend": (legend_bottom, height), "": (0, height)}
    for suffix, (bottom, top) in strips.items():
        crop = Bbox.from_extents(0, bottom / 72.27, WIDTH_TEX_PT / 72.27, top / 72.27)
        for ext in ["pdf", "svg", "png"]:
            fig.savefig(out.parent / f"{out.name}{suffix}.{ext}",
                        facecolor="white", bbox_inches=crop, pad_inches=0,
                        **({"dpi": 600} if ext == "png" else {}))
    svg = out.with_suffix(".svg").read_text(encoding="utf-8")
    out.with_suffix(".html").write_text(
        '<!doctype html><html><head><meta charset="utf-8"><title>Figure 3(b)</title>'
        '<style>html,body{margin:0;background:white}svg{display:block;width:100%;height:auto}</style>'
        '</head><body>' + svg[svg.index('<svg'):] + '</body></html>', encoding="utf-8")
    plt.close(fig)


if __name__ == "__main__":
    main()
    if not args.skip_latex:
        assemble_policy(args.out_dir)
