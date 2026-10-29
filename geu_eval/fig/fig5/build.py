"""Figure 5: text and visual scaling."""
import math
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from figure_utils import figure_args, require_arial
args = figure_args("Render Figure 5.")
require_arial()


import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.lines import Line2D
from matplotlib.textpath import TextPath
from matplotlib.patches import Patch, Rectangle, Wedge
from matplotlib.transforms import Bbox, blended_transform_factory

# (benchmark, Text CoT, Gen 1, Gen 2): changes vs. the text-only baseline, in points.
# ERQA Gen 1: 42.8 - 44.3 = -1.5 percentage points.
ROWS = [
    ("ChartQAPro", 15.8, -2.1, -4.1),
    ("ERQA", -7.6, -1.5, -7.6),
    ("MathVista", 2.5, -3.9, -5.6),
]

# Green = better, purple = worse, light purple = one generation call (the reference's
# light/dark pairs). Failure categories: purple = bad hint, blue = bad generation,
# lime = bad inference, as in the failure-attribution figure. Text and lines are near-black.
C_POS = "#62B78C"
C_NEG = "#9471D8"
C_PALE = "#E0D4F3"
C_THIRD = "#B1D464"
C_HINT = "#9471D8"
C_GEN = "#4E71F7"
C_BLACK = "#1A1A1A"
C_GRID = "#DDDDDD"

# Optional thin outline for each fill, in a darker shade of the same hue (empty = none).
EDGE = {}
EDGE_LW = 0.6


def edge_for(color):
    return EDGE.get(color, "none")

# Share of wrong answers attributable to each pipeline stage.
FAILURES = [("Bad hint", 66, C_HINT), ("Bad generation", 28, C_GEN),
            ("Bad inference", 6, C_THIRD)]

# Text CoT plus one generation call (thinking + visual aug.) vs. text-only, from Table 5b:
# ChartQAPro 51.2 - 40.8, ERQA 28.8 - 44.3, MathVista 60.8 - 61.2. Same order as ROWS.
BOTH = [10.4, -15.5, -0.4]


def mean(values):
    return sum(values) / len(values)


# Panel (d): mean change over all three benchmarks.
MODALITY = [("+ text", mean([r[1] for r in ROWS])), ("+ vision", mean([r[2] for r in ROWS])),
            ("+ both", mean(BOTH))]

OUT_DIR = args.out_dir
YS = [2.0, 1.0, 0.0]
YLIM = (-0.42, 2.42)
BAR_H = 0.50
BAR_H_PAIR = 0.38
BAR_DY = 0.20
FONT_SCALE = 0.88  # Match the apparent text size of the other paper figures.
FONT_REDUCTION_PT = 1.0  # Uniform one-point reduction across all figure text.
LABEL_PT = 9.0
TITLE_Y_TOP = 0.938
TITLE_Y_BOTTOM = 0.448


def font_pt(size):
    return size * FONT_SCALE - FONT_REDUCTION_PT


def fp(size, weight=400):
    return fm.FontProperties(family="Arial", size=font_pt(size), weight="bold" if weight >= 600 else "normal")


def sign_color(v: float) -> str:
    return C_POS if v > 0 else C_NEG


def tint(hex_color: str, alpha: float) -> str:
    """Flatten a colour against white so bars stay opaque over the grid."""
    r, g, b = (int(hex_color[i:i + 2], 16) for i in (1, 3, 5))
    return "#" + "".join(f"{round(alpha * c + (1 - alpha) * 255):02x}" for c in (r, g, b))


def readable_on(hex_color: str) -> str:
    channels = [int(hex_color[i:i + 2], 16) / 255 for i in (1, 3, 5)]
    linear = [v / 12.92 if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4 for v in channels]
    luminance = sum(v * w for v, w in zip(linear, (0.2126, 0.7152, 0.0722)))
    return C_BLACK if (luminance + 0.05) / 0.05 >= 1.05 / (luminance + 0.05) else "#FFFFFF"


def bar_label(ax, x_end, y, text, pad):
    """Value label just past the free end of a bar."""
    right = x_end > 0
    ax.text(x_end + (pad if right else -pad), y, text,
            ha="left" if right else "right", va="center",
            fontproperties=fp(8.2), color=C_BLACK)


def fmt(v: float) -> str:
    if v > 0:
        return f"+{v:.1f}"
    if v < 0:
        return f"−{abs(v):.1f}"
    return "0.0"


def style_axes(ax):
    ax.tick_params(axis="x", length=2.8, width=0.65, color=C_BLACK, pad=1.4, labelsize=font_pt(8.6))
    ax.tick_params(axis="y", length=0, pad=1.2)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#777777")
    ax.spines["bottom"].set_linewidth(0.55)
    ax.set_axisbelow(True)
    ax.set_facecolor("white")


def table_grid(ax, vlines):
    """Equidistant dashed grid, skipping the x=0 baseline."""
    for xv in vlines:
        if abs(xv) < 1e-9:
            continue
        ax.axvline(xv, color=C_GRID, linestyle=(0, (2.4, 1.8)), linewidth=0.5, zorder=0)
    for yv in (0.5, 1.5):
        ax.axhline(yv, color=C_GRID, linestyle=(0, (2.4, 1.8)), linewidth=0.5, zorder=0)


def panel_title(ax, text, y):
    """Centred on the axes but pinned to a figure-level y, so titles in the
    same row share a baseline even when the axes differ in height.
    """
    ax.text(
        0.5, y, text,
        transform=blended_transform_factory(ax.transAxes, ax.figure.transFigure),
        ha="center", va="bottom",
        fontproperties=fp(LABEL_PT, 400), color=C_BLACK, clip_on=False,
    )


def corner_legend(ax, handles, loc="lower right", anchor=(0.985, 0.018)):
    ax.legend(
        handles=handles,
        loc=loc,
        bbox_to_anchor=anchor,
        ncol=1,
        frameon=True,
        fancybox=False,
        edgecolor="none",
        facecolor="white",
        framealpha=0.94,
        fontsize=font_pt(8.4),
        handletextpad=0.30,
        labelspacing=0.28,
        borderaxespad=0.0,
        borderpad=0.22,
        labelcolor=C_BLACK,
    )


def panel_failure_pie(ax):
    """Use a compact right-hand legend and a side annotation for the 6% wedge.

    The shorter vertical data range enlarges the circle without adding height.
    """
    ax.set_aspect("equal")
    ax.axis("off")

    start = 169.2  # Center the 6% wedge at nine o'clock, clear of the legend.
    for _name, pct, color in FAILURES:
        sweep = 3.6 * pct
        end = start - sweep
        ax.add_patch(
            Wedge((0.0, 0.0), 1.0, end, start, facecolor=color,
                  edgecolor=edge_for(color), linewidth=EDGE_LW if EDGE else 0, zorder=3)
        )

        mid = math.radians(start - sweep / 2.0)
        if sweep >= 45.0:
            ax.text(0.60 * math.cos(mid), 0.60 * math.sin(mid), f"{pct}%",
                    ha="center", va="center", fontproperties=fp(8.8),
                    color=readable_on(color), zorder=5)
        else:
            ax.plot([1.02 * math.cos(mid), 1.17 * math.cos(mid)],
                    [1.02 * math.sin(mid), 1.17 * math.sin(mid)],
                    color=C_BLACK, linewidth=0.6, zorder=5)
            ax.text(1.22 * math.cos(mid), 1.22 * math.sin(mid), f"{pct}%",
                    ha="right" if math.cos(mid) < 0 else "left",
                    va="center", fontproperties=fp(8.8),
                    color=C_BLACK, zorder=5)
        start = end

    ax.legend(handles=[Patch(facecolor=color, edgecolor=edge_for(color), linewidth=EDGE_LW if EDGE else 0, label=name)
                       for name, _pct, color in FAILURES],
              loc="upper left", bbox_to_anchor=(1.13, .95),
              bbox_transform=ax.transData, ncol=1, frameon=False,
              prop=fp(8.3), handlelength=1.05, handleheight=.7,
              handletextpad=.30, labelspacing=.27,
              borderpad=.2, borderaxespad=0)

    ax.set_xlim(-1.6, 2.5)
    ax.set_ylim(-1.03, 1.03)


def panel_modality(ax):
    ax.set_ylim(*YLIM)
    table_grid(ax, [-2, 0, 2, 4])

    for i, (_name, v) in enumerate(MODALITY):
        y = YS[i]
        ax.barh(y, v, height=BAR_H, color=sign_color(v),
                edgecolor=edge_for(sign_color(v)), linewidth=EDGE_LW if EDGE else 0, zorder=3)
        bar_label(ax, v, y, fmt(v), 0.235)  # Label padding for the displayed x range

    ax.set_yticks(YS)
    ax.set_yticklabels([m[0] for m in MODALITY], fontproperties=fp(LABEL_PT), color=C_BLACK)
    ax.set_xlim(-4.4, 6.4)
    ax.set_xticks([-2, 0, 2, 4])
    ax.set_xticklabels(["−2", "0", "2", "4"], fontproperties=fp(8.6), color=C_BLACK)
    style_axes(ax)


def panel_visual_scaling(ax):
    """Grouped bars: pale = one generation call, full = two. Every value here is
    negative, so both legend swatches carry the regression colour.
    """
    ax.set_ylim(*YLIM)
    corner_legend(
        ax,
        [
            Patch(facecolor=C_PALE, edgecolor=edge_for(C_PALE), linewidth=EDGE_LW if EDGE else 0, label="1× Gen"),
            Patch(facecolor=C_NEG, edgecolor=edge_for(C_NEG), linewidth=EDGE_LW if EDGE else 0, label="2× Gen"),
        ],
        loc="upper left",
        anchor=(0.012, 0.982),
    )

    table_grid(ax, [-8, -6, -4, -2, 0])

    for i, (_name, _cot, g1, g2) in enumerate(ROWS):
        y = YS[i]
        for v, dy, pale in ((g1, BAR_DY, True), (g2, -BAR_DY, False)):
            face = C_PALE if pale else sign_color(v)
            ax.barh(y + dy, v, height=BAR_H_PAIR, color=face,
                    edgecolor=edge_for(face), linewidth=EDGE_LW if EDGE else 0, zorder=3)
            bar_label(ax, v, y + dy, fmt(v), 0.26)

    ax.set_yticks(YS)
    ax.set_yticklabels([r[0] for r in ROWS], fontproperties=fp(LABEL_PT), color=C_BLACK)
    ax.set_xlim(-9.9, 0.45)
    ax.set_xticks([-8, -4, 0])
    ax.set_xticklabels(["−8", "−4", "0"], fontproperties=fp(8.6), color=C_BLACK)
    style_axes(ax)


def panel_text_scaling(ax):
    ax.set_ylim(*YLIM)
    table_grid(ax, [-10, -5, 0, 5, 10, 15])

    for i, (_name, cot, _g1, _g2) in enumerate(ROWS):
        y = YS[i]
        ax.barh(y, cot, height=BAR_H, color=sign_color(cot),
                edgecolor=edge_for(sign_color(cot)), linewidth=EDGE_LW if EDGE else 0, zorder=3)
        bar_label(ax, cot, y, fmt(cot), 0.55)

    ax.set_xlim(-12.8, 21.8)
    ax.set_xticks([-10, 0, 10, 15])
    ax.set_xticklabels(["−10", "0", "+10", "+15"], fontproperties=fp(8.6), color=C_BLACK)
    style_axes(ax)
    # Visual scaling now sits above this panel, so label its benchmark rows
    # independently instead of sharing labels with the panel on the left.
    ax.set_yticks(YS)
    ax.set_yticklabels([r[0] for r in ROWS], fontproperties=fp(LABEL_PT), color=C_BLACK)
    ax.tick_params(axis="y", labelleft=True)


def compact_panels(fig, pie, mod, vis, txt):
    """Pack visible panel contents around the cross with equal 6 pt padding.

    Align a/c plotting rectangles; center the pie itself in its quadrant.
    Titles share a baseline within each row and stay outside the data regions.
    """
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    to_inches = fig.dpi_scale_trans.inverted()
    fw, fh = fig.get_size_inches()
    cx, cy = fw * 0.516, fh * 0.513
    gap = 4.0 / 72.0

    def bounds(ax):
        if ax is pie:
            # Exclude the invisible axes rectangle around the pie and legend.
            artists = list(ax.patches) + list(ax.lines) + list(ax.texts)
            if ax.get_legend() is not None:
                artists.append(ax.get_legend())
            box = Bbox.union([a.get_window_extent(renderer) for a in artists
                              if a.get_visible()])
        else:
            box = ax.get_tightbbox(renderer)
        return box.transformed(to_inches)

    for ax, left, upper in [(vis, True, True), (pie, False, True),
                            (txt, True, False), (mod, False, False)]:
        box = bounds(ax)
        dx = (cx - gap - box.x1) if left else (cx + gap - box.x0)
        dy = (cy + gap - box.y0) if upper else (cy - gap - box.y1)
        pos = ax.get_position(original=True)
        ax.set_position([pos.x0 + dx / fw, pos.y0 + dy / fh,
                         pos.width, pos.height])

    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    # Match the plotting edges of a and c, not their unequal text bounds.
    vp, tp = vis.get_position(original=True), txt.get_position(original=True)
    vis.set_position([tp.x0, vp.y0, tp.width, tp.height])
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    boxes = [bounds(ax) for ax in (vis, pie, txt, mod)]
    outer_left = min(boxes[0].x0, boxes[2].x0)
    pie_center = pie.transData.transform((0, 0))[0] / fig.dpi
    # Reserve equal space on both sides of the circle center, including room
    # for the right-hand legend, so the circle (not the combined group) centers.
    pie_right_reach = boxes[1].x1 - pie_center
    outer_right = max(boxes[3].x1, cx + 2 * pie_right_reach)
    upper_centers = [(outer_left + cx) / 2, (cx + outer_right) / 2]
    pp = pie.get_position(original=True)
    pie.set_position([pp.x0 + (upper_centers[1] - pie_center) / fw,
                      pp.y0, pp.width, pp.height])
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    # The two legends share their top edge and use identical row metrics.
    legend_x = pie.transData.transform((1.13, 0))[0] / fig.bbox.width
    # Keep the circle top at panel (a)'s plot top; extend to tick-label bottoms.
    # Keep its horizontal center and the legend's figure-level position fixed.
    circle_bottom = pie.transData.transform((0, -1))[1]
    circle_top = pie.transData.transform((0, 1))[1]
    def tick_ink_bottom(label):
        # Align to visible digits, excluding the font's unused descender space.
        baseline = label.get_transform().transform(label.get_position())[1]
        line_layout = label._get_layout(renderer)[1][0]
        baseline += (line_layout[2][1] if len(line_layout) == 3
                     else line_layout[3])
        glyphs = TextPath((0, 0), label.get_text(),
                         prop=label.get_fontproperties())
        return baseline + glyphs.get_extents().y0 * fig.dpi / 72

    tick_bottom = min(tick_ink_bottom(label) for label in vis.get_xticklabels()
                      if label.get_visible() and label.get_text())
    scale = (vis.bbox.y1 - tick_bottom) / (circle_top - circle_bottom)
    center_x, center_y = fig.transFigure.inverted().transform(
        pie.transData.transform((0, 0)))
    target_y = (tick_bottom + vis.bbox.y1) / (2 * fig.bbox.height)
    pp = pie.get_position(original=True)
    pie.set_position([center_x + scale * (pp.x0 - center_x),
                      target_y + scale * (pp.y0 - center_y),
                      pp.width * scale, pp.height * scale])
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    assert abs(pie.transData.transform((0, -1))[1] - tick_bottom) < 1e-6
    assert abs(pie.transData.transform((0, 1))[1] - vis.bbox.y1) < 1e-6
    legend_top = vis.get_legend().get_window_extent(renderer).y1 / fig.bbox.height
    pie.get_legend().set_bbox_to_anchor((legend_x, legend_top), transform=fig.transFigure)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    boxes = [bounds(ax) for ax in (vis, pie, txt, mod)]
    assert abs(pie.transData.transform((0, 0))[0] / fig.dpi - upper_centers[1]) < 1e-6
    assert abs(vis.bbox.x0 - txt.bbox.x0) < 1e-6
    assert abs(vis.bbox.x1 - txt.bbox.x1) < 1e-6
    assert abs(vis.bbox.height - txt.bbox.height) < 1e-6
    assert abs(vis.get_legend().get_window_extent(renderer).y1
               - pie.get_legend().get_window_extent(renderer).y1) < 1e-6
    title_gap = 3.0 / 72.0
    top_y = max(b.y1 for b in boxes[:2]) + title_gap
    bottom_y = min(b.y0 for b in boxes[2:]) - title_gap
    column_centers = upper_centers
    titles = []
    for i, (box, title) in enumerate(zip(boxes, [
            "(a) Visual scaling", "(b) Failure breakdown",
            "(c) Text scaling", "(d) Mean over the three benchmarks"])):
        title_x = upper_centers[i] if i < 2 else column_centers[i % 2]
        titles.append(fig.text(title_x / fw,
                               (top_y if i < 2 else bottom_y) / fh,
                               title, ha="center",
                               va="bottom" if i < 2 else "top",
                               fontproperties=fp(9), color=C_BLACK))

    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    whole = Bbox.union(boxes + [t.get_window_extent(renderer).transformed(to_inches)
                               for t in titles])
    for xs, ys in [([cx / fw, cx / fw], [whole.y0 / fh, whole.y1 / fh]),
                   ([whole.x0 / fw, whole.x1 / fw], [cy / fh, cy / fh])]:
        fig.add_artist(Line2D(xs, ys, transform=fig.transFigure,
                             color=C_BLACK, linewidth=0.5))


def main():
    layout = "i"
    pos, neg, third, pale = C_POS, C_NEG, C_THIRD, C_PALE
    plt.rcParams.update({"font.family": "Arial", "pdf.fonttype": 42,
                         "ps.fonttype": 42, "svg.fonttype": "none"})
    fig = plt.figure(figsize=(5.5, 2.8), facecolor="white")
    pie = fig.add_axes([0.016, 0.576, 0.478, 0.327])
    # Match visual scaling and text scaling in plotting width and height.
    mod = fig.add_axes([0.542, 0.620, 0.348, 0.273])
    vis = fig.add_axes([0.143, 0.163, 0.414, 0.273])
    txt = fig.add_axes([0.567, 0.163, 0.414, 0.273])
    panel_failure_pie(pie)
    panel_modality(mod)
    panel_visual_scaling(vis)
    panel_text_scaling(txt)
    # Keep the modality panel's three row labels on the right in panel d.
    mod.yaxis.tick_right()
    mod.tick_params(axis="y", labelright=True, labelleft=False, pad=3, length=0)
    # A sensible narrower range reduces dead space while retaining label room.
    mod.set_xlim(-4.4, 6.4)
    for line in list(mod.lines):
        line.remove()
    table_grid(mod, [-2, 0, 2, 4])
    mod.set_xticks([-2, 0, 2, 4])
    mod.set_xticklabels(["−2", "0", "2", "4"], fontproperties=fp(8.6))
    # Explicit pale hue keeps single-call bars bright and distinguishable.
    for i, bar in enumerate(vis.patches):
        if i % 2 == 0:
            bar.set_facecolor(pale)
            bar.set_edgecolor(edge_for(pale))
    vis.get_legend().remove()
    vis.legend(handles=[Patch(facecolor=pale, edgecolor=edge_for(pale), linewidth=EDGE_LW if EDGE else 0, label="1× Gen"),
                        Patch(facecolor=neg, edgecolor=edge_for(neg), linewidth=EDGE_LW if EDGE else 0, label="2× Gen")],
               loc="upper left", bbox_to_anchor=(0.018, 0.975), frameon=True,
               facecolor="white", edgecolor="none", framealpha=1,
               fontsize=font_pt(8.3), handlelength=1.05, handletextpad=0.30,
               labelspacing=0.27, borderpad=0.2, borderaxespad=0)
    # Pure black baseline, and a faint zero reference in mixed-sign panels.
    for ax in (mod, vis, txt):
        for side in ("top", "bottom", "left", "right"):
            ax.spines[side].set_visible(layout == "ii" or side == "bottom")
            ax.spines[side].set_linewidth(0.5)
            ax.spines[side].set_color(C_BLACK)
    for ax in (mod, txt):
        ax.axvline(0, color="#AAAAAA", linewidth=0.55, zorder=1)
    compact_panels(fig, pie, mod, vis, txt)
    stem = "fig5"
    for ext in ("pdf", "svg", "png"):
        fig.savefig(OUT_DIR / f"{stem}.{ext}", bbox_inches="tight", pad_inches=.025,
                    facecolor="white", **({"dpi":350} if ext == "png" else {}))
    # Standalone HTML embeds the same vector SVG, with no external assets or
    # review headings. Printing uses the figure's exact natural page size.
    import xml.etree.ElementTree as ET
    svg_text = (OUT_DIR / f"{stem}.svg").read_text()
    svg_root = ET.fromstring(svg_text)
    width, height = svg_root.attrib["width"], svg_root.attrib["height"]
    inline_svg = svg_text[svg_text.index("<svg"):]
    html = (
        '<!DOCTYPE html>\n<html lang="en"><head><meta charset="utf-8">\n'
        '<title>Figure 5</title>\n<style>\n'
        f'@page {{ size: {width} {height}; margin: 0; }}\n'
        f'html, body {{ width: {width}; height: {height}; margin: 0; padding: 0; background: #fff; }}\n'
        'body { -webkit-print-color-adjust: exact; print-color-adjust: exact; }\n'
        'svg { display: block; width: 100%; height: 100%; }\n'
        '</style></head><body>\n' + inline_svg + '\n</body></html>\n'
    )
    (OUT_DIR / f"{stem}.html").write_text(html)
    plt.close(fig)


if __name__ == "__main__":
    main()
