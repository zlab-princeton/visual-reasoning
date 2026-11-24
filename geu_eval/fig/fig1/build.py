"""Draw the two panels of arXiv Figure 1 at the manuscript width."""
import json
import shutil
import sys
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from figure_utils import assemble_teaser, figure_args, html_pdf

ATLAS_DIR = Path(__file__).resolve().parent / "assets"


INK, GRAY, CARD = "#1A1A1A", "#5F5F5F", "#F6F7F9"   # Figure 4's ink, secondary text, card
WRONG = "#B64040"                                   # Figure 4's "(wrong)"
WORSE = "#9471D8"                                   # Figure 5's purple
TEXT_ONLY = "#8C8C8C"
BOXFILL = "#E8E8E8"                                 # Figure 2's model boxes
GRID = "#DCDCDC"
RATIO = 320 / 496                                   # the atlas images are 496 x 320
W = 5.50                                            # the text width
FONT_PT = 7.5
TEXT_H = 1.15 * FONT_PT / 72                        # one line of text (line-height 1.15)
RADIUS = .05
EX_ARROW = .16

PIPE = ("g1", "What color is the stool?", "&#8220;Zoom in on the stool.&#8221;", "white", "blue",
        (375, 283, 15))
EXAMPLES = [
    ("h8", "Kite color?", "blue", "red", (382, 241, 14)),
    ("g5", "Flower color?", "white", "pink", (202, 238, 16)),
    ("g2", "Cap color?", "red", "blue", (321, 95, 12)),
    ("h10", "Painted eye color?", "yellow", "white", (337, 303, 13)),
    ("h9", "Mailbox color?", "black", "red", (42, 187, 15)),
    ("h2", "How many blue sails?", "one", "none", (14, 262, 16)),
]
# Corner of the input photo that holds the zoom inset (away from the object).
INSET_CORNER = {"g1": "tl", "h8": "tl", "g5": "tr", "g2": "bl", "h10": "tl", "h9": "tr", "h2": "tr"}
SHOWN = ["ChartQAPro", "VSTAR", "MathVista", "ERQA"]

u = lambda v: f"{v * 100:.2f}"  # noqa: E731  inches -> SVG units (1/100 in)


def accuracy_rows():
    """(task, text-only, with generated image) for the SHOWN tasks and the mean over all ten;
    each is the mean over the 13 VLM-generator pairs."""
    data = json.loads((ATLAS_DIR.parents[1] / "data/benchmarks.json").read_text(encoding="utf-8"))
    text, gen = {}, {}
    for table in data:
        for group in table["groups"]:
            if group["name"] in {"BAGEL", "Janus-Pro-7B"}:
                continue
            for row in group["rows"]:
                for task, b, a in zip(table["headers"], group["baseline"], row["accuracy"]):
                    text.setdefault(task, []).append(b)
                    gen.setdefault(task, []).append(a)
    assert len(text) == 10 and all(len(v) == 13 for v in text.values())
    mean = lambda v: sum(v) / len(v)  # noqa: E731
    rows = [(t, mean(text[t]), mean(gen[t])) for t in text if t in SHOWN]
    assert [r[0] for r in rows] == SHOWN
    rows.append(("all 10 tasks", mean([mean(v) for v in text.values()]),
                 mean([mean(v) for v in gen.values()])))
    return rows


ROWS = accuracy_rows()


def delta(t, g):
    """Display the difference between the two rounded values."""
    return round(g, 1) - round(t, 1)


def minus(v, fmt="{:+.1f}"):
    return fmt.format(v).replace("-", "&#8722;")


class Fig:
    """Layers, bottom to top: cards (SVG), photos (HTML img), drawing (SVG), text (HTML)."""

    def __init__(self, w, h=0.0):
        self.w, self.h = w, h
        self.bg, self.imgs, self.fg, self.txt = [], [], [], []

    # -- shapes --------------------------------------------------------------------------
    def card(self, x, y, w, h, fill=CARD, r=RADIUS):
        self.bg.append(f'<rect x="{u(x)}" y="{u(y)}" width="{u(w)}" height="{u(h)}" rx="{u(r)}" fill="{fill}"/>')

    def box(self, x, y, w, h, fill="#fff", r=.02, sw=.6):
        self.fg.append(f'<rect x="{u(x)}" y="{u(y)}" width="{u(w)}" height="{u(h)}" rx="{u(r)}" '
                       f'fill="{fill}" stroke="{INK}" stroke-width="{sw}"/>')

    def line(self, x1, y1, x2, y2, color=INK, sw=.8, head=False, dash=None, layer=None):
        d = f' stroke-dasharray="{dash}"' if dash else ""
        m = ' marker-end="url(#ah)"' if head else ""
        (layer if layer is not None else self.fg).append(
            f'<line x1="{u(x1)}" y1="{u(y1)}" x2="{u(x2)}" y2="{u(y2)}" stroke="{color}" '
            f'stroke-width="{sw}"{d}{m}/>')

    def arrow(self, x1, y1, x2, y2):
        self.line(x1, y1, x2, y2, head=True)

    def circle(self, cx, cy, r, fill):
        self.fg.append(f'<circle cx="{u(cx)}" cy="{u(cy)}" r="{u(r)}" fill="{fill}"/>')

    def bar(self, x, y, w, h, fill):
        self.fg.append(f'<rect x="{u(x)}" y="{u(y)}" width="{u(w)}" height="{u(h)}" fill="{fill}"/>')

    # -- text ----------------------------------------------------------------------------
    def text(self, x, y, html, style="", anchor="l"):
        if anchor == "l":
            pos = f"left:{x:.4f}in;"
        elif anchor == "c":
            pos = f"left:{x:.4f}in; transform:translateX(-50%);"
        else:
            pos = f"right:{self.w - x:.4f}in;"
        self.txt.append(f'<div class="el" style="{pos} top:{y:.4f}in; {style}">{html}</div>')

    def text_scaled(self, x, y, html, k, style="", anchor="l"):
        """Text set at FONT_PT and scaled by k, so it shows at k * FONT_PT. Chrome embeds a
        separate font subset for every font size (~12 KB each); scaling keeps one per weight."""
        origin = {"l": "0 0", "c": "50% 0", "r": "100% 0"}[anchor]
        shift = "translateX(-50%) " if anchor == "c" else ""
        pos = f"right:{self.w - x:.4f}in;" if anchor == "r" else f"left:{x:.4f}in;"
        self.txt.append(f'<div class="el" style="{pos} top:{y:.4f}in; transform-origin:{origin}; '
                        f'transform:{shift}scale({k:.4f}); {style}">{html}</div>')

    def textm(self, x, yc, html, style="", anchor="l"):
        """One line of text centered on yc."""
        self.text(x, yc - TEXT_H / 2, html, style, anchor)

    def block(self, x, y, w, h, html, style=""):
        """Text centered in a box (wraps)."""
        self.txt.append(f'<div class="el" style="left:{x:.4f}in; top:{y:.4f}in; width:{w:.4f}in; '
                        f'height:{h:.4f}in; display:flex; align-items:center; justify-content:center; '
                        f'text-align:center; white-space:normal; {style}"><div>{html}</div></div>')

    def pill(self, x, yc, html):
        """A model name in Figure 2's box style, left edge at x, centered on yc."""
        h = TEXT_H + .05
        self.txt.append(f'<div class="el pill" style="left:{x:.4f}in; top:{yc - h / 2:.4f}in; '
                        f'height:{h:.4f}in;">{html}</div>')

    # -- photos --------------------------------------------------------------------------
    def image(self, src, x, y, w, h):
        self.imgs.append(f'<img class="ph" src="{src}" alt="" style="left:{x:.4f}in; top:{y:.4f}in; '
                         f'width:{w:.4f}in; height:{h:.4f}in" />')
        self.fg.append(f'<rect x="{u(x)}" y="{u(y)}" width="{u(w)}" height="{u(h)}" fill="none" '
                       f'stroke="{INK}" stroke-width=".6"/>')

    def ring(self, cx, cy, r):
        """Dark-and-white ring that shows on light and dark photos alike."""
        for color, sw in ((INK, 1.6), ("#fff", .8)):
            self.fg.append(f'<circle cx="{u(cx)}" cy="{u(cy)}" r="{u(r)}" fill="none" '
                           f'stroke="{color}" stroke-width="{sw}"/>')

    def square(self, x, y, s):
        for color, sw in ((INK, 1.4), ("#fff", .7)):
            self.fg.append(f'<rect x="{u(x)}" y="{u(y)}" width="{u(s)}" height="{u(s)}" fill="none" '
                           f'stroke="{color}" stroke-width="{sw}"/>')

    # -- output --------------------------------------------------------------------------
    def html(self, title):
        w, h = self.w, self.h
        svg = lambda parts: (  # noqa: E731
            f'<svg class="art" width="{w:.4f}in" height="{h:.4f}in" viewBox="0 0 {u(w)} {u(h)}" '
            f'xmlns="http://www.w3.org/2000/svg">{MARKERS}{"".join(parts)}</svg>')
        return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8" />
<title>{title}</title>
<style>
  /* {title}; generated by make_fig1_24.py, drawn at final size. */
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  html, body {{ width: {w:.4f}in; height: {h:.4f}in; overflow: hidden; background: #fff;
    color: {INK}; font-family: Arial, Helvetica, sans-serif; font-size: {FONT_PT}pt;
    line-height: 1.15; -webkit-print-color-adjust: exact; print-color-adjust: exact; }}
  @page {{ size: {w:.4f}in {h:.4f}in; margin: 0; }}
  .el {{ position: absolute; white-space: nowrap; }}
  .art {{ position: absolute; left: 0; top: 0; }}
  .ph {{ position: absolute; }}
  .wrong {{ color: {WRONG}; }}
  .wrongb {{ color: {WRONG}; font-weight: 700; }}
  .gray {{ color: {GRAY}; }}
  .pill {{ background: {BOXFILL}; border: .45pt solid {INK}; border-radius: .02in; padding: 0 .045in;
    font-weight: 700; display: flex; align-items: center; }}
</style></head>
<body>
{svg(self.bg)}
{"".join(self.imgs)}
{svg(self.fg)}
{"".join(self.txt)}
</body></html>
"""


MARKERS = (f'<defs><marker id="ah" viewBox="0 0 10 10" refX="9.5" refY="5" markerWidth="6" '
           f'markerHeight="6" orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="{INK}"/></marker></defs>')


def atlas(key, kind):
    return (ATLAS_DIR / f"{key}_{kind}.png").as_uri()


def crop(key, rx, ry, rr, work):
    """A square crop around the asked object, upsampled; returns (uri, x0, y0, side) in px."""
    s = int(round(max(40, 2.8 * rr)))
    x0 = min(max(0, round(rx - s / 2)), 496 - s)
    y0 = min(max(0, round(ry - s / 2)), 320 - s)
    out = work / f"{key}_zoom.png"
    if not out.exists():
        with Image.open(ATLAS_DIR / f"{key}_in.png") as image:
            image.crop((x0, y0, x0 + s, y0 + s)).resize((300, 300), Image.Resampling.LANCZOS).save(out)
    return out.as_uri(), x0, y0, s


def input_photo(f, key, ring_px, x, y, w, work, zoom=None, inset_frac=.42):
    """The input photo with a ring on the asked object (zoom None), or a square on it and the
    zoomed crop as an inset in a corner (zoom "inset") or beside the photo (zoom "side": the
    crop is as tall as the photo, its left edge .025in right of the photo). Returns the right
    edge of what was drawn."""
    h = w * RATIO
    f.image(atlas(key, "in"), x, y, w, h)
    rx, ry, rr = ring_px
    if zoom is None:
        f.ring(x + rx / 496 * w, y + ry / 320 * h, max(.045, rr / 496 * w))
        return x + w
    src, x0, y0, s = crop(key, rx, ry, rr, work)
    f.square(x + x0 / 496 * w, y + y0 / 320 * h, s / 496 * w)
    if zoom == "side":
        f.image(src, x + w + .025, y, h, h)
        return x + w + .025 + h
    side, m = inset_frac * h, .025
    corner = INSET_CORNER[key]
    ix = x + m if corner[1] == "l" else x + w - m - side
    iy = y + m if corner[0] == "t" else y + h - m - side
    f.fg.append(f'<rect x="{u(ix - .012)}" y="{u(iy - .012)}" width="{u(side + .024)}" '
                f'height="{u(side + .024)}" fill="#fff"/>')
    # the inset sits on the drawing layer so it is drawn over the photo
    f.fg.append(f'<image href="{src}" x="{u(ix)}" y="{u(iy)}" width="{u(side)}" height="{u(side)}" '
                f'preserveAspectRatio="none"/>')
    f.fg.append(f'<rect x="{u(ix)}" y="{u(iy)}" width="{u(side)}" height="{u(side)}" fill="none" '
                f'stroke="{INK}" stroke-width=".6"/>')
    return x + w


def pipeline_compact(f, X, Y, Wd, work, q_left=False):
    """Input -> generated image side by side; the hint and the generator between them; the
    answer under the generated image. Returns the height."""
    key, question, hint, answer, truth, ring_px = PIPE
    mid = .92
    pw = (Wd - mid) / 2
    ph = pw * RATIO
    y_ph = Y + .17
    ym = y_ph + ph / 2
    if q_left:  # left-aligned on the photo, as in the example tiles
        f.text(X, Y, question)
    else:
        f.text(X + pw / 2, Y, question, anchor="c")
    input_photo(f, key, ring_px, X, y_ph, pw, work, zoom="inset", inset_frac=.40)
    gx = X + pw + mid
    f.image(atlas(key, "gen"), gx, y_ph, pw, ph)
    # between the photos: "VLM", the hint, the arrow, "Image generator"
    hb_w, hb_h = mid - .10, .30
    f.box(X + pw + .05, ym - .04 - hb_h, hb_w, hb_h)
    f.block(X + pw + .07, ym - .04 - hb_h, hb_w - .04, hb_h, hint, "font-style:italic; text-wrap:balance;")
    f.text(X + pw + mid / 2, ym - .04 - hb_h - .02 - TEXT_H, "VLM", "font-weight:700;", anchor="c")
    f.arrow(X + pw + .03, ym + .02, gx - .03, ym + .02)
    f.text(X + pw + mid / 2, ym + .06, "Image generator", "font-weight:700;", anchor="c")
    # under the photos, as in the example tiles: the truth (gray) and the VLM's answer (red)
    y_ans = y_ph + ph + .02
    f.text(X, y_ans, f"truth: {truth}", f"color:{GRAY};")
    f.text(gx, y_ans, f'<b>VLM</b> answers <span class="wrongb">{answer}</span>')
    return y_ans + TEXT_H + .005 - Y


def dumbbell_fit(f, X, Y, Wd, Ht, pad=.10, r=RADIUS, rows=None, fs=FONT_PT, heads=False,
                 name_w=.62, delta_w=.36):
    """Draw the benchmark accuracy change at the requested card width and height."""
    rows = rows or ROWS
    th = 1.15 * fs / 72                          # one line at fs
    k = fs / FONT_PT                             # text is FONT_PT scaled by k (see text_scaled)
    f.card(X, Y, Wd, Ht, r=r)
    top, head_gap, ticks_h, bottom = .06, .035, th + .01, .03
    lo, hi, ticks = 40, 90, (40, 50, 60, 70, 80, 90)
    r_dot, head = .021, .032                     # dot radius; arrowhead length
    x_name = X + pad + name_w
    x_delta = X + Wd - pad
    x0, x1 = x_name + .10, x_delta - delta_w
    x = lambda v: x0 + (v - lo) / (hi - lo) * (x1 - x0)  # noqa: E731
    y0 = Y + top + th + head_gap
    y_end = Y + Ht - bottom - ticks_h
    pitch = (y_end - y0) / len(rows)
    txt = lambda xx, yc, html, style="", anchor="l": f.text_scaled(xx, yc - th / 2, html, k, style, anchor)  # noqa: E731
    for v in ticks:
        f.line(x(v), y0, x(v), y_end, GRID, .5)
    for i, (task, t, g) in enumerate(rows):
        yc = y0 + (i + .5) * pitch
        weight = "font-weight:700;" if i == len(rows) - 1 else ""
        if heads:
            assert x(t) - x(g) - 2 * r_dot > head + .008, task  # room for the arrowhead
            f.line(x(t) - r_dot, yc, x(g) + r_dot + head - .004, yc, "#B5B5B5", 1.4)
            f.fg.append(f'<path d="M{u(x(g) + r_dot + head)},{u(yc - head / 2)} L{u(x(g) + r_dot)},{u(yc)} '
                        f'L{u(x(g) + r_dot + head)},{u(yc + head / 2)} z" fill="{WORSE}"/>')
        else:
            f.line(x(t), yc, x(g), yc, "#B5B5B5", 1.4)
        f.circle(x(t), yc, r_dot, TEXT_ONLY)
        f.circle(x(g), yc, r_dot, WORSE)
        txt(x_name, yc, task, weight, "r")
        txt(x_delta, yc, minus(delta(t, g)), f"color:{WORSE};{weight}", "r")
    for v in (ticks if fs < FONT_PT else ticks[::2]):  # all six labels fit only at the smaller size
        f.text_scaled(x(v), y_end + .015, f"{v}%", k, f"color:{GRAY};", anchor="c")
    yh = Y + top + th / 2
    txt(X + pad, yh, f'<span style="color:{TEXT_ONLY}">&#9679;</span> text only'
                     f'<span style="color:#6E6E6E">&#160;&#160;&#8594;&#160;&#160;</span>'
                     f'<span style="color:{WORSE}">&#9679;</span> with generated image')
    txt(x_delta, yh, "&#916;", f"color:{GRAY};", "r")


def tiles(f, X, Y, Wd, Ht, work, cols=2, rows=3, gap=.055, card=True, zoom=None, bold=True,
          col_gap=None, spread=False):
    """Six failures, one tile each: question; input photo (marked) -> generated image; the
    correct answer under the input (gray), the VLM's answer under the generated image (red)."""
    cg = gap if col_gap is None else col_gap
    tw = (Wd - (cols - 1) * cg) / cols
    th = (Ht - (rows - 1) * gap) / rows
    t_top, t_gap, t_bottom = (.032, .012, .028) if card else (0, .012, 0)
    for j, (key, question, truth, answer, ring_px) in enumerate(EXAMPLES):
        r, c = divmod(j, cols)
        tx, ty = X + c * (tw + cg), Y + r * (th + gap)
        if card:
            f.card(tx, ty, tw, th)
        ph = th - (t_top + 2 * TEXT_H + 2 * t_gap + t_bottom)
        pw = ph / RATIO
        extra = (ph + .025) if zoom == "side" else 0
        room = tw - (.10 if card else 0)
        if 2 * pw + EX_ARROW + extra > room:  # width-limited: shrink the photos to fit
            k = room / (2 * pw + EX_ARROW + extra)
            pw, ph = pw * k, ph * k
            extra = (ph + .025) if zoom == "side" else 0
        inner_w = 2 * pw + EX_ARROW + extra
        inner_h = 2 * TEXT_H + 2 * t_gap + ph
        x = tx + (tw - inner_w) / 2 if card else tx
        if spread:  # first column flush left, last column flush right
            x = X + c * (Wd - inner_w) / (cols - 1)
        yq = ty + (th - inner_h) / 2
        y = yq + TEXT_H + t_gap
        right = input_photo(f, key, ring_px, x, y, pw, work, zoom=zoom)
        gx = right + EX_ARROW
        f.image(atlas(key, "gen"), gx, y, pw, ph)
        f.arrow(right + .03, y + ph / 2, gx - .03, y + ph / 2)
        y_ans = y + ph + t_gap
        f.text(x, yq, question)
        f.text(x, y_ans, truth, f"color:{GRAY};")
        f.text(gx, y_ans, answer, f"color:{WRONG};" + ("font-weight:700;" if bold else ""))


PANEL_GAP = 0.10


def teaser(work, part=None):
    """Draw the pipeline and accuracy plot above the six visual examples."""
    f = Fig(W)
    PW = 3.0
    ex_h, pad = 1.80, .07
    if part == "bottom":  # only the row's height is needed
        top = pipeline_compact(Fig(W), .005, 0, PW, work, q_left=True)
    else:
        top = pipeline_compact(f, .005, 0, PW, work, q_left=True)
        rows = [r for r in ROWS if r[0] != "ChartQAPro"]
        dumbbell_fit(f, PW + .14, 0, W - PW - .14, top, r=0, rows=rows, fs=FONT_PT - 1, heads=True,
                     name_w=.54, delta_w=.32)
    if part == "top":
        f.h = top
        return f
    y0 = 0 if part == "bottom" else top + PANEL_GAP
    f.card(0, y0, W, ex_h, r=0)
    tiles(f, pad, y0 + pad, W - 2 * pad, ex_h - 2 * pad, work, cols=3, rows=2, gap=.10, col_gap=.16,
          card=False, zoom="inset")
    f.h = y0 + ex_h
    return f


def main():
    args = figure_args("Render the arXiv teaser (Figure 1).", browser=True, published_panels=True)
    work = args.out_dir
    panels = Path(__file__).resolve().parent / "panels" if args.published_panels else work
    if not args.published_panels:
        for part in ("top", "bottom"):
            panel = teaser(work, part)
            html = work / f"{part}.html"
            html.write_text(panel.html(f"Figure 1 ({part})"), encoding="utf-8")
            html_pdf(html, work / f"{part}.pdf", args.chrome)
    assemble_teaser(work, panels)
    shutil.copyfile(work / "fig1.png", work / "teaser.png")


if __name__ == "__main__":
    main()
