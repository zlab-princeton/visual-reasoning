"""Figure 4: qualitative examples grouped by outcome."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from figure_utils import figure_args, html_pdf, pdf_preview, stack_cases
import shutil
args = figure_args("Render Figure 4 case studies.", browser=True)
fig_dir = args.out_dir
BLOCK = "fill"
STEM = "fig4"
(fig_dir / "assets").mkdir(exist_ok=True)
for image in (Path(__file__).resolve().parent / "assets").glob("*.jpg"):
    shutil.copy2(image, fig_dir / "assets" / image.name)
CARD_CSS = {
    "fill": "background: #F6F7F9;",
    "outline": "background: #fff; box-shadow: inset 0 0 0 .6pt #D2D2D2;",
}[BLOCK]

OK = '<span class="ok">(correct)</span>'
BAD = '<span class="bad">(wrong)</span>'

# (file suffix, title, [(image key, answer sentence, input text, helper text, fit whole?)])
ROWS = [
    ("a", "correct answers despite flawed helpers", [
        ("puzzle", f"Answer D {OK}, even though the helper is an incomplete grid.",
         "complete puzzle", "incomplete grid", True),
        ("pool", f"Answer &#8220;yes&#8221; {OK}, but the helper still shows the table, not the poles.",
         "cues and table visible", "table still there", False),
    ]),
    ("b", "wrong answers: the helper misses the asked region", [
        ("patch", f"Answer D {BAD}: the helper replaces the scene, so the asked patch is never shown.",
         "gray patch + options", "a different scene", True),
        ("rail", f"Answer &#8220;Pink&#8221; {BAD}: the helper crops the wrong end, so the asked mark is gone.",
         "four dots on the rail", "wrong crop", False),
    ]),
    ("c", "wrong answers: the helper destroys the evidence", [
        ("chart", f"Answer &#8220;unanswerable&#8221; {BAD}: the helper wipes out the readable bars and numbers.",
         "readable bar values", "values gone", False),
        ("table", f"Answer &#8220;below&#8221; {BAD}: the helper breaks the pose that was clear on the tabletop.",
         "stable tabletop", "pose scrambled", False),
    ]),
]

ARROW = ('<svg class="arrow" viewBox="0 0 14.4 7.2" aria-hidden="true">'
         '<line x1="2.2" y1="3.6" x2="10.4" y2="3.6" stroke="#8C8C8C" stroke-width=".6"/>'
         '<polygon points="12.4,3.6 9.6,2.0 9.6,5.2" fill="#8C8C8C"/></svg>')

PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>Figure 4({key}): {title}</title>
<style>
  /* Each example preserves its manuscript text and geometry. */
  @page {{ size: 5.50in 1.46in; margin: 0; }}
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  html, body {{
    width: 5.50in; height: 1.46in; background: #fff; color: #1A1A1A;
    font-family: Arial, Helvetica, sans-serif; font-size: 8.5pt; line-height: 1.18;
    -webkit-print-color-adjust: exact; print-color-adjust: exact;
  }}
  .row {{ display: grid; grid-template-columns: 1fr 1fr; column-gap: .14in; }}
  .card {{ {card} border-radius: .05in; padding: .05in .08in; height: 1.46in; }}
  .claim {{ height: .28in; margin-bottom: .03in; }}
  .pair {{ display: grid; grid-template-columns: 1fr .20in 1fr; align-items: start; }}
  img {{ display: block; width: 100%; height: .74in; object-fit: cover; border-radius: .02in; }}
  img.whole {{ object-fit: contain; background: #fff; border: .5pt solid #D2D2D2; }}
  .arrow {{ display: block; width: .20in; height: .10in; margin-top: .32in; }}
  .cap {{ margin-top: .03in; color: #5A5A5A; }}
  .cap b {{ color: #1A1A1A; font-weight: 700; }}
  .ok {{ color: #21804A; }}
  .bad {{ color: #B64040; }}
</style>
</head>
<body>
<div class="row">
{body}
</div>
</body>
</html>
"""

EXAMPLE = """<div class="card">
  <p class="claim">{claim}</p>
  <div class="pair">
    <div><img{cls} src="assets/{img}-in.jpg" alt="Input image: {inp}" />
      <p class="cap"><b>Input</b><br />{inp}</p></div>
    {arrow}
    <div><img{cls} src="assets/{img}-helper.jpg" alt="Generated helper image: {hlp}" />
      <p class="cap"><b>Helper</b><br />{hlp}</p></div>
  </div>
</div>"""

for key, title, examples in ROWS:
    body = "\n".join(EXAMPLE.format(img=img, claim=claim, inp=inp, hlp=hlp, arrow=ARROW,
                                    cls=' class="whole"' if whole else "")
                     for img, claim, inp, hlp, whole in examples)
    html = fig_dir / f"{STEM}{key}.html"
    html.write_text(PAGE.format(key=key, title=title, body=body, stem=STEM, card=CARD_CSS),
                    encoding="utf-8")
    pdf = fig_dir / f"{STEM}{key}.pdf"
    html_pdf(html, pdf, args.chrome)
    pdf_preview(pdf)
stack_cases(fig_dir)
