# Reproducing the paper figures

The folders use the **current manuscript figure numbers**. Figure 3 is the generation-policy table and failure-attribution plot; Figure 5 is the four-panel scaling analysis. Inputs preserve the reported values and the selected example images.

| Folder | Source | Outputs |
|---|---|---|
| `fig1/` | `build.py`, 14 example images in `assets/`, shared benchmark data | Two teaser panels, the published vector panels, and assembled `fig1.pdf` / `.png` |
| `fig2/` | `source.html`, two images, `build.py` | Framework `fig2.pdf` / `.png` |
| `fig3/` | `build.py`, `panel_a.tex`, `figure3.tex` | Dot-plot PDF/SVG/PNG components; full table + plot `fig3.pdf` / `.png` |
| `fig4/` | `build.py`, 12 example images | Three case-study rows with editable HTML, assembled `fig4.pdf` / `.png` |
| `fig5/` | `build.py` with source values | [Published Figure 5](fig5/scaling.pdf) and regenerated PDF, SVG, PNG, and HTML |
| `tables/` | `build.py` and the four manuscript TeX tables | Main Tables 3–4 and Appendix Tables 10–11, in PDF and PNG |
| `data/` | `benchmarks.json` | Reported main-table accuracies and deltas used by the teaser and root README |

## Install

Use Python 3.11 or newer; this environment is independent of the GPU inference environment:

```bash
python -m pip install -r geu_eval/fig/requirements.txt
```

System dependencies:

- **Arial**, installed as a system font and visible to Matplotlib, Chrome, and XeLaTeX. No proprietary font files are redistributed. The plots fail with an actionable message if Matplotlib cannot find Arial, instead of silently changing the font.
- **Times New Roman** for the LaTeX Figure 3 panel labels. Figure 4 uses PDF Times Bold for its panel labels.
- **Chrome or Chromium** for Figures 1, 2, and 4. Auto-detected on macOS/Linux; otherwise pass `--chrome PATH` or set `CHROME_BIN`. Each export uses a fresh temporary browser profile.
- **XeLaTeX** for Figure 3(a), with `geometry`, `fontspec`, `graphicx`, `booktabs`, `array`, `xcolor`, and `colortbl` (available in TeX Live). The renderer compiles in a temporary directory and keeps the final figure only.

## Render

From the repository root:

```bash
# Reproduce all five figures in a directory outside the source tree.
python geu_eval/fig/render.py all --out-dir /tmp/paper-figures

# Or render one figure.
python geu_eval/fig/render.py fig1 --out-dir /tmp/paper-figures

# Recreate the exact README teaser using the published vector panels.
python geu_eval/fig/fig1/build.py --published-panels --out-dir /tmp/paper-figures/published-fig1

python geu_eval/fig/render.py fig5 --out-dir /tmp/paper-figures
python geu_eval/fig/tables/build.py --out-dir /tmp/paper-figures/tables

# Without TeX, reproduce only the dot-plot part of Figure 3.
python geu_eval/fig/render.py fig3 --skip-latex --out-dir /tmp/paper-figures
```

Each figure has its own output subdirectory. Omitting `--out-dir` writes to the ignored `geu_eval/fig/.build/` directory. Individual `figN/build.py` scripts also accept `--out-dir`. Re-running overwrites only the selected figure's outputs. All paths to checked-in inputs are resolved relative to the scripts, not the current working directory.

For Figures 1 and 4, the generator keeps editable HTML and supporting image layers beside the output PDFs. Figure 2's HTML is directly editable in `fig2/source.html`. Plot data for Figures 3 and 5 are embedded in their scripts. `fig1/teaser.png` is the release preview displayed by the root README; regenerating Figure 1 does not replace that tracked preview automatically.

## What is reproduced

The figure sources correspond to these arXiv manuscript assets.

- Figure 1 stacks the two panels of `make_fig1_24.py` at a width of 5.5 inches with a 0.10-inch gap. The README preview uses the original [top](fig1/panels/top.pdf) and [bottom](fig1/panels/bottom.pdf) vector panels.
- Figure 2: `fig2-D.html`.
- Figure 3(b): `fig5-d.py`; panel (a): `ablation_prompts_v2.tex`.
- Figure 4: `make_fig4_8.py` row (a) and unchanged rows (b)/(c) from `make_fig4_7.py`, combined into one generator.
- Figure 5: `fig3-9.py`, including ERQA's −1.5-point one-call change and the aggregate over all three benchmarks.

Publication data, selected examples, panel geometry, and colors are retained; machine-specific paths and obsolete version-selection code are removed. The browser PDFs are not downsampled with Ghostscript, so their file size and raster-image compression can differ from the manuscript exports. Font/browser/Matplotlib versions can also change PDF metadata and small rendering details; byte-identical PDFs across platforms are not promised.

`benchmarks.json` contains **reported aggregate results**, not per-example predictions. The teaser average weights each of the 13 modular VLM–generator pairs equally across ten tasks; The two unified models are reported separately. Figures 3/5 use the reported failure proportions and ablations. Redrawing these figures does not rerun model inference or the human failure annotations. Image examples remain illustrative benchmark material; obtain full benchmark datasets from their original providers under their respective terms.

The four result tables use the manuscript’s Times face, TeX rules, spacing, and group colors. Their publisher-ready sources need XeLaTeX with `times`, `booktabs`, `environ`, `pgf`, and `xcolor`. [Table sources and previews](tables)
