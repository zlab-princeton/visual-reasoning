#!/usr/bin/env python3
"""Render the manuscript figures from checked-in source data and image assets."""
from pathlib import Path
import argparse
import os
import subprocess
import sys


def main():
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("figure", choices=["all", "fig1", "fig2", "fig3", "fig4", "fig5"])
    parser.add_argument("--out-dir", type=Path, default=root/".build")
    parser.add_argument("--chrome", help="Chrome/Chromium executable; otherwise auto-detected.")
    parser.add_argument("--skip-latex", action="store_true", help="Render only panel (b) of Figure 3.")
    args = parser.parse_args()
    out = args.out_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env.setdefault("MPLBACKEND", "Agg")
    env.setdefault("MPLCONFIGDIR", str(out/".matplotlib"))
    for name in ([f"fig{i}" for i in range(1,6)] if args.figure=="all" else [args.figure]):
        cmd=[sys.executable,str(root/name/"build.py"),"--out-dir",str(out/name)]
        if args.chrome: cmd += ["--chrome",args.chrome]
        if args.skip_latex: cmd += ["--skip-latex"]
        print(f"Rendering {name}",flush=True)
        subprocess.run(cmd,check=True,env=env)
    print(f"Figures written to {out}")


if __name__ == "__main__":
    main()
