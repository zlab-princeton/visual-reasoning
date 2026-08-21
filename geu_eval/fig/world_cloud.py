#!/usr/bin/env python3
# make_wordcloud_from_gen_hint.py

import argparse
import json
import os
import re
from collections import Counter
from pathlib import Path

from wordcloud import WordCloud
import matplotlib.pyplot as plt

# --------- basic cleaning ----------
_WS_RE = re.compile(r"\s+")
# keep letters/numbers/underscore and spaces; you can relax this if you want
_NON_WORD_RE = re.compile(r"[^A-Za-z0-9_\s]+")

DEFAULT_STOPWORDS = {
    # generic
    "a","an","the","and","or","to","of","in","on","for","with","as","at","by","from","into",
    "is","are","was","were","be","been","being","it","this","that","these","those",
    "you","your","we","our","us","they","their","them",
    "do","does","did","done",
    # common prompt-ish words (optional)
    # "image","picture","photo","generate","edit","make","create","draw","add","remove",
    # "help","please","use","based","given","original","first","second","then",
    
    "image","picture","photo","figure","diagram",
    "generate","edit","make","create","draw","add","remove","insert","place",
    "show","highlight","indicate","mark","circle","box","label",
    "help","please","kindly",
    "clearly","simple","simply","just","only",
    "based","given","original","input",
    "first","second","then","next","finally",
    "step","steps",
    "object","area","part","region",
    "thing","stuff",
    "look","see",
    "ensure","make","let","unanswerable",
    "helper", "relative", "row", "top", "shape", "pattern", "point", "line", "gray"
}

def iter_jsonl_files(root: str):
    p = Path(root)
    if p.is_file():
        yield p
        return
    for fp in p.rglob("*.jsonl"):
        yield fp

def safe_load_json(line: str):
    line = line.strip()
    if not line:
        return None
    try:
        return json.loads(line)
    except Exception:
        return None

import random

def extract_hints(files, key: str, max_per_file: int, seed: int):
    random.seed(seed)

    all_hints = []
    total_rows = 0
    used_rows = 0

    for fp in files:
        file_hints = []

        with fp.open("r", encoding="utf-8") as f:
            for line in f:
                total_rows += 1
                obj = safe_load_json(line)
                if not isinstance(obj, dict):
                    continue
                v = obj.get(key)
                if not v:
                    continue
                v = str(v).strip()
                if not v:
                    continue
                file_hints.append(v)

        if not file_hints:
            continue

        # sample fairly
        if max_per_file > 0 and len(file_hints) > max_per_file:
            file_hints = random.sample(file_hints, max_per_file)

        all_hints.extend(file_hints)
        used_rows += len(file_hints)

    return all_hints, total_rows, used_rows


def tokenize_english(text: str):
    # normalize
    t = text.lower()
    t = _NON_WORD_RE.sub(" ", t)
    t = _WS_RE.sub(" ", t).strip()
    if not t:
        return []
    toks = t.split(" ")
    # drop tiny tokens
    toks = [w for w in toks if len(w) >= 2]
    return toks

def build_counter(hints, stopwords):
    cnt = Counter()
    for h in hints:
        toks = tokenize_english(h)
        for w in toks:
            if w in stopwords:
                continue
            cnt[w] += 1
    return cnt

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="jsonl file or a directory (recursive)")
    ap.add_argument("--key", default="gen_hint", help="field name to read (default: gen_hint)")
    ap.add_argument("--out_png", default="gen_hint_wordcloud.png")
    ap.add_argument("--size", type=int, default=1024, help="square size in pixels")
    ap.add_argument("--max_words", type=int, default=200)
    ap.add_argument("--min_freq", type=int, default=2, help="drop words with freq < min_freq")
    ap.add_argument("--extra_stopwords", default="", help="comma-separated stopwords to add")
    ap.add_argument(
        "--filename_pattern",
        default="outputs.all.jsonl",
        help="Glob pattern for jsonl files (default: *.jsonl, e.g., outputs.all.jsonl)"
    )
    ap.add_argument(
    "--max_per_file",
    type=int,
    default=100,
    help="Max number of gen_hint samples per file (default: 100)"
    )   
    ap.add_argument("--seed", type=int, default=42)


    args = ap.parse_args()

    files = list(iter_jsonl_files(args.input))
    if not files:
        raise SystemExit(f"No jsonl found under: {args.input}")

    hints, total_rows, used_rows = extract_hints(
        files, args.key, args.max_per_file, args.seed
    )

    if not hints:
        raise SystemExit(f"Found 0 non-empty '{args.key}' across {len(files)} files.")

    stopwords = set(DEFAULT_STOPWORDS)
    if args.extra_stopwords.strip():
        stopwords |= {w.strip().lower() for w in args.extra_stopwords.split(",") if w.strip()}

    cnt = build_counter(hints, stopwords)

    # filter by min freq
    if args.min_freq > 1:
        cnt = Counter({w: c for w, c in cnt.items() if c >= args.min_freq})

    if not cnt:
        raise SystemExit("After filtering, no tokens left. Try lower --min_freq or reduce stopwords.")

    wc = WordCloud(
        width=args.size,
        height=args.size,          # square
        background_color="white",
        max_words=args.max_words,
        collocations=False,        # avoid bigrams like "new york"
        prefer_horizontal=0.9,
        # font_path="path/to/font.ttf"  # if you do Chinese, you MUST set a CJK font
    ).generate_from_frequencies(cnt)

    # save
    plt.figure(figsize=(args.size/200, args.size/200), dpi=200)
    plt.imshow(wc, interpolation="bilinear")
    plt.axis("off")
    plt.tight_layout(pad=0)
    plt.savefig(args.out_png, bbox_inches="tight", pad_inches=0)
    print(f"[ok] files={len(files)} total_rows={total_rows} used_rows={used_rows} unique_words={len(cnt)}")
    print(f"[ok] saved: {args.out_png}")

if __name__ == "__main__":
    main()
