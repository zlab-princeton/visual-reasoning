import argparse
import re
import json

def load_data(path):
    """支持:
    - .json (list)
    - .jsonl
    - 多个 json 拼接（你现在这种）
    """
    with open(path, "r") as f:
        text = f.read().strip()

    # 1) 尝试标准 json list
    try:
        data = json.loads(text)
        if isinstance(data, list):
            return data
    except:
        pass

    # 2) 尝试 jsonl
    data = []
    for line in text.splitlines():
        line = line.strip()
        if line:
            try:
                data.append(json.loads(line))
            except:
                pass
    if len(data) > 0:
        return data

    # 3) fallback：拼接 json
    decoder = json.JSONDecoder()
    data = []
    idx = 0
    while idx < len(text):
        while idx < len(text) and text[idx].isspace():
            idx += 1
        if idx >= len(text):
            break
        obj, end = decoder.raw_decode(text, idx)
        data.append(obj)
        idx = end

    return data


def normalize_text(text):
    if text is None:
        return ""
    text = str(text)

    text = text.replace("（", "(").replace("）", ")")
    text = text.replace("**", "").replace("__", "").replace("`", "")

    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\s*\n\s*", "\n", text).strip()
    return text


def extract_pred_letter(pred):
    text = normalize_text(pred)
    if not text:
        return None, "empty"

    # 0) single char
    if re.fullmatch(r"[A-D]", text, flags=re.IGNORECASE):
        return text.upper(), "full_single"

    # 1) (A)
    m = re.search(r"\(\s*([A-D])\s*\)", text, flags=re.IGNORECASE)
    if m:
        return m.group(1).upper(), "paren"

    # 2) explicit phrases
    patterns = [
        r"(?:final answer|answer|correct answer)\s*(?:is|:)?\s*\(?\s*([A-D])\s*\)?",
        r"(?:option|choice)\s*(?:is|:)?\s*\(?\s*([A-D])\s*\)?",
    ]
    for p in patterns:
        m = re.search(p, text, flags=re.IGNORECASE)
        if m:
            return m.group(1).upper(), "explicit"

    # 3) last lines
    lines = [l.strip() for l in text.splitlines() if l.strip()]
    for line in reversed(lines[-3:]):
        if re.fullmatch(r"[A-D]", line, flags=re.IGNORECASE):
            return line.upper(), "last_line"
        m = re.fullmatch(r"\(\s*([A-D])\s*\)", line, flags=re.IGNORECASE)
        if m:
            return m.group(1).upper(), "last_line_paren"

    # 4) tail
    tail = text[-100:]
    m = re.search(r"\(\s*([A-D])\s*\)\s*$", tail, flags=re.IGNORECASE)
    if m:
        return m.group(1).upper(), "tail"

    m = re.search(r"\b([A-D])\b\s*$", tail, flags=re.IGNORECASE)
    if m:
        return m.group(1).upper(), "tail_letter"

    # 5) fallback
    matches = re.findall(r"\b([A-D])\b", text, flags=re.IGNORECASE)
    if matches:
        return matches[-1].upper(), "fallback"

    return None, "none"


def compute_accuracy(path):
    data = load_data(path)

    total = len(data)
    parsed = 0
    correct = 0

    for d in data:
        pred = d.get("pred", "")
        answer = str(d.get("answer", "")).strip().upper()

        pred_letter, _ = extract_pred_letter(pred)

        if pred_letter is None:
            continue

        parsed += 1
        if pred_letter == answer:
            correct += 1

    print(f"Total: {total}")
    print(f"Parsed: {parsed}")
    print(f"Correct: {correct}")
    print(f"Acc (all): {correct/total:.4f}")
    print(f"Acc (parsed): {correct/parsed:.4f}" if parsed else "")


# ===== 使用 =====
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate VSTAR predictions.")
    parser.add_argument("input_jsonl", help="Prediction JSON or JSONL file")
    args = parser.parse_args()
    compute_accuracy(args.input_jsonl)
