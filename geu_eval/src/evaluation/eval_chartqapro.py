import ast
import re
from typing import List, Optional, Any
import json
import argparse

from anls import anls_score


def load_predictions(file_path: str):
    """
    Supports:
      - .jsonl: one json dict per line (your format)
      - .json:  a list[dict] (original evaluator format)
    Returns a list[dict] in the evaluator's expected schema:
      {"Answer": [...], "Question Type": str, "Year": [...], "prediction": str, ...}
    """
    if file_path.endswith(".jsonl"):
        rows = []
        with open(file_path, "r", encoding="utf-8") as f:
            for lineno, line in enumerate(f, 1):
                line = line.strip()
                if not line:
                    continue
                try:
                    ex = json.loads(line)
                except json.JSONDecodeError as e:
                    raise ValueError(f"Bad JSON on line {lineno}: {e}")

                meta = ex.get("meta") or {}
                # prediction: prefer `pred`, else strip raw_model_text
                pred = ex.get("pred", None)
                if pred is None:
                    pred = ex.get("raw_model_text", "")
                if pred is None:
                    pred = ""
                pred = str(pred).strip()
                # raw_model_text often starts with "\n"
                pred = pred.lstrip("\n").strip()

                ans = ex.get("answer", "")
                if ans is None:
                    ans = ""
                ans = str(ans).strip()

                qtype = meta.get("question_type", ex.get("question_type", ex.get("Question Type", "")))
                year = meta.get("year", ex.get("year", ex.get("Year", ["NO"])))
                if year is None:
                    year = ["NO"]
                if isinstance(year, str):
                    year = [year]

                rows.append({
                    "uid": ex.get("uid"),
                    "Answer": [ans],                # evaluator expects a list; it uses Answer[-1]
                    "Question Type": str(qtype),
                    "Year": list(year),
                    "prediction": pred,
                })
        return rows

    # Fallback: original .json list format
    with open(file_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise ValueError("Expected a JSON list for .json input.")
    return data


def fix_list_format(item: str) -> Any:
    if not isinstance(item, str):
        return item
    match = re.match(r"^\[(.*)\]$", item.strip())
    if not match:
        return item
    content = match.group(1)
    corrected = re.sub(r"(?<!['\w])(\w[^,]*?)(?!['\w])", r"'\1'", content)
    try:
        return ast.literal_eval(f"[{corrected}]")
    except (SyntaxError, ValueError):
        return item


def parse_to_list(text: str) -> Optional[List[str]]:
    if not isinstance(text, str):
        return None
    try:
        parsed = ast.literal_eval(text)
    except Exception:
        return None
    if isinstance(parsed, list):
        return [str(x).strip(" '") for x in parsed]
    return None


def to_float(text: str) -> Optional[float]:
    try:
        return float(text.strip().strip('%'))
    except ValueError:
        return None


def evaluate_single_answer(target: str, prediction: str, max_relative_change: float = 0.05) -> float:
    t = target.strip().strip('%').strip()
    p = prediction.strip().strip('%').strip()

    t_f = to_float(t)
    p_f = to_float(p)
    if t_f is not None and p_f is not None:
        if t_f == 0.0:
            return 1.0 if p_f == 0.0 else 0.0
        change = abs(p_f - t_f) / abs(t_f)
        return 1.0 if change <= max_relative_change else 0.0

    return anls_score(prediction=p.lower(), gold_labels=[t.lower()], threshold=0.5)


def relaxed_correctness_chartqapro(
    target: str,
    prediction: str,
    max_relative_change: float = 0.05,
    year_flags: Optional[List[str]] = None,
    always_use_exact_match: bool = False,
) -> float:
    fixed_t = fix_list_format(target)
    t_list = parse_to_list(str(fixed_t)) or [str(target)]
    p_list = parse_to_list(str(prediction)) or [str(prediction)]

    n = len(t_list)
    if year_flags is None:
        year_flags = ["NO"] * n
    if len(year_flags) < n:
        year_flags = year_flags * n  # original behavior

    scores: List[float] = []
    for idx in range(max(len(t_list), len(p_list))):
        if idx >= len(t_list) or idx >= len(p_list):
            scores.append(0.0)
            continue

        t_item, p_item, flag = t_list[idx], p_list[idx], year_flags[idx]
        flag_cond = True if str(flag).upper() == 'YES' else False

        if flag_cond or always_use_exact_match:
            scores.append(1.0 if t_item.strip().lower() == p_item.strip().lower() else 0.0)
        else:
            scores.append(evaluate_single_answer(t_item, p_item, max_relative_change))

    return sum(scores) / len(scores) if scores else 0.0


def evaluate_predictions_chartqapro(predictions, pred_key='prediction'):
    # be defensive: missing fields shouldn't crash evaluation
    gts = [str(x.get('Answer', [''])[-1]).strip(".\n") for x in predictions]
    preds = [str(x.get(pred_key, '')).strip(".\n") for x in predictions]
    splits = [x.get('Question Type', '') for x in predictions]
    year_flags = [x.get('Year', ['NO']) for x in predictions]

    match_nums_per_split = {}
    match_nums = []

    for gt, pred, split, year_flags_per_row in zip(gts, preds, splits, year_flags):
        if not isinstance(year_flags_per_row, list):
            year_flags_per_row = [str(year_flags_per_row)]

        # original code special-cased "Conversational"
        if split == 'Conversational':
            year_flags_per_row = year_flags_per_row[-1:]

        if split not in match_nums_per_split:
            match_nums_per_split[split] = []

        always_use_exact_match = True if split in ['Fact Checking', 'Multi Choice'] else False
        score = relaxed_correctness_chartqapro(
            gt, pred, year_flags=year_flags_per_row, always_use_exact_match=always_use_exact_match
        )
        match_nums_per_split[split].append(score)
        match_nums.append(score)

    final_numbers = {split: (sum(vals) / len(vals) if vals else 0.0)
                     for split, vals in match_nums_per_split.items()}
    final_numbers['Overall'] = sum(match_nums) / len(match_nums) if match_nums else 0.0
    return final_numbers


def main():
    parser = argparse.ArgumentParser(description="Evaluate ChartQAPro predictions (supports JSONL).")
    parser.add_argument("--predictions-file", type=str, required=True,
                        help="Path to the JSONL/JSON file containing model predictions.")
    args = parser.parse_args()

    predictions = load_predictions(args.predictions_file)
    scores = evaluate_predictions_chartqapro(predictions)

    print("📊 Evaluation Results:")
    for k, v in scores.items():
        print(f"  • {k:<15}: {v * 100:.2f}%")


if __name__ == "__main__":
    main()
