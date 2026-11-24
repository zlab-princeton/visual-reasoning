"""Score pending Janus answers with the recorded Flash-Lite prompts and output budgets."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import re
import sys
import time
from urllib import error, request

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from judge_connection import auth_headers

FULL_FIELDS = ("normalized_pred", "normalized_answer", "rationale", "matched_option_index")


def parse_result(raw, stage):
    if stage == "original256":
        match = re.search(r"\{[\s\S]*\}", raw)
        result = json.loads(match.group() if match else raw)
    else:
        text = raw.lstrip()
        result, end = json.JSONDecoder().raw_decode(text)
        tail = text[end:]
        if "{" in tail or re.search(r"""(?i)\bcorrect\s*["']?\s*:""", tail):
            raise ValueError("Multiple decisions")
    if not isinstance(result, dict) or type(result.get("correct")) is not bool:
        raise ValueError("Missing boolean decision")
    if stage != "decision_only256" and not all(k in result for k in FULL_FIELDS):
        raise ValueError("Missing judge fields")
    return result


def judge(row, config, formats):
    payload = {k: row[k] for k in ("uid", "benchmark", "options", "pred", "answer")}
    if not payload["options"]:
        payload["eval_prompt"] = row["question"]
    primary = config["system_instruction"]
    decision = primary.split("Return ONLY JSON with keys:")[0] + formats["decision_suffix"]
    stages = [
        ("original256", 256, primary),
        ("format256", 256, primary),
        ("concise1024", 1024, primary + formats["concise_suffix"]),
        ("decision_only256", 256, decision),
    ]
    truncated = False
    attempts = []
    ident = {k: row[k] for k in ("uid", "benchmark", "condition")}
    for stage, limit, instruction in stages:
        if stage == "format256" and truncated:
            stage, limit = "truncated1024", 1024
        body = {
            "model": config["model"],
            "temperature": config["temperature"],
            "max_tokens": limit,
            "response_format": config["response_format"],
            "messages": [
                {"role": "system", "content": instruction},
                {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
            ],
        }
        for attempt in range(3):
            req = request.Request(
                os.environ["JUDGE_URL"],
                data=json.dumps(body).encode(),
                headers={**auth_headers(), "Content-Type": "application/json"},
            )
            try:
                with request.urlopen(req, timeout=60) as response:
                    data = json.load(response)
                if data.get("model") != config["model"]:
                    raise RuntimeError("Endpoint returned a different model")
                choice = data["choices"][0]
                finish = choice.get("finish_reason")
                if stage == "original256" and finish == "length":
                    truncated = True
                attempts.append({"stage": stage, "finish_reason": finish, "usage": data.get("usage")})
                value = parse_result(choice["message"]["content"] or "", stage)
                return {
                    **ident,
                    "correct": value["correct"],
                    "judge": value,
                    "method": config["model"],
                    "repair_stage": stage,
                    "max_tokens": limit,
                    "attempts": attempts,
                }
            except error.HTTPError as exc:
                if exc.code in (401, 403, 404):
                    raise
                attempts.append({"stage": stage, "http_status": exc.code})
            except (ValueError, KeyError, IndexError, TypeError, error.URLError, TimeoutError) as exc:
                attempts.append({"stage": stage, "error": type(exc).__name__})
            if attempt < 2:
                time.sleep(1)
    return {**ident, "correct": None, "attempts": attempts}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="Scoring directory created by score_rules.py")
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()
    config = json.loads((ROOT / "judge_config.json").read_text())
    formats = json.loads(Path(__file__).with_name("judge_formats.json").read_text())
    queue = args.directory / "needs_semantic_judge.jsonl"
    destination = args.directory / "semantic.jsonl"
    ident = lambda row: (row["uid"], row["condition"])
    done = (
        {ident(json.loads(line)) for line in destination.read_text().splitlines()}
        if destination.exists()
        else set()
    )
    pending = [row for line in queue.read_text().splitlines() if ident(row := json.loads(line)) not in done]
    unresolved = 0
    with (
        destination.open("a", encoding="utf-8") as valid,
        (args.directory / "semantic_errors.jsonl").open("a") as errors,
    ):
        with ThreadPoolExecutor(args.workers) as pool:
            for row in pool.map(lambda item: judge(item, config, formats), pending):
                target = valid if row["correct"] is not None else errors
                unresolved += row["correct"] is None
                target.write(json.dumps(row, ensure_ascii=False) + "\n")
                target.flush()
    if unresolved:
        raise SystemExit(f"{unresolved} judgments remain unresolved")


if __name__ == "__main__":
    main()
