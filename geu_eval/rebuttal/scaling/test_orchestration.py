"""Exercise trajectory/resume integrity without loading models."""

import json
from pathlib import Path
import tempfile
from unittest.mock import patch
import run_scaling as m

with tempfile.TemporaryDirectory() as tmp:
    p = Path(tmp)
    for name in ["src", "vlm", "gen"]:
        (p / name).mkdir()
    for name in [
        "vlm/config.json",
        "gen/model_index.json",
        "src/batched_generation_flux.py",
        "src/local_stage3_ablation.py",
    ]:
        (p / name).write_text("{}")
    original = p / "original.png"
    original.write_bytes(b"mock image")
    row = {
        "uid": "sample",
        "benchmark": "ERQA",
        "question": "Q",
        "answer": "A",
        "source_images": [str(original)],
    }
    m.write(p / "samples.jsonl", [row])
    cfg = json.loads(Path(__file__).with_name("settings.json").read_text())
    cfg.update(
        engine_dir=str(p / "src"),
        out_root=str(p / "runs"),
        vlm=str(p / "vlm"),
        generator=str(p / "gen"),
        benchmarks={"test": {"samples_jsonl": str(p / "samples.jsonl")}},
    )
    cp = p / "config.json"
    cp.write_text(json.dumps(cfg))
    calls = []

    def fake(cmd, **kwargs):
        name = Path(cmd[1]).name
        get = lambda arg: cmd[cmd.index(arg) + 1]
        out = Path(get("--out_dir"))
        out.mkdir(parents=True, exist_ok=True)
        calls.append((name, str(out)))
        if name == "hint_once.py":
            m.write(out / "outputs.all.jsonl", [{**row, "gen_hint": "fixed hint", "error": None}])
        elif name == "batched_generation_flux.py":
            inp = m.read(get("--input_jsonl"))[0]
            image = out / "generated.png"
            image.write_bytes(b"mock image")
            m.write(
                out / "outputs.all.jsonl",
                [
                    {
                        "uid": inp["uid"],
                        "prompt": inp["gen_hint"],
                        "source_image": inp["source_images"][0],
                        "output_image": str(image),
                        "sample_idx": 0,
                        "error": None,
                    }
                ],
            )
        else:
            m.write(
                out / "outputs.all.jsonl",
                [
                    {
                        **row,
                        "pred": "A",
                        "error": None,
                        "sample_idx": -1 if get("--conditions") == "base" else 0,
                    }
                ],
            )

    with (
        patch.object(m.subprocess, "run", side_effect=fake),
        patch.object(m, "check_image", side_effect=lambda x: Path(x).read_bytes()),
    ):
        m.run(cp, "test")
        assert sum(x[0] == "batched_generation_flux.py" for x in calls) == 10
        assert sum(x[0] == "answer_round.py" for x in calls) == 8
        for n in range(2, 11):
            curr = m.read(p / f"runs/test/round{n:02d}/generation.jsonl")[0]
            prev = m.read(p / f"runs/test/round{n - 1:02d}/generation.jsonl")[0]
            assert curr["source_image"] == prev["output_image"] and curr["prompt"] == "fixed hint"
        calls.clear()
        m.run(cp, "test")
        assert not any(x[0] == "batched_generation_flux.py" for x in calls)
        bad = m.read(p / "runs/test/round02/generation.jsonl")
        bad[0]["prompt"] = "changed hint"
        m.write(p / "bad.jsonl", bad)
        try:
            m.generation_rows(p / "bad.jsonl", {"sample": {"gen_hint": "fixed hint"}})
        except ValueError:
            pass
        else:
            raise AssertionError("Changed hint accepted")
print("PASS: sequential chain, checkpoints, fixed hints, resume, mismatch rejection")
