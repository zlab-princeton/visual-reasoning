"""CPU checks for contrast fidelity, eligibility and answer leakage."""

from protocol import *

row = {
    "uid": "u",
    "source_images": ["original.png"],
    "eval_prompt": "Question?",
    "hint": "Crop and zoom the red object.",
    "preserve_hint": "Retain the labels.",
}
ref = messages(row, "hint_only")
assert len(ref) == 3 and ref[1]["role"] == "assistant"
for condition in ("generated", "duplicate_original", "crop_zoom"):
    msg = messages(row, condition, "helper.png")
    assert msg[:2] == ref[:2] and msg[2]["content"][-1] == ref[2]["content"][-1]
    assert len(msg[2]["content"]) == 2
assert messages(row, "preserve_generated", "helper.png")[:2] == messages(row, "preserve_hint_only")[:2]
assert not crop_candidate("Draw a simplified chart with the same values.")
assert crop_candidate("Zoom into the legend.")
assert (
    parse_ground('{"eligible": false, "bbox": null, "reason": "Do not crop is a prohibition"}')["eligible"]
    is False
)
for bbox in ("null", "[0,0,2000,1000]", "[1000,0,0,1000]", "[0,0,0,0]", "[0.25,0.25,0.75,0.75]"):
    try:
        parse_ground('{"eligible":true,"bbox":' + bbox + ',"reason":"test"}')
    except ValueError:
        pass
    else:
        raise AssertionError("Invalid/unlocalized crop silently accepted")
assert "answer" not in row and row["eval_prompt"] not in GROUND + row["hint"]
assert parse_ground('```json\n{"eligible":true,"bbox":[100,200,800,900],"reason":"target"}\n```')[
    "bbox"
] == [0.1, 0.2, 0.8, 0.9]
try:
    keyed([{"uid": "a"}, {"uid": "a"}])
except ValueError:
    pass
else:
    raise AssertionError("Duplicate UID accepted")
print(
    "PASS: matched history, identical final instructions, crop eligibility/schema, no question/answer in grounding, unique records"
)
