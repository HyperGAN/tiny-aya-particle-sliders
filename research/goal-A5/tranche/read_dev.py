"""Judge the saved native development OFF controls with the frozen instrument."""

import sys
from pathlib import Path

from jev import Judge
from native import SOURCE, panel, read_json, write_json


def score_controls(root):
    judge = Judge(root, SOURCE / "readings")
    controls = read_json(root / "dev-controls.json")
    scored = {}
    for prompt in panel("rhyme", "development"):
        if prompt in controls:
            reply = controls[prompt]
            scored[prompt] = {
                "reply": reply,
                "score": judge.measure(prompt, reply, phase="development/off"),
            }
            write_json(root / "dev-off-scores.json", scored)
    print(f"Judged {len(scored)} native development controls")


if __name__ == "__main__":
    score_controls(Path(sys.argv[1]))
