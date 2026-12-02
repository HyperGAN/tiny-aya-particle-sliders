"""Native Tiny Aya rhyme tranche. Each entry point holds one external GPU lease."""

import argparse
import hashlib
import os
import sys
from pathlib import Path

from particle_sliders_vibe import read_json, write_json
from particle_sliders_vibe.text_device import text_host

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "score"))
from panels import panel, validate_splits

SNAPSHOT = Path(
    os.environ.get(
        "A5_TINY_AYA_SNAPSHOT",
        "/ml2/trained/huggingface/hub/models--CohereLabs--tiny-aya-global/snapshots/af89d219b53ed9b13b8a4645f9c8028973510324",
    )
)
SOURCE = Path(
    os.environ.get(
        "A5_RHYME_HISTORY",
        "/ml2/sliders/local-text-qualification-20261127/studio/text-runs/aeff39f8-8053-4583-9b26-f87180ce00c3/1/fit",
    )
)
FILES = {
    "teachers.json": "cea15ba870dcaa546c93b04e62615c1f7238a160ca1befd6b87307be66122c76",
    "frozen-targets.pt": "e3c8d455223b939c9e0ca5ac4548279cb41634faae5af0a7d88c3e034d88418c",
    "trained.safetensors": "cb7a19f5e7ef8ec791a5b91b8578fb9390a8bc7165d0f8b849a8942b8322e56d",
}


def file_hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def source(root):
    for name, expected in FILES.items():
        if file_hash(SOURCE / name) != expected:
            raise ValueError(f"Historical file changed: {name}")
    report = read_json(SOURCE / "result.json")
    teachers = read_json(SOURCE / "teachers.json")
    validate_splits("rhyme", [row["prompt"] for row in teachers["attempts"]])
    if (
        report["seed"] != 1
        or report["updates"] != 448
        or report["raw_sha256"] != FILES["trained.safetensors"]
        or report["frozen_sha256"] != FILES["frozen-targets.pt"]
    ):
        raise ValueError("Historical fit identity mismatch")
    frozen = root / "frozen"
    frozen.mkdir(exist_ok=True)
    for name in ("teachers.json", "frozen-targets.pt"):
        dest = frozen / name
        if not dest.exists():
            dest.symlink_to(SOURCE / name)
        if file_hash(dest) != FILES[name]:
            raise ValueError("Frozen source differs")
    write_json(
        frozen / "frozen-source.json",
        {
            "format": "text-vibe-frozen-v1",
            "identity": report["identity"],
            "vibe": report["vibe"],
            "teachers_sha256": FILES["teachers.json"],
            "targets_sha256": FILES["frozen-targets.pt"],
        },
    )
    return report


def dev_controls(root):
    report = source(root)
    path = root / "dev-controls.json"
    result = read_json(path) if path.exists() else {}
    with text_host("tiny-aya", SNAPSHOT) as host:
        if host.identity != report["identity"]:
            raise ValueError("Unexpected base identity")
        for prompt in panel("rhyme", "development"):
            if prompt not in result:
                result[prompt] = host.reply(prompt)
                write_json(path, result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    dev_controls(parser.parse_args().root)
