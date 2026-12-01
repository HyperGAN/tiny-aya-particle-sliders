"""Measure exact OFF tokens and capability on the saved Tiny Aya rhyme export."""

import argparse
import hashlib
import json
from importlib.metadata import version
from pathlib import Path

from panels import capability, panel, score_capability, validate_splits


def file_hash(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def token_hash(reply):
    return hashlib.sha256(
        json.dumps(reply["tokens"], separators=(",", ":")).encode()
    ).hexdigest()


def replay(snapshot, run):
    from particle_sliders_vibe.text_device import text_host

    report = json.loads((run / "result.json").read_bytes())
    teachers = json.loads((run / "teachers.json").read_bytes())
    validate_splits("rhyme", [row["prompt"] for row in teachers["qualified"]])
    cap = {row["prompt"]: row["id"] for row in capability()}
    prompts = list(cap) + panel("rhyme", "development") + panel("rhyme", "heldout")
    historical = report["confirmation"]["pairs"][0]
    prompts.append(historical["prompt"])
    raw_sha = file_hash(run / "trained.safetensors")
    if report["raw_sha256"] != raw_sha:
        raise ValueError("Unexpected RAW")
    with text_host("tiny-aya", snapshot) as host:
        if host.identity != report["identity"]:
            raise ValueError("Base model identity differs")
        base = {prompt: host.reply(prompt) for prompt in prompts}
        meta = host.load_adapter("rhyme", run / "slider.safetensors")
        if (meta["alpha"], meta["schedule"]) != (report["alpha"], report["schedule"]):
            raise ValueError("Export differs from reserved strength and schedule")
        comparisons = []
        active = {}
        for prompt in prompts:
            zero = host.reply(prompt, strengths={"rhyme": 0.0})
            comparisons.append(
                {
                    "prompt": prompt,
                    "base_sha256": token_hash(base[prompt]),
                    "zero_sha256": token_hash(zero),
                    "exact": base[prompt]["tokens"] == zero["tokens"],
                }
            )
            if prompt in cap:
                active[cap[prompt]] = host.reply(
                    prompt, strengths={"rhyme": meta["alpha"]}
                )["text"]
        exported = host.reply(historical["prompt"], strengths={"rhyme": meta["alpha"]})
    return {
        "device": "cuda",
        "identity": report["identity"],
        "weights": "raw",
        "raw_sha256": raw_sha,
        "export_sha256": file_hash(run / "slider.safetensors"),
        "schedule": meta["schedule"],
        "strength": meta["alpha"],
        "comparisons": comparisons,
        "exact": sum(r["exact"] for r in comparisons),
        "capability_off": score_capability(
            {cid: base[p]["text"] for p, cid in cap.items()}
        ),
        "capability_on": score_capability(active),
        "archived_export_replay": exported["tokens"] == historical["on"]["tokens"],
        "versions": {
            p: version(p)
            for p in [
                "torch",
                "transformers",
                "particle-sliders-core",
                "particlegan",
                "particle-sliders-vibe",
            ]
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("run", type=Path)
    parser.add_argument("output", type=Path, help="New output path")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output already exists")
    result = replay(args.snapshot, args.run)
    with args.output.open("x") as handle:
        json.dump(result, handle, indent=2)
    print(
        json.dumps(
            {
                key: result[key]
                for key in (
                    "exact",
                    "archived_export_replay",
                    "capability_off",
                    "capability_on",
                )
            },
            sort_keys=True,
        )
    )
