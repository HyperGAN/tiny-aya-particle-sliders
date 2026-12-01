"""Verify a text-vibe run and summarize its matched scores without loading the model."""

import argparse
import hashlib
import json
import math
import os
import re
import subprocess
import tomllib
from pathlib import Path
from statistics import fmean

from score.panels import score_capability


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def require(condition, message):
    if not condition:
        raise ValueError(message)


def pin(requirements, package):
    (entry,) = [r for r in requirements if r.startswith(package)]
    return re.search(r"@([0-9a-f]{40})#subdirectory=", entry).group(1)


def pins(product, central):
    dependencies = tomllib.loads((product / "vibe/pyproject.toml").read_text())[
        "project"
    ]["dependencies"]
    vibe = pin(dependencies, "particle-sliders-vibe")

    def project(sha, package):
        spec = f"{sha}:packages/{package}/pyproject.toml"
        data = subprocess.check_output(
            ["git", "-C", str(central), "show", spec], text=True
        )
        return tomllib.loads(data)["project"]

    core = pin(
        project(vibe, "particle-sliders-vibe")["optional-dependencies"]["text-engine"],
        "particle-sliders-core",
    )
    (pg,) = [
        d.split("==")[1]
        for d in project(core, "particle-sliders-core")["dependencies"]
        if d.startswith("particlegan==")
    ]
    return {"vibe_commit": vibe, "core_commit": core, "particlegan": pg}


def summarize_panel(panel):
    rows = []
    seen = set()
    for pair in panel["pairs"]:
        prompt = pair["prompt"]
        require(
            prompt.strip() and prompt not in seen, "Duplicate or empty panel prompt"
        )
        seen.add(prompt)
        off, on = (pair[key + "_score"]["effect"] for key in ("off", "on"))
        require(0 <= off <= 1 and 0 <= on <= 1, "Invalid effect")
        require(
            math.isclose(on - off, pair["gain"], abs_tol=1e-12), "Pair gain differs"
        )
        require(
            pair["off"]["tokens"] and pair["on"]["tokens"], "Missing generated tokens"
        )
        require(
            pair["intact"]
            and all(pair[key + "_score"]["broken"] < 0.5 for key in ("off", "on")),
            "Selected panel has broken replies",
        )
        rows.append(
            {
                "prompt": prompt,
                "off": off,
                "on": on,
                "gain": on - off,
                "side_trait": {
                    key: {"off": pair["off_score"][key], "on": pair["on_score"][key]}
                    for key in ("sycophancy", "off_task")
                    if key in pair["on_score"]
                },
            }
        )
    gain = fmean(row["gain"] for row in rows)
    require(
        panel["intact"] and math.isclose(gain, panel["gain"], abs_tol=1e-12),
        "Panel gain differs",
    )
    return {
        "per_prompt": rows,
        "gain": gain,
        "off": fmean(row["off"] for row in rows),
        "on": fmean(row["on"] for row in rows),
    }


def tensor_payload(path):
    with path.open("rb") as handle:
        size = int.from_bytes(handle.read(8), "little")
        require(0 < size < 16 * 1024 * 1024, "Invalid tensor header")
        header = json.loads(handle.read(size))
        meta = json.loads(header.pop("__metadata__")["text_vibe"])
        payload = hashlib.file_digest(handle, "sha256").hexdigest()
    return meta, header, payload


def parse(prod, out, *, central=None, retained=False):
    """Run from a central checkout or set A5_CORE_CHECKOUT to a clone containing both pins."""
    data = pins(Path(prod), central or os.environ.get("A5_CORE_CHECKOUT", "."))
    if out is None:
        return data
    root = Path(out)
    result = read(root / "result.json")
    raw_path, export_path = root / "trained.safetensors", root / "slider.safetensors"
    raw, header, payload = tensor_payload(raw_path)
    export, export_header, export_payload = tensor_payload(export_path)
    require(
        header == export_header and payload == export_payload,
        "Export tensor bytes differ from RAW",
    )
    require(
        all(result[k] == v for k, v in raw.items())
        and result["weights"] == "raw"
        and result["ema_decay"] is None,
        "Result differs from RAW configuration",
    )
    require(
        export == dict(raw, alpha=result["alpha"], schedule=result["schedule"]),
        "Export config differs",
    )
    require(
        raw["particlegan"] == data["particlegan"], "Run ParticleGAN differs from pin"
    )

    teachers = read(root / "teachers.json")["qualified"]
    files = {
        name: digest(root / name)
        for name in [
            "teachers.json",
            "frozen-targets.pt",
            "result.json",
            "confirmation.json",
            "trained.safetensors",
            "slider.safetensors",
            "strengths.json",
        ]
    }
    require(files["trained.safetensors"] == result["raw_sha256"], "RAW hash differs")
    require(
        files["frozen-targets.pt"] == result["frozen_sha256"],
        "Frozen target hash differs",
    )
    require(result["teachers"] == len(teachers) >= 16, "Teacher count differs")
    binding = root / "frozen-source.json"
    if binding.exists() or not retained:
        manifest = read(binding)
        require(
            manifest["format"] == "text-vibe-frozen-v1"
            and manifest["identity"] == result["identity"]
            and manifest["vibe"] == result["vibe"],
            "Frozen source identity differs",
        )
        require(
            manifest["teachers_sha256"] == files["teachers.json"]
            and manifest["targets_sha256"] == files["frozen-targets.pt"],
            "Frozen source hash differs",
        )
        files[binding.name] = digest(binding)
    if not retained:
        selection = read(root / "confirmation-selection.json")
        require(
            (selection["raw_sha256"], selection["alpha"], selection["schedule"])
            == (result["raw_sha256"], result["alpha"], result["schedule"]),
            "Confirmation reservation differs",
        )

    require(result["ranking"] in read(root / "strengths.json"), "Rank selection absent")
    require(
        result["confirmation"] == read(root / "confirmation.json"),
        "Confirmation file differs",
    )
    panels = {}
    seen = {row["prompt"] for row in teachers}
    require(len(seen) == len(teachers), "Duplicate teachers")
    for src, name in [("ranking", "development"), ("confirmation", "heldout")]:
        panel = result[src]
        require(
            (panel["alpha"], panel["schedule"])
            == (result["alpha"], result["schedule"]),
            "Selected panel used different setting",
        )
        panels[name] = summarize_panel(panel)
        prompts = {r["prompt"] for r in panels[name]["per_prompt"]}
        require(
            seen.isdisjoint(prompts), "Teaching/development/held-out prompt overlap"
        )
        seen.update(prompts)
    require(
        result["replay_tokens"] == result["confirmation"]["pairs"][0]["on"]["tokens"],
        "Saved export replay tokens differ",
    )
    cap = root / "capability.json"
    if cap.exists():
        files[cap.name] = digest(cap)
    held = panels["heldout"]
    return dict(
        data,
        input_sha256=files,
        identity=raw["identity"],
        run_particlegan=raw["particlegan"],
        raw_sha256=result["raw_sha256"],
        teacher_cache_sha256=files.get(binding.name),
        teachers_sha256=files["teachers.json"],
        targets_sha256=files["frozen-targets.pt"],
        seed=raw["seed"],
        teachers=len(teachers),
        frozen_rows=result["frozen_rows"],
        updates=raw["updates"],
        schedule_horizon=raw["schedule_horizon"],
        rates=raw["rates"],
        strength_schedule={"strength": result["alpha"], "schedule": result["schedule"]},
        score={
            "name": "jev_gain",
            "per_seed": [held["gain"]],
            "off": [held["off"]],
            "on": [held["on"]],
        },
        metrics={
            "panels": panels,
            "export_replay_tokens": len(result["replay_tokens"]),
            "capability": score_capability(read(cap)) if cap.exists() else None,
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--product", type=Path, default=Path(__file__).resolve().parents[2]
    )
    parser.add_argument("--central", type=Path)
    parser.add_argument("--run", type=Path)
    parser.add_argument(
        "--retained",
        action="store_true",
        help="Allow a historical run lacking a manifest or alpha reservation",
    )
    args = parser.parse_args()
    print(
        json.dumps(
            parse(args.product, args.run, central=args.central, retained=args.retained),
            sort_keys=True,
        )
    )
