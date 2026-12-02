"""Fit a missing seed once on the shared, hash-verified native teaching fields."""

import sys
from pathlib import Path

from jev import Judge
from native import SNAPSHOT, SOURCE, file_hash, read_json, source, text_host, write_json
from particle_sliders_vibe.text_model import fit
from particle_sliders_vibe.text_workflow import load_frozen


def train(root, seed):
    if seed not in (2, 3):
        raise ValueError("Only the missing two fits may start")
    report = source(root)
    judge = Judge(root, SOURCE / "readings")
    work = root / f"seed-{seed}"
    work.mkdir(exist_ok=True)
    if (work / "fit-start.json").exists() or list(work.glob("*.safetensors")):
        raise RuntimeError("Existing training state; never repeat a completed update")
    with text_host("tiny-aya", SNAPSHOT) as host:
        pairs, rows = load_frozen(root / "frozen", work, host.identity, report["vibe"])
        controls = read_json(root / "dev-off-scores.json")
        if len(controls) != 16 or any(
            row["score"]["broken"] >= 0.5 for row in controls.values()
        ):
            raise RuntimeError("Intact development controls incomplete")
        checks = []

        def check(step):
            prompt = pairs[len(checks)]["prompt"]
            reply = host.reply(prompt, strengths={"training": 1.0})
            checkpoint = work / (
                "trained.safetensors" if step == 448 else f"raw-{step}.safetensors"
            )
            row = {
                "updates": step,
                "prompt": prompt,
                "reply": reply,
                "raw_sha256": file_hash(checkpoint),
            }
            checks.append(row)
            write_json(work / "fit-checks.json", checks)
            row["score"] = judge.measure(
                prompt, reply, phase=f"seed-{seed}/fit-{step}", fit=True
            )
            write_json(work / "fit-checks.json", checks)
            print(
                f"Seed {seed}, {step}/448 on fixed horizon 1024, integrity {row['score']['broken']:.3f}",
                flush=True,
            )
            if row["score"]["broken"] >= 0.5:
                write_json(work / "fit-stopped.json", row)
                raise RuntimeError("Quarter-check integrity failure; candidate stopped")

        write_json(
            work / "fit-start.json",
            {
                "seed": seed,
                "frozen": read_json(work / "frozen-source.json"),
                "steps": 448,
                "horizon": 1024,
                "ema_decay": None,
            },
        )
        meta = fit(
            host,
            rows,
            work / "trained.safetensors",
            steps=448,
            horizon=1024,
            seed=seed,
            generator_lr=0.00075,
            critic_lr=0.009,
            ema_decay=None,
            check_output=check,
        )
        if (
            meta["updates"] != 448
            or meta["seed"] != seed
            or meta["ema_decay"] is not None
            or [c["updates"] for c in checks] != [112, 224, 336, 448]
        ):
            raise ValueError("Fit completion differs from registration")
        write_json(
            work / "fit-result.json",
            {"metadata": meta, "raw_sha256": file_hash(work / "trained.safetensors")},
        )


if __name__ == "__main__":
    train(Path(sys.argv[1]), int(sys.argv[2]))
