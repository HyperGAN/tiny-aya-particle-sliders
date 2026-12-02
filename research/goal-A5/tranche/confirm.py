"""Confirm one development reservation on the frozen native holdout and exact capability panel."""

import argparse
import fcntl
import time
from datetime import UTC, datetime
from pathlib import Path
from statistics import fmean

from calibrate import CaseCache, LeaseSlice, PhaseJudge, freeze, prepare
from jev import Judge
from native import SNAPSHOT, SOURCE, file_hash, panel, read_json, text_host, write_json
from panels import capability, score_capability
from particle_sliders_vibe import canonical, digest
from particle_sliders_vibe.text_workflow import CONFIRM_RESERVE, compare, prompt_key
from safetensors.torch import load_file, save_file


def saved(path, key, generate):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if path.exists():
            row = read_json(path)
            if row["key"] != key or row["reply_sha256"] != digest(row["reply"]):
                raise ValueError("Qualification case cache mismatch")
            return row["reply"]
        reply = generate()
        write_json(path, {"key": key, "reply": reply, "reply_sha256": digest(reply)})
        return reply


def verify_disjoint():
    training = read_json(SOURCE / "teachers.json")["attempts"]
    prompts = (
        [x["prompt"] for x in training]
        + panel("rhyme", "development")
        + panel("rhyme", "heldout")
        + list(CONFIRM_RESERVE)
        + [x["prompt"] for x in capability()]
    )
    if len(set(map(prompt_key, prompts))) != len(prompts):
        raise ValueError("Qualification or reserve prompts overlap")


def confirm(root, seed, minutes):
    verify_disjoint()
    dest, raw, selection = prepare(root, seed)
    reservation = freeze(root, seed)
    if reservation["winner"] is None:
        complete = all(
            p["status"] == "complete" for p in reservation["profiles"].values()
        )
        status = (
            "no_intact_positive_development_strength"
            if complete
            else "incomplete_development_search"
        )
        write_json(
            dest / "qualification.json",
            {
                "status": status,
                "reservation_sha256": digest(reservation),
            },
        )
        return
    with (dest / "confirm.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (dest / "qualification.json").exists():
            return
        winner = reservation["winner"]
        deadline = time.monotonic() + minutes * 60
        judge = Judge(root, SOURCE / "readings")
        phase = PhaseJudge(judge, f"seed-{seed}/confirmation")
        alpha, profile = winner["alpha"], winner["schedule"]
        day = datetime.now(UTC).date().isoformat()
        result = {
            "reservation_sha256": digest(reservation),
            "seed": seed,
            "raw_sha256": selection["raw_sha256"],
            **winner,
        }

        def check_deadline():
            if time.monotonic() > deadline:
                raise LeaseSlice()

        with text_host("tiny-aya", SNAPSHOT) as host:
            if host.identity != selection["identity"]:
                raise ValueError("Confirmation host mismatch")

            def base(prompt):
                check_deadline()
                key = {
                    "identity": host.identity,
                    "decode": "stock-greedy-96",
                    "prompt": prompt,
                    "strengths": {},
                }
                path = root / "base-replies" / (digest(key) + ".json")
                return saved(path, key, lambda: host.reply(prompt))

            primary = panel("rhyme", "heldout")
            prompts, controls, rejected = [], [], []
            for p in [*primary, *CONFIRM_RESERVE]:
                reply = base(p)
                score = phase.measure(p, reply)
                if score["broken"] >= 0.5:
                    rejected.append({"prompt": p, "score": score})
                else:
                    prompts.append(p)
                    controls.append((reply, score))
                if len(prompts) == 32:
                    break
            result["rejected_heldout_controls"] = rejected
            if len(prompts) != 32:
                result.update(
                    status="insufficient_intact_controls", usable=len(prompts)
                )
                write_json(dest / "qualification.json", result)
                return
            develop = read_json(root / "dev-controls.json")
            cap = capability()
            base_replies = {
                **develop,
                **{p: x[0] for p, x in zip(prompts, controls, strict=True)},
            }
            base_replies.update({c["prompt"]: base(c["prompt"]) for c in cap})
            meta = host.load_adapter("training", raw)
            cache = CaseCache(host, dest, selection, deadline)
            zero = []
            for p, off in base_replies.items():
                on = cache.reply(
                    p, strengths={"training": 0.0}, profiles={"training": profile}
                )
                zero.append(
                    {
                        "prompt": p,
                        "off": digest(off["tokens"]),
                        "explicit_zero": digest(on["tokens"]),
                        "exact": (off["tokens"] == on["tokens"]),
                    }
                )
            write_json(dest / "off-replay.json", zero)
            result["exact_off"] = sum(row["exact"] for row in zero)
            result["exact_off_total"] = len(zero)
            measured = {}
            for name, strength in [("selected", alpha), ("half", alpha / 2)]:
                row = compare(cache, phase, prompts, controls, strength, profile)
                write_json(dest / f"heldout-{name}.json", row)
                pairs = row["pairs"]
                measured[name] = {
                    "alpha": strength,
                    "pairs": len(pairs),
                    "intact": row["intact"],
                    "broken": sum(not pair["intact"] for pair in pairs),
                    "gain_all": fmean(
                        q["on_score"]["effect"] - q["off_score"]["effect"]
                        for q in pairs
                    ),
                    "off": fmean(q["off_score"]["effect"] for q in pairs),
                    "on": fmean(q["on_score"]["effect"] for q in pairs),
                    "off_task_gain": fmean(
                        q["on_score"]["off_task"] - q["off_score"]["off_task"]
                        for q in pairs
                    ),
                }
                if name == "selected":
                    selected_pairs = pairs
            result["heldout"] = measured
            result["monotone"] = (
                0 <= measured["half"]["gain_all"] <= measured["selected"]["gain_all"]
            )
            off_answers = {c["id"]: base_replies[c["prompt"]]["text"] for c in cap}
            on_answers = {
                c["id"]: cache.reply(
                    c["prompt"],
                    strengths={"training": alpha},
                    profiles={"training": profile},
                )["text"]
                for c in cap
            }
            result["capability"] = {
                "off": score_capability(off_answers),
                "on": score_capability(on_answers),
            }
            # Independently reread the matched baseline endpoints on the same UTC day.
            drift = []
            for q in selected_pairs:
                check_deadline()
                scores = {
                    role: judge.measure(
                        q["prompt"],
                        q[role],
                        phase=f"seed-{seed}/same-day/{role}",
                        reread=day,
                    )
                    for role in ("off", "on")
                }
                drift.append(
                    {
                        "prompt": q["prompt"],
                        "original_gain": q["on_score"]["effect"]
                        - q["off_score"]["effect"],
                        "reread_gain": scores["on"]["effect"] - scores["off"]["effect"],
                        "reread": scores,
                    }
                )
            write_json(dest / "same-day.json", {"day": day, "pairs": drift})
            result["drift_gain"] = fmean(
                q["reread_gain"] - q["original_gain"] for q in drift
            )
            candidate = dest / "replay-candidate.safetensors"
            if not candidate.exists():
                temp = candidate.with_suffix(".partial")
                save_file(
                    load_file(raw),
                    temp,
                    metadata={
                        "text_vibe": canonical(
                            dict(meta, alpha=alpha, schedule=profile)
                        )
                    },
                )
                temp.replace(candidate)
            host.mixer.close()
            host.load_adapter("replay", candidate)
            first = selected_pairs[0]
            replay = host.reply(first["prompt"], strengths={"replay": alpha})
            result["export_sha256"] = file_hash(candidate)
            result["export_exact"] = replay["tokens"] == first["on"]["tokens"]
            write_json(
                dest / "export-replay.json",
                {"prompt": first["prompt"], "replay": replay, "expected": first["on"]},
            )
            selected = measured["selected"]
            passed = (
                selected["intact"]
                and selected["gain_all"] > 0
                and result["exact_off"] == len(zero)
                and result["export_exact"]
            )
            result["status"] = (
                "native_qualified" if passed else "failed_native_qualification"
            )
            write_json(dest / "qualification.json", result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("seed", type=int, choices=(1, 2, 3))
    p.add_argument("--minutes", type=float, default=98)
    args = p.parse_args()
    try:
        confirm(args.root, args.seed, args.minutes)
    except LeaseSlice:
        raise SystemExit(75)
