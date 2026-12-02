"""Recompute native effects and reconcile every paid dispatch from preserved receipts."""

import argparse
import json
import sqlite3
from collections import Counter
from datetime import datetime
from decimal import ROUND_CEILING, Decimal
from pathlib import Path
from statistics import fmean, stdev

from calibrate import PROFILES
from jev import (
    ENDPOINT,
    MAX_ATTEMPTS,
    MAX_NANODOLLARS,
    MAX_RETRIES,
    QUESTIONS,
    RATE,
    raw_state,
)
from native import FILES, SOURCE, file_hash, panel
from particle_sliders.scalar_search import verify_search
from particle_sliders_vibe import digest, read_json, write_json
from particle_sliders_vibe.image_judge import JEV, answers


def decision_key(prompt, reply, questions, day=None):
    binding = {
        "model": JEV,
        "state": raw_state(prompt, reply),
        "questions": questions,
        "endpoint": ENDPOINT,
        "images": [],
    }
    return digest(
        binding if day is None else {"binding": binding, "reread_utc_day": day}
    )


def account(root):
    records, scores = [], {}
    if (root / "billing-rows.json").is_file():
        rows = read_json(root / "billing-rows.json")
        for name, expected in read_json(root / "files.json").items():
            path = (root / name).resolve()
            assert path.is_relative_to(root.resolve()) and file_hash(path) == expected
    else:
        with sqlite3.connect(f"file:{root}/billing.sqlite?mode=ro", uri=True) as db:
            db.row_factory = sqlite3.Row
            rows = list(db.execute("SELECT * FROM attempts ORDER BY id"))
    known, unknown_risk, tokens, retries, gross = 0, 0, 0, 0, 0
    count = Counter()
    for i, r in enumerate(rows, 1):
        assert r["id"] == i and r["receipt"], "unreconciled dispatch"
        path = root / r["receipt"]
        item = read_json(path)
        assert (
            item["id"] == i
            and item["key"] == r["key"]
            and item["status"] == r["status"]
        )
        phase = r["phase"].split("/")
        if len(phase) >= 2 and phase[1] in ("confirmation", "same-day"):
            assert phase[0] in ("seed-1", "seed-2", "seed-3")
            reserved = read_json(root / phase[0] / "confirmation-selection.json")
            assert reserved["winner"] is not None
            assert datetime.fromisoformat(
                reserved["frozen_utc"]
            ) <= datetime.fromisoformat(r["utc"])
        binding = item["binding"]
        assert (
            binding["model"] == JEV
            and binding["endpoint"] == ENDPOINT
            and binding["images"] == []
        )
        assert binding["questions"] in [
            QUESTIONS,
            {k: v for k, v in QUESTIONS.items() if k != "off_task"},
        ]
        assert item["request_sha256"] == digest(
            {
                "model": JEV,
                "state": [binding["state"]],
                "questions": binding["questions"],
                "include_usage": True,
            }
        )
        assert known + unknown_risk + r["reserved"] <= MAX_NANODOLLARS
        retries += r["retry"]
        if r["known"] is None:
            unknown_risk += r["reserved"]
        else:
            known += r["known"]
        assert (
            r["known"] == item["known_nanodollars"]
            and r["reserved"] == item["reserved_nanodollars"]
        )
        count[r["status"]] += 1
        if r["status"] == "ok":
            body = item["body"]
            assert (
                body == json.loads(item["raw_response"])
                and digest(body) == item["body_sha256"]
                and body["model"] == JEV
            )
            usage = body["usage"]
            assert 0 < usage["input_tokens"] <= 4096
            assert r["known"] == int(
                (Decimal(str(usage["cost"])) * 10**9).to_integral_value(
                    rounding=ROUND_CEILING
                )
            )
            tokens += usage["input_tokens"]
            gross += RATE * usage["input_tokens"]
            values = answers(body, binding["questions"])
            assert r["key"] not in scores and values is not None
            scores[r["key"]] = values
        records.append([i, file_hash(path)])
    assert (
        len(rows) <= MAX_ATTEMPTS
        and retries <= MAX_RETRIES
        and known + unknown_risk <= MAX_NANODOLLARS
    )
    return {
        "attempts": len(rows),
        "retries": retries,
        "status": dict(count),
        "known_usd": known / 1e9,
        "reserved_unknown_usd": unknown_risk / 1e9,
        "total_upper_usd": (known + unknown_risk) / 1e9,
        "successful_input_tokens": tokens,
        "successful_catalog_gross_usd": gross / 1e9,
        "receipt_set_sha256": digest(records),
    }, scores


def scores_for(scores, prompt, reply, day=None):
    if not reply["text"]:
        return {"effect": 0.0, "broken": 1.0, "off_task": 1.0}
    return scores[decision_key(prompt, reply, QUESTIONS, day)]


def pairs(row, scores):
    values, side = [], []
    broken = 0
    for q in row["pairs"]:
        for role in ["off", "on"]:
            expected = scores_for(scores, q["prompt"], q[role])
            assert q[role + "_score"] == expected
        intact = q["on_score"]["broken"] < 0.5
        gain = q["on_score"]["effect"] - q["off_score"]["effect"]
        assert q["intact"] == intact and q["gain"] == (gain if intact else None)
        broken += int(not intact)
        values.append(gain)
        side.append(q["on_score"]["off_task"] - q["off_score"]["off_task"])
    mean = fmean(values)
    assert row["intact"] == (broken == 0) and row["gain"] == (None if broken else mean)
    return {
        "gain": mean,
        "off_task_difference": fmean(side),
        "broken": broken,
        "n": len(values),
    }


def audit_seed(root, seed, scores):
    dest = root / f"seed-{seed}"
    result = {"seed": seed}
    public_archive = (root / "billing-rows.json").is_file()
    if seed == 1 and not public_archive:
        assert file_hash(SOURCE / "trained.safetensors") == FILES["trained.safetensors"]
    if (dest / "fit-stopped.json").exists():
        failure = read_json(dest / "fit-stopped.json")
        return {
            "seed": seed,
            "status": "stopped_at_fit",
            "updates": failure["updates"],
            "score": failure["score"],
        }
    if (dest / "fit-result.json").exists():
        fit = read_json(dest / "fit-result.json")
        if not public_archive:
            assert fit["raw_sha256"] == file_hash(dest / "trained.safetensors")
        assert [q["updates"] for q in read_json(dest / "fit-checks.json")] == [
            112,
            224,
            336,
            448,
        ]
    selection = read_json(dest / "training-selection.json")
    assert (
        selection["teachers"] == FILES["teachers.json"]
        and selection["frozen_targets"] == FILES["frozen-targets.pt"]
    )
    result["raw_sha256"] = selection["raw_sha256"]
    res = read_json(dest / "confirmation-selection.json")
    assert res["selection"] == selection and res["development"] == panel(
        "rhyme", "development"
    )
    result["dev"] = res["winner"]
    result["reservation_utc"] = res["frozen_utc"]
    for profile in PROFILES:
        record = res["profiles"][profile]
        for alpha, value in record["trace"]:
            row = read_json(dest / profile / f"probe-{alpha.hex()}.json")
            assert [q["prompt"] for q in row["pairs"]] == res["development"]
            pairs(row, scores)
            assert value == row["gain"]
        best = record.get("best")
        if best:
            verify_search(record["trace"], best[0])
    qual = read_json(dest / "qualification.json")
    assert qual["reservation_sha256"] == digest(res)
    result["status"] = qual["status"]
    if "heldout" not in qual:
        return result
    levels = {}
    for level in ["half", "selected"]:
        data = read_json(dest / f"heldout-{level}.json")
        levels[level] = pairs(data, scores)
        assert (
            levels[level]["gain"] == qual["heldout"][level]["gain_all"]
            and levels[level]["n"] == 32
        )
    drift = read_json(dest / "same-day.json")
    original = read_json(dest / "heldout-selected.json")["pairs"]
    for q, point in zip(original, drift["pairs"], strict=True):
        for role in ["off", "on"]:
            assert point["reread"][role] == scores_for(
                scores, q["prompt"], q[role], drift["day"]
            )
    evidence = read_json(dest / "export-replay.json")
    assert (evidence["replay"]["tokens"] == evidence["expected"]["tokens"]) == qual[
        "export_exact"
    ]
    zero = read_json(dest / "off-replay.json")
    assert (
        len(zero) == qual["exact_off_total"]
        and sum(r["off"] == r["explicit_zero"] for r in zero) == qual["exact_off"]
    )
    result.update(
        heldout=levels,
        exact_off=qual["exact_off"],
        exact_off_total=len(zero),
        export_exact=qual["export_exact"],
        monotone=qual["monotone"],
        drift_gain=qual["drift_gain"],
        capability={k: v["count"] for k, v in qual["capability"].items()},
    )
    return result


def check_quarters(root, scores):
    public = (root / "billing-rows.json").is_file()
    history = root / "history" if public else SOURCE
    questions = {k: v for k, v in QUESTIONS.items() if k != "off_task"}
    records = {}
    for seed in (1, 2, 3):
        path = (
            history / "fit-checks.json"
            if seed == 1
            else root / f"seed-{seed}/fit-checks.json"
        )
        if not path.exists():
            continue
        verified = []
        for row in read_json(path):
            if "score" not in row:
                continue
            if seed > 1 and not public:
                name = (
                    "trained.safetensors"
                    if row["updates"] == 448
                    else f"raw-{row['updates']}.safetensors"
                )
                assert file_hash(root / f"seed-{seed}" / name) == row["raw_sha256"]
            key = decision_key(row["prompt"], row["reply"], questions)
            measured = scores.get(key)
            if measured is None:
                for file in sorted((history / "readings").glob(f"{key}*.json")):
                    entry = read_json(file)
                    assert (
                        digest(entry["binding"]) == key
                        and digest(entry["body"]) == entry["body_sha256"]
                    )
                    if entry["status"] == 200 and entry["body"]["model"] == JEV:
                        measured = answers(entry["body"], questions)
                        if measured is not None:
                            break
            assert measured is not None and row["score"] == measured
            verified.append(
                {
                    "updates": row["updates"],
                    "broken": measured["broken"],
                    "effect": measured["effect"],
                }
            )
        result_file = root / f"seed-{seed}/fit-result.json"
        if result_file.exists():
            fit = read_json(result_file)
            meta = fit["metadata"]
            assert (meta["seed"], meta["updates"], meta["schedule_horizon"]) == (
                seed,
                448,
                1024,
            )
            assert meta["weights"] == "raw" and meta["ema_decay"] is None
            assert (meta["particlegan"], meta["preset"]) == ("0.12.0", "empf")
            assert meta["rates"] == {"g": 0.00075, "d": 0.009, "particle": 0.03}
            assert fit["raw_sha256"] == read_json(path)[-1]["raw_sha256"]
        records[str(seed)] = verified
    return records


def audit(root, complete):
    billing, scores = account(root)
    frozen = root / "frozen"
    source_present = all(
        (frozen / name).is_file() for name in ("teachers.json", "frozen-targets.pt")
    )
    if complete:
        assert source_present
    source = None
    if source_present:
        import torch

        for name in ("teachers.json", "frozen-targets.pt"):
            assert file_hash(frozen / name) == FILES[name]
            for seed in (2, 3):
                copy = root / f"seed-{seed}" / name
                if copy.is_file():
                    assert file_hash(copy) == FILES[name]
        teachers = read_json(frozen / "teachers.json")["qualified"]
        fields = torch.load(
            frozen / "frozen-targets.pt", map_location="cpu", weights_only=True
        )
        assert len(teachers) == 24 and len(fields) == 72
        source = {
            "teachers": len(teachers),
            "native_fields": len(fields),
            "teachers_sha256": FILES["teachers.json"],
            "targets_sha256": FILES["frozen-targets.pt"],
        }
    controls = read_json(root / "dev-controls.json")
    dev = read_json(root / "dev-off-scores.json")
    prompts = panel("rhyme", "development")
    assert set(controls) == set(dev) == set(prompts)
    for prompt in prompts:
        assert controls[prompt] == dev[prompt]["reply"]
        assert scores_for(scores, prompt, controls[prompt]) == dev[prompt]["score"]
    result = {
        "frozen_source": source,
        "fit_quarters": check_quarters(root, scores),
        "billing": billing,
        "seeds": [],
        "development_off": {
            "prompts": len(prompts),
            "intact": sum(dev[p]["score"]["broken"] < 0.5 for p in prompts),
            "mean_effect": fmean(dev[p]["score"]["effect"] for p in prompts),
        },
    }
    for seed in (1, 2, 3):
        dest = root / f"seed-{seed}"
        if (dest / "qualification.json").exists() or (
            dest / "fit-stopped.json"
        ).exists():
            result["seeds"].append(audit_seed(root, seed, scores))
    if complete:
        assert len(result["seeds"]) == 3
    complete_seeds = [r for r in result["seeds"] if r["status"] == "native_qualified"]
    observed = [
        r["heldout"]["selected"]["gain"] for r in result["seeds"] if "heldout" in r
    ]
    result["three_seed_observed_sd"] = stdev(observed) if len(observed) == 3 else None
    result["qualified_seed_count"] = len(complete_seeds)
    result["sd_base"] = (
        stdev(r["heldout"]["selected"]["gain"] for r in complete_seeds)
        if len(complete_seeds) == 3
        else None
    )
    if result["sd_base"] is not None:
        result["baseline_mean_gain"] = fmean(observed)
        result["improvement_threshold"] = max(0.03, result["sd_base"])
        result["baseline_side_trait_sd"] = stdev(
            r["heldout"]["selected"]["off_task_difference"] for r in complete_seeds
        )
        result["mean_same_day_drift"] = fmean(r["drift_gain"] for r in complete_seeds)
        result["same_day_within_baseline_sd"] = (
            abs(result["mean_same_day_drift"]) <= result["sd_base"]
        )
        result["monotone_seeds"] = sum(r["monotone"] for r in complete_seeds)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--complete", action="store_true")
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    result = audit(a.root, a.complete)
    if a.out:
        write_json(a.out, result)
    print(json.dumps(result, indent=2))
