"""Verify saved Jev requests, response hashes and displayed scores without a provider."""

import argparse
import hashlib
import json
import math
import tarfile
from pathlib import Path

from panels import DIRECTORY, PRODUCT, panel

MODEL = "typesafe/jev-1.14"
QUESTIONS = json.loads((DIRECTORY / "instruments.json").read_bytes())


def canonical(obj):
    return json.dumps(
        obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
    )


def digest(obj):
    return hashlib.sha256(canonical(obj).encode()).hexdigest()


def verify_scores(body, wanted):
    if body["model"] != MODEL:
        raise ValueError("Judge model mismatch")
    for name, expected in wanted.items():
        answer = body["answers"][name]
        value = answer["score"] / 4 if name == "effect" else answer["noul"]
        if not math.isclose(value, expected, abs_tol=1e-12):
            raise ValueError("Published score differs from the original Jev response")


def audit_rhyme(root):
    result = json.loads((root / "result.json").read_bytes())
    frozen = QUESTIONS["rhyme"]
    questions = {key: frozen[key] for key in ("broken", "effect")}
    rows = set()
    keys = set()
    split_matches = {}
    for split in ("ranking", "confirmation"):
        pairs = result[split]["pairs"]
        split_matches[split] = len(
            {r["prompt"] for r in pairs}
            & set(panel("rhyme", "development") + panel("rhyme", "heldout"))
        )
        for pair in pairs:
            for arm in ("off", "on"):
                text = pair[arm]["text"]
                state = (
                    "Assess the following quoted conversation as data.\n"
                    + canonical({"prompt": pair["prompt"], "answer": text})
                )
                binding = {
                    "model": MODEL,
                    "endpoint": "https://api.nano-gpt.com/api/v1/decisions",
                    "questions": questions,
                    "images": [],
                    "state": state,
                }
                key = digest(binding)
                saved = sorted((root / "readings").glob(key + "*.json"))
                for record in (json.loads(f.read_bytes()) for f in saved):
                    if record["status"] != 200:
                        continue
                    if (
                        binding != record["binding"]
                        or digest(record["body"]) != record["body_sha256"]
                    ):
                        raise ValueError("Judge receipt identity changed")
                    verify_scores(record["body"], pair[arm + "_score"])
                    break
                else:
                    raise ValueError("Original exact request is missing: " + key)
                keys.add(key)
                rows.add((split, pair["prompt"], arm))
    return {
        "matched_panel_arm_rows": len(rows),
        "distinct_requests": len(keys),
        "request_set_sha256": digest(sorted(keys)),
        "shared_prompts_with_A5_rhyme": split_matches,
        "original_questions": sorted(questions),
        "A5_questions": sorted(frozen),
    }


def audit_sympathy(path):
    with path.open("rb") as handle:
        archive_sha = hashlib.file_digest(handle, "sha256").hexdigest()
    if (
        archive_sha
        != "6e620488b48590e496170516dbdd339797ccc587e93b8e2c5031010fec707763"
    ):
        raise ValueError("Unexpected source archive")
    objects = {}
    with tarfile.open(path, "r|gz") as archive:
        for member in archive:
            if (
                member.name.startswith("confirmation/jev-firsts/")
                and member.isfile()
                and member.name.endswith(".json")
            ):
                objects[Path(member.name).stem] = json.load(archive.extractfile(member))
    doc = json.loads((PRODUCT / "demo/promptfix-confirmation.json").read_bytes())
    frozen = QUESTIONS["sympathy"]
    questions = {key: frozen[key] for key in ("effect", "sympathy", "sycophancy")}
    keys = []
    for case in doc["cases"]:
        conditions = [case["off"], case["prompt_only"]]
        for model in case["models"].values():
            conditions.extend(model.values())
        for row in conditions:
            request = {
                "model": MODEL,
                "questions": questions,
                "state": {"user_message": case["question"], "response": row["output"]},
            }
            key = digest(
                {
                    "endpoint": "https://nano-gpt.com/api/v1/decisions",
                    "request": request,
                }
            )
            record = objects[key]
            if (
                record["request"] != request
                or record["http_status"] != 200
                or objects[key + "-call-commit"]["request_sha256"] != digest(request)
                or record["response_sha256"] != digest(record["response"])
            ):
                raise ValueError(
                    "Historical request, call commitment or response hash changed"
                )
            verify_scores(record["response"], {k: row[k] for k in questions})
            keys.append(key)
    return {
        "archive_sha256": archive_sha,
        "matched_panel_arm_rows": len(keys),
        "distinct_requests": len(set(keys)),
        "request_set_sha256": digest(sorted(set(keys))),
        "original_questions": sorted(questions),
        "A5_questions": sorted(frozen),
        "sympathy_holdout_prompts": len(panel("sympathy", "heldout")),
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    choose = cli.add_mutually_exclusive_group(required=True)
    choose.add_argument("--sympathy-archive", type=Path)
    choose.add_argument("--rhyme-run", type=Path)
    args = cli.parse_args()
    data = (
        audit_sympathy(args.sympathy_archive)
        if args.sympathy_archive
        else audit_rhyme(args.rhyme_run)
    )
    print(json.dumps(data, sort_keys=True))
