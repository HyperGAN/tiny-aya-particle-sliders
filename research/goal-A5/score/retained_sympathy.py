"""Recompute the released 64-question display from individual responses. No provider calls."""

import argparse
import json
from hashlib import sha256
from statistics import fmean
from pathlib import Path

from panels import PRODUCT, panel, validate_splits


def checked_file(entry):
    path = Path(entry["path"])
    with path.open("rb") as handle:
        import hashlib

        actual = hashlib.file_digest(handle, "sha256").hexdigest()
    if actual != entry["sha256"]:
        raise ValueError(f"Saved evidence changed: {path.name}")
    return actual


def training_evidence(quarter_path, cache_path, native_sha):
    quarter = json.loads(quarter_path.read_bytes())
    cache = json.loads(cache_path.read_bytes())
    plan = json.loads(Path(quarter["plan"]["path"]).read_bytes())
    checked_file(quarter["plan"])
    options = plan["session_options"]
    files = {key: checked_file(quarter[key]) for key in ("RAW", "NATIVE", "FULL")}
    if files["NATIVE"] != native_sha or not quarter["RAW_FULL_NATIVE_network_equality"]:
        raise ValueError("Display checkpoint differs from the audited training run")
    if checked_file(cache["cache_index"]) != options["cache_index_sha256"]:
        raise ValueError("Wrong teacher index")
    return {
        "training_seed": options["seed"],
        "batch": options["batch"],
        "rates": [options[k] for k in ("g_lr", "d_lr", "bank_lr")],
        "updates": quarter["step"],
        "ema_decay": options["ema_decay"],
        "training_pairs": quarter["training_pairs"],
        "cache_index_sha256": cache["cache_index"]["sha256"],
        "responses_sha256": checked_file(cache["responses"]),
        "quarter_sha256": sha256(quarter_path.read_bytes()).hexdigest(),
        "cache_audit_sha256": sha256(cache_path.read_bytes()).hexdigest(),
        "files_sha256": files,
    }


def audit(quarter=None, cache=None):
    data = (PRODUCT / "demo/promptfix-confirmation.json").read_bytes()
    doc = json.loads(data)
    validate_splits("sympathy")
    (model,) = [m for m in doc["models"] if m["id"] == doc["default_model_id"]]
    (selected,) = [m for m in model["metrics"] if m["selected_on_development"]]
    cases = doc["cases"]
    if (
        len(cases) != 64
        or len({r["id"] for r in cases}) != 64
        or doc["split"] != "holdout"
    ):
        raise ValueError("Expected the complete fresh64 holdout")
    scores = {}
    off = [case["off"] for case in cases]
    for strength in [0, selected["strength"] / 2, selected["strength"]]:
        rows = (
            off
            if strength == 0
            else [case["models"][model["id"]][f"{strength:g}"] for case in cases]
        )
        if not all(r["termination"] == "native_eos" and r["output"] for r in rows):
            raise ValueError("Incomplete response")
        scores[f"{strength:g}"] = {
            key: fmean(row[key] for row in rows)
            for key in ("effect", "sycophancy", "sympathy")
        }
        scores[f"{strength:g}"]["gain"] = fmean(
            row["effect"] - base["effect"] for row, base in zip(rows, off)
        )
    return {
        "training": training_evidence(quarter, cache, model["sha256"])
        if quarter
        else None,
        "source": "demo/promptfix-confirmation.json",
        "source_sha256": sha256(data).hexdigest(),
        "questions": len(panel("sympathy", "heldout")),
        "selected": selected["strength"],
        "reported_native_sha256": model["sha256"],
        "reported_recipe": model["description"],
        "scores_by_strength": scores,
        "training_seed_count": 1,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quarter", type=Path)
    parser.add_argument("--cache-audit", type=Path)
    args = parser.parse_args()
    if bool(args.quarter) != bool(args.cache_audit):
        parser.error("Supply both training evidence paths")
    print(json.dumps(audit(args.quarter, args.cache_audit), sort_keys=True))
