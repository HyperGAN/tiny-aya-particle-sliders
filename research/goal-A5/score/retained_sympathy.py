"""Recompute the released 64-question display from individual responses. No provider calls."""

import json
from hashlib import sha256
from statistics import fmean

from panels import PRODUCT, panel, validate_splits


def audit():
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
        "source": "demo/promptfix-confirmation.json",
        "source_sha256": sha256(data).hexdigest(),
        "questions": len(panel("sympathy", "heldout")),
        "selected": selected["strength"],
        "reported_raw_sha256": model["sha256"],
        "reported_recipe": model["description"],
        "scores_by_strength": scores,
        "training_seed_count": 1,
    }


if __name__ == "__main__":
    print(json.dumps(audit(), sort_keys=True))
