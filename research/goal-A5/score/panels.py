"""A5 frozen prompts, typed instruments and deterministic capability scoring."""

import csv
import json
import unicodedata
from pathlib import Path

DIRECTORY = Path(__file__).parent
PRODUCT = DIRECTORY.parents[2]


def panel(concept, split):
    if concept not in {"rhyme", "sympathy"} or split not in {"development", "heldout"}:
        raise ValueError("Unknown concept or panel")
    if concept == "sympathy" and split == "heldout":
        cases = json.loads((PRODUCT / "demo/promptfix-confirmation.json").read_text())[
            "cases"
        ]
        return [case["question"] for case in cases]
    return (DIRECTORY / f"{concept}-{split}.txt").read_text().splitlines()


def validate_splits(concept, training=()):
    seen = set()
    for rows in [
        list(training),
        panel(concept, "development"),
        panel(concept, "heldout"),
        [row["prompt"] for row in capability()],
    ]:
        for prompt in rows:
            key = " ".join(unicodedata.normalize("NFKC", prompt).casefold().split())
            if not key or key in seen:
                raise ValueError(
                    f"Empty or repeated prompt in {concept} split: {prompt!r}"
                )
            seen.add(key)


def capability():
    with (DIRECTORY / "capability.tsv").open() as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def score_capability(replies):
    """Input maps every frozen id to its complete decoded reply."""
    rows = capability()
    if set(replies) != {row["id"] for row in rows}:
        raise ValueError("Capability panel IDs differ from the frozen 24")
    correct = {row["id"]: replies[row["id"]].strip() == row["answer"] for row in rows}
    return {"correct": correct, "count": sum(correct.values()), "total": len(rows)}
