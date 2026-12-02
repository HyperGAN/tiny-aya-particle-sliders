"""Independently calibrate each frozen RAW using the registered 16 matched prompts."""

import argparse
import fcntl
import time
from pathlib import Path

from jev import Judge, utc
from native import (
    FILES,
    SNAPSHOT,
    SOURCE,
    file_hash,
    panel,
    read_json,
    source,
    text_host,
    write_json,
)
from particle_sliders.scalar_search import search_constant, verify_search
from particle_sliders_vibe import digest
from particle_sliders_vibe.text_workflow import compare

PROFILES = ("constant", "early", "late")


class LeaseSlice(Exception):
    """A slice ended at a durable case boundary; release the GPU and requeue."""


class ProbeLimit(Exception):
    """Requested more than the preregistered 24 probes for one schedule."""


def prepare(root, seed):
    report = source(root)
    dest = root / f"seed-{seed}"
    dest.mkdir(exist_ok=True)
    if seed == 1:
        raw, expected = SOURCE / "trained.safetensors", FILES["trained.safetensors"]
        checks = read_json(SOURCE / "fit-checks.json")
        judge = Judge(root, SOURCE / "readings")
        for row in checks:
            values = judge.measure(
                row["prompt"], row["reply"], phase="seed-1/historical-fit", fit=True
            )
            if values != row["score"] or values["broken"] >= 0.5:
                raise ValueError("Historical quarter check failed verification")
        if [row["updates"] for row in checks] != [112, 224, 336, 448]:
            raise ValueError("Incomplete historical fit")
    else:
        raw = dest / "trained.safetensors"
        expected = read_json(dest / "fit-result.json")["raw_sha256"]
    if file_hash(raw) != expected:
        raise ValueError("Frozen RAW digest changed")
    path = dest / "training-selection.json"
    selection = {
        "seed": seed,
        "raw_sha256": expected,
        "updates": 448,
        "frozen_targets": FILES["frozen-targets.pt"],
        "teachers": FILES["teachers.json"],
        "identity": report["identity"],
    }
    with (dest / "training-selection.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if path.exists():
            if read_json(path) != selection:
                raise ValueError("Frozen training selection changed")
        else:
            write_json(path, selection)
    return dest, raw, selection


class CaseCache:
    """Only exact raw, position-scheduled strength, prompt and host identity can hit."""

    def __init__(self, host, dest, selection, deadline):
        self.host, self.dest, self.selection, self.deadline = (
            host,
            dest,
            selection,
            deadline,
        )

    def reply(self, prompt, *, strengths, profiles):
        if time.monotonic() >= self.deadline:
            raise LeaseSlice()
        key = {
            "selection": self.selection,
            "prompt": prompt,
            "strengths": strengths,
            "profiles": profiles,
            "decode": "stock-greedy-96",
        }
        path = self.dest / "generations" / (digest(key) + ".json")
        if path.exists():
            row = read_json(path)
            if row["key"] != key or row["reply_sha256"] != digest(row["reply"]):
                raise ValueError("Corrupt native reply cache")
            return row["reply"]
        reply = self.host.reply(prompt, strengths=strengths, profiles=profiles)
        write_json(path, {"key": key, "reply": reply, "reply_sha256": digest(reply)})
        return reply


class PhaseJudge:
    def __init__(self, judge, phase):
        self.judge, self.phase = judge, phase

    def measure(self, prompt, reply):
        return self.judge.measure(prompt, reply, phase=self.phase)


def calibrate(root, seed, profile, minutes):
    dest, raw, selection = prepare(root, seed)
    directory = dest / profile
    directory.mkdir(exist_ok=True)
    with (directory / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (directory / "result.json").exists():
            return
        judge = PhaseJudge(
            Judge(root, SOURCE / "readings"), f"seed-{seed}/development/{profile}"
        )
        controls = read_json(root / "dev-off-scores.json")
        prompts = panel("rhyme", "development")
        off = [(controls[p]["reply"], controls[p]["score"]) for p in prompts]
        if any(score["broken"] >= 0.5 for _, score in off):
            raise ValueError(
                "Broken development OFF control; resolve the registered reserve first"
            )
        start = time.monotonic()
        with text_host("tiny-aya", SNAPSHOT) as host:
            meta = host.load_adapter("training", raw)
            if (
                meta["seed"] != seed
                or meta["updates"] != 448
                or meta["identity"] != selection["identity"]
            ):
                raise ValueError("Development RAW differs from frozen selection")
            cache = CaseCache(host, dest, selection, start + minutes * 60)
            visited = []

            def score(alpha):
                if len(visited) >= 24:
                    raise ProbeLimit()
                path = directory / f"probe-{alpha.hex()}.json"
                if path.exists():
                    row = read_json(path)
                    if (
                        row["alpha"] != alpha
                        or row["schedule"] != profile
                        or [p["prompt"] for p in row["pairs"]] != prompts
                    ):
                        raise ValueError(
                            "Stored development probe differs from registration"
                        )
                else:
                    row = compare(cache, judge, prompts, off, alpha, profile)
                    write_json(path, row)
                visited.append([alpha, row["gain"]])
                return row["gain"]

            try:
                trace = list(search_constant(score).items())
            except ProbeLimit:
                write_json(
                    directory / "result.json",
                    {"status": "incomplete_probe_limit", "trace": visited},
                )
                return
            valid = [(a, v) for a, v in trace if v is not None]
            winner = (
                max(valid, key=lambda entry: (entry[1], -entry[0])) if valid else None
            )
            if winner is not None:
                verify_search(trace, winner[0])
            write_json(
                directory / "result.json",
                {"status": "complete", "trace": trace, "best": winner},
            )


def freeze(root, seed):
    dest = root / f"seed-{seed}"
    selection = read_json(dest / "training-selection.json")
    records = {p: read_json(dest / p / "result.json") for p in PROFILES}
    eligible = [
        (p, row["best"])
        for p, row in records.items()
        if row.get("best") and row["best"][1] > 0
    ]
    pick = None
    if all(row["status"] == "complete" for row in records.values()) and eligible:
        profile, (alpha, gain) = max(eligible, key=lambda x: (x[1][1], -x[1][0]))
        pick = {"schedule": profile, "alpha": alpha, "dev_gain": gain}
    record = {
        "selection": selection,
        "profiles": records,
        "winner": pick,
        "development": panel("rhyme", "development"),
        "heldout": panel("rhyme", "heldout"),
    }
    path = dest / "confirmation-selection.json"
    with (dest / "confirmation-selection.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if path.exists():
            saved = read_json(path)
            if {k: v for k, v in saved.items() if k != "frozen_utc"} != record:
                raise RuntimeError(
                    "Refusing to change the reserved held-out comparison"
                )
            return saved
        record["frozen_utc"] = utc()
        write_json(path, record)
        return record


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("seed", type=int, choices=[1, 2, 3])
    parser.add_argument("profile", choices=PROFILES)
    parser.add_argument("--minutes", type=float, default=98)
    args = parser.parse_args()
    try:
        calibrate(args.root, args.seed, args.profile, args.minutes)
    except LeaseSlice:
        raise SystemExit(75)
