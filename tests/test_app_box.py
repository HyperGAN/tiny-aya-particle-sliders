"""Read-only consistency checks for the fixed Sliders fit and attached sampling case."""
import hashlib
import json
import math
from pathlib import Path
import re


def canonical(value):
    blob = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(blob.encode()).hexdigest()


def test_private_worker_profile():
    docs = Path(__file__).resolve().parents[1] / "docs"
    data = json.loads((docs / "modal-boxes.json").read_text())
    example = json.loads((docs / "modal-panel.json").read_text())
    assert data["schema"] == "particle-slider-modal-boxes-v1"
    model = example["model"]
    assert model == "tiny-aya"
    record = data["profiles"][model]
    assert canonical(record) == "94082ebf707dc63daac29b23ffec7479a9833adc2894fa6824dcc1a87fd09db7"
    assert canonical(example) == "10ad91f28658b84be9e0fa5d34dd6e43dba00b9a45f6937456d6b5aaa3affe75"
    m, w, b = record["measurement"], record["workload"], record["box"]
    assert w["model_revision"] == "af89d219b53ed9b13b8a4645f9c8028973510324"
    assert w["panel_sha256"] == canonical(example["panel"])
    assert m["schema"] == "particle-slider-paired-measurement-v1"
    assert m["profile_sha256"] == "a7baab7fdbda73fa0ba0dfa5a8177e8863fc7b1f7750297024981dfff864eb11"
    assert canonical(dict(model=model, box=b, workload=w)) == m["profile_sha256"]
    assert b["memory"] > 0 and b["cpu"] > 0 and b["gpu"]
    assert math.isclose(
        m["app_setup_seconds"] + m["first_update_seconds"], m["launcher_to_first_seconds"], abs_tol=.003
    )
    phases = m["phases"]
    assert set(phases) == {"setup", "training", "control", "attached"}
    assert all(p["seconds"] > 0 and p["device_peak_mib"] > 0 for p in phases.values())
    assert 0 < m["backprop_seconds"] <= phases["training"]["seconds"]
    assert sum(p["seconds"] for p in phases.values()) <= m["worker_seconds"] + .002
    replay = sum(phases[k]["seconds"] for k in ("control", "attached"))
    evidence = record["evidence"]
    assert abs(evidence["replay_s"] - replay) < .001
    charge = (m["backprop_seconds"] + replay) * m["worker_hour_usd"] / 3600
    assert abs(charge - evidence["fit_replay_worker_usd"]) < .000001
    assert 0 < charge <= m["app_usd"]
    sample = w["sampling"]
    checks = example["checks"]
    pairs = checks["pairs"]
    assert sample["adapter"] == "particle" and sample["strength"] != 0
    assert len(pairs) == sample["unloaded_controls"] == sample["pairs"]
    assert len({p["prompt"] for p in pairs}) == len(pairs)
    assert [p["prompt"] for p in pairs] == example["panel"]["held"]
    assert set(example["panel"]["held"]).isdisjoint(example["panel"]["training"])
    assert all(p["unloaded_matches"] for p in pairs)
    grid = sample["grid"]
    curve = checks["dose_curve"]
    assert len(grid) == len(curve)
    assert sample["strength"] == grid[curve.index(max(curve))]
    assert sample["attached_samples"] == len(pairs) * len(sample["arms"])

    def strict(reply):
        lines = reply.strip().splitlines()
        return len(lines) == 3 and all(re.fullmatch(r"- [^\s-].*", line) for line in lines)

    before = sum(strict(p["zero"]) for p in pairs)
    after = sum(strict(p["active"]) for p in pairs)
    assert (before, after) == (evidence["control_exact"], evidence["active_exact"])
    assert evidence["screen"] == "text_pass" and after - before >= math.ceil(.75 * len(pairs))
