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
    assert canonical(record) == "de629cae3333bfab0fc5107f58813369dfd15b133010b49eef3039a837e52028"
    assert canonical(example) == "a29e4d06dfd73ab2b00334968c0f9713a53071b7f68d603982fab10a1867e852"
    m, w, b = record["measurement"], record["workload"], record["box"]
    assert w["model_revision"] == "af89d219b53ed9b13b8a4645f9c8028973510324"
    assert w["panel_sha256"] == canonical(example["panel"])
    assert m["schema"] == "particle-slider-paired-measurement-v1"
    assert m["profile_sha256"] == "c0dba5c410cb0baf47fb435eb623a6a2f0eced80f0b7836477eb4c488dfc1fbb"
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


def test_completed_box_comparisons():
    docs = Path(__file__).resolve().parents[1] / "docs"
    data = json.loads((docs / "modal-hosts.json").read_text())
    assert canonical(data) == "6253cccb060d242096508760a2c4c5cbd4b7b1be2a0f45c0526d14b56e219858"
    assert data["model"] == "tiny-aya"
    ref = json.loads((docs / "modal-boxes.json").read_text())["profiles"][data["model"]]
    results = data["observations"]
    assert len(results) == len({r["trial"] for r in results}) == 6
    for r in results:
        assert r["box"]["gpu"] in {"A10", "L4", "T4"}
        assert r["updates"] == 64 and r["controls"] == 0 and r["active"] == r["pairs"] == 6
        assert 0 < r["first_s"] <= r["first_with_setup_s"]
        assert r["fit_s"] + r["replay_s"] <= r["worker_s"]
        for phase in ("fit", "replay"):
            assert math.isclose(r[phase + "_s"] * r["worker_hour_usd"] / 3600,
                                r[phase + "_usd"], abs_tol=1e-8)
        assert 0 < r["fit_usd"] + r["replay_usd"] <= r["app_usd"]
    chosen, = (r for r in results if r["trial"] == data["reference"])
    assert chosen["box"] == ref["box"] == {"gpu": "A10", "cpu": 1, "memory": 2304}
    assert chosen["trial"] == ref["evidence"]["trial"]
    for field in ("app_usd", "adapter_sha256"):
        assert chosen[field] == ref["measurement"][field]
    same = [r for r in results if r["panel_sha256"] == ref["workload"]["panel_sha256"]
            and r["box"]["gpu"] == "A10" and r["box"]["memory"] == 2304]
    assert {r["box"]["cpu"] for r in same} == {0.5, 1, 2}
    assert min(same, key=lambda r: r["app_usd"]) == min(same, key=lambda r: r["first_s"]) == chosen
    assert len({r["panel_sha256"] for r in results if r["box"] == chosen["box"]}) == 2
