"""Cost enforcement and development-only selection contracts, with a fake transport."""

import io
import json
from types import SimpleNamespace

import calibrate
import jev
import pytest


def judge(tmp_path, monkeypatch, reader):
    monkeypatch.setenv("NANOGPT_API_KEY", "test-fixture")
    monkeypatch.setattr(jev, "check_tariff", lambda _: None)
    monkeypatch.setattr(jev, "build_opener", lambda *args: SimpleNamespace(open=reader))
    return jev.Judge(tmp_path, tmp_path / "history")


def valid(req, timeout):
    data = json.loads(req.data)
    assert (
        req.full_url == jev.ENDPOINT
        and data["model"] == jev.JEV
        and data["include_usage"]
    )
    body = {
        "model": jev.JEV,
        "usage": {"input_tokens": 200, "cost": 0.0000084},
        "answers": {
            "effect": {"type": "score", "score": 2},
            "broken": {"type": "noul", "noul": 0.01},
            "off_task": {"type": "noul", "noul": 0.1},
        },
    }
    stream = io.BytesIO(json.dumps(body).encode())
    stream.status = 200
    return stream


def test_cache_budget_and_reread(tmp_path, monkeypatch):
    calls = []

    def tracked(req, timeout):
        calls.append(req.full_url)
        return valid(req, timeout)

    instance = judge(tmp_path, monkeypatch, tracked)

    def measure(prompt, **kwargs):
        return instance.measure(prompt, {"text": "test answer"}, phase="test", **kwargs)

    assert measure("a") == measure("a")
    assert len(calls) == 1
    assert measure("a", reread="2026-12-02") == measure("a", reread="2026-12-02")
    assert len(calls) == 2
    with monkeypatch.context() as patch:
        patch.setattr(jev, "MAX_ATTEMPTS", 2)
        with pytest.raises(RuntimeError, match="cap"):
            measure("b")
    with monkeypatch.context() as patch:
        patch.setattr(jev, "MAX_NANODOLLARS", 100000)
        with pytest.raises(RuntimeError, match="cap"):
            measure("b")
    with pytest.raises(RuntimeError, match="4096"):
        measure("x" * 5000)
    assert len(calls) == 2
    with jev.connect(tmp_path) as db:
        assert db.execute("select count(*),sum(known) from attempts").fetchone() == (
            2,
            16800,
        )


def test_ambiguous_failure_keeps_funds_and_deduplicates(tmp_path, monkeypatch):
    calls = []

    def timeout(*args, **kwargs):
        calls.append(1)
        raise TimeoutError("simulated lost response")

    instance = judge(tmp_path, monkeypatch, timeout)
    for q in ("a", "a", "b"):
        with pytest.raises(RuntimeError):
            instance.measure(q, {"text": "test answer"}, phase="test")
    assert len(calls) == 1
    with jev.connect(tmp_path) as db:
        assert db.execute(
            "select count(*),sum(coalesce(known,reserved)),max(status) from attempts"
        ).fetchone() == (1, 96000 * jev.RATE, "halt")
    receipt = jev.read_json(tmp_path / "attempts/0001.json")
    assert "TimeoutError" in receipt["error"]


@pytest.mark.parametrize("limited", [True, False])
def test_no_holdout_before_complete_search(tmp_path, limited):
    root = tmp_path / "seed-1"
    jev.write_json(root / "training-selection.json", {"seed": 1})
    for profile in calibrate.PROFILES:
        data = {"trace": [[1.0, 0.2]], "best": [1.0, 0.2], "status": "complete"}
        if limited and profile == "late":
            data = {"trace": [[1.0, 0.9]], "status": "incomplete_probe_limit"}
        jev.write_json(root / profile / "result.json", data)
    saved = calibrate.freeze(tmp_path, 1)
    assert bool(saved["winner"]) != limited
    assert saved == calibrate.freeze(tmp_path, 1)
    jev.write_json(
        root / "constant/result.json",
        {"trace": [[2.0, 0.99]], "best": [2.0, 0.99], "status": "complete"},
    )
    with pytest.raises(RuntimeError, match="change"):
        calibrate.freeze(tmp_path, 1)


def test_concurrent_native_off_reuses_one_generation(tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier
    from time import sleep

    from confirm import saved

    both = Barrier(2)
    calls = []
    reply = {"text": "native fixture", "tokens": [2, 3]}

    def generate():
        calls.append(1)
        sleep(0.03)
        return reply

    def read(_):
        both.wait(timeout=3)
        return saved(tmp_path / "off" / "row.json", {"prompt": "fixed"}, generate)

    with ThreadPoolExecutor(max_workers=2) as pool:
        assert list(pool.map(read, (1, 2))) == [reply, reply]
    assert len(calls) == 1
