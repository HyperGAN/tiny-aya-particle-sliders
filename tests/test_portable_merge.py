import hashlib
import inspect
import json

import pytest
import torch
from safetensors.torch import save_file

pytest.importorskip("particle_slider_merging")

from evidence_dial import portable_merge
from evidence_dial.portable import FORMAT, MODEL, REVISION, Portable
from particle_sliders.reference import RoutedMLP
from particle_sliders.routed_projection import TinyParticleProjection
from particle_slider_merging.task import merge
from particle_slider_merging.union import file_hash, open_union


def fixture_source(root, name, value):
    directory = root / name
    directory.mkdir()
    data = directory / portable_merge.WEIGHTS
    save_file({"particles": torch.tensor([value], dtype=torch.float32)}, str(data))
    config = {
        "format": FORMAT, "base_model": MODEL, "base_revision": REVISION, "weights_kind": "raw",
        "ema_decay": None, "rank": 8, "alpha": 8, "bank_shape": [128, 4],
        "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj"], "native_hidden_width": 2048,
        "projection_source_sha256": file_hash(inspect.getsourcefile(TinyParticleProjection)),
        "router_source_sha256": file_hash(inspect.getsourcefile(RoutedMLP)), "weights_sha256": file_hash(data),
        "keys": ["particles"], "tensor_schema": {"particles": {"shape": [1], "dtype": "float32"}},
    }
    (directory / portable_merge.SIDECAR).write_text(json.dumps(config))
    return data, config


def test_portable_merge_retains_signed_sources_and_mandatory_sidecars(tmp_path, monkeypatch):
    a, config = fixture_source(tmp_path, "original", 1)
    b, _ = fixture_source(tmp_path, "curated", 2)
    schema = json.dumps(config["tensor_schema"], sort_keys=True, separators=(",", ":"))
    monkeypatch.setattr(portable_merge, "SCHEMA_SHA256", hashlib.sha256(schema.encode()).hexdigest())
    first = tmp_path / "pair.safetensors"
    merge(portable_merge.MODEL_ID, [(a, 1.), (b, -.5)], first, provider=portable_merge.merge)
    nested = tmp_path / "nested.safetensors"
    merge(portable_merge.MODEL_ID, [(first, -2.), (b, .25)], nested, provider=portable_merge.merge)
    a.unlink()
    b.unlink()
    with open_union(nested, model=portable_merge.MODEL_ID) as leaves:
        assert [weight for _, weight in leaves] == [-2., 1., .25]
        for path, _ in leaves:
            assert json.loads((path.parent / portable_merge.SIDECAR).read_text())["weights_sha256"] == file_hash(path)


def test_portable_merge_rejects_failed_candidates_and_unknown_geometry(tmp_path):
    path, _ = fixture_source(tmp_path, "failed", 1.)
    target = tmp_path / "out.safetensors"
    with pytest.raises(ValueError, match="geometry"):
        merge(portable_merge.MODEL_ID, [(path, 1.), (path, .5)], target, provider=portable_merge.merge)
    (path.parent / "candidate-failed.json").write_text("{}")
    with pytest.raises(ValueError, match="failed candidate"):
        merge(portable_merge.MODEL_ID, [(path, 1.), (path, .5)], target, provider=portable_merge.merge)
    assert not target.exists()


def test_portable_reader_accepts_shared_core_render_options(monkeypatch):
    record = {}
    def open_portable(path, *, device):
        record.update(path=path, device=device)
        return object()
    monkeypatch.setattr(portable_merge, "Portable", open_portable)
    portable_merge.open_inference("sample.safetensors", options={"device": "cpu"},
                                  operation="render", strength=-1., references=False,
                                  output_type="text", native_request={"context": "c", "question": "q"})
    assert record == {"path": "sample.safetensors", "device": "cpu"}
    with pytest.raises(ValueError, match="text rendering"):
        portable_merge.open_inference("sample.safetensors", operation="response")


def test_original_single_file_opens_in_the_same_reader(tmp_path, monkeypatch):
    path = tmp_path / "particle_adapter.safetensors"
    save_file({"particles": torch.ones(1)}, str(path), metadata={"format": FORMAT})
    opened = []
    monkeypatch.setattr(Portable, "_load", lambda self, sources, device: opened.append((sources, device)))
    Portable(path, device="cpu")
    assert opened == [([(path, 1.)], "cpu")]
