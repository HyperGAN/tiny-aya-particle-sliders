from contextlib import contextmanager
from types import SimpleNamespace

import pytest

pytest.importorskip("particle_slider_merging")

from evidence_dial import behavior_inference_v5 as inference
from evidence_dial.merge import behavior


def test_behavior_merge_keeps_asset_identity_and_closes_the_session(tmp_path, monkeypatch):
    artifact = tmp_path / "weighted.safetensors"
    artifact.write_bytes(b"test owned session")
    digest = inference._sha256(artifact)
    resource = SimpleNamespace(check=lambda: None)
    native = SimpleNamespace(response=object().__str__)
    closed = []

    @contextmanager
    def open_session(path, *, operation):
        assert path == artifact and operation == "response"
        try:
            yield SimpleNamespace(binding=native, capabilities=None, manifest={"sha256": digest})
        finally:
            closed.append(True)

    monkeypatch.setattr(behavior, "open_inference", open_session)
    monkeypatch.setattr(inference, "tokenizer", lambda: object())
    with pytest.raises(ValueError, match="SHA-256"):
        with inference.open_behavior_inference(artifact, resource=resource, expected_sha256="bad"):
            pass
    assert not closed
    with inference.open_behavior_inference(artifact, resource=resource, expected_sha256=digest) as owner:
        assert owner.artifact_sha256 == digest
        assert not owner._closed
    assert owner._closed and closed == [True]
