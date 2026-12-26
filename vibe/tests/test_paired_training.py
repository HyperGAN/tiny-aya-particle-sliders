"""RAW training and loading on a reduced native decoder with grouped-query attention."""
from importlib.metadata import version
import json

import torch
from safetensors.torch import save_file

import pytest
from particle_sliders.anima_v2 import PROFILE as CYCLE28_PROFILE
from particle_sliders.backends import PreparedResponse, ResponseRow
from particle_sliders.export_v2 import EXPORT_V2, verify_receipt
from particle_sliders.joint2 import PROFILE, SharedNetBranch
from particle_sliders_vibe.text_model import PROFILE_FORMATS, TextModel, fit, geometry


def make_host():
    decoder = dict(
        hidden_size=32, intermediate_size=64, num_hidden_layers=2, vocab_size=64,
        num_attention_heads=4, num_key_value_heads=2, head_dim=8,
        bos_token_id=1, eos_token_id=2, layer_types=["sliding_attention", "full_attention"],
    )
    from transformers import Cohere2Config, Cohere2ForCausalLM

    model = Cohere2ForCausalLM(Cohere2Config(**decoder))
    return TextModel(model, None, model.model, {"model": "tiny-aya", "revision": "cpu-fixture"})



@pytest.mark.parametrize("formulation, releases", [(CYCLE28_PROFILE, ("0.16.2", "0.17.0", "0.18.0", "0.18.1", "0.19.0", "0.19.1", "0.20.0", "0.20.1")), (PROFILE, ("0.17.0", "0.18.0", "0.18.1", "0.19.0", "0.19.1", "0.20.0", "0.20.1"))])
def test_published_raw_geometry_loads_without_a_fit(tmp_path, formulation, releases):
    assert version("particlegan") == "0.20.1"
    host = make_host()
    tokens = torch.tensor([[3, 4, 5]])
    with torch.no_grad():
        baseline = host.response(tokens)
        source = host.new_adapter("source", formulation=formulation)
        for branch in source.branches:
            branch.up.weight.fill_(0.05)
        with host.mixer.scales({"source": 1.0}):
            expected = host.response(tokens)
        assert not torch.equal(expected, baseline)
        state = source.state_dict()
        host.mixer.close()

        raw = tmp_path / "slider.safetensors"
        meta = dict(format=PROFILE_FORMATS[formulation], formulation=formulation,
                    identity=host.identity, targets=source.names, weights="raw", ema_decay=None)
        for release in releases:
            save_file(state, raw, metadata={"text_vibe": json.dumps(dict(meta, particlegan=release, geometry=geometry(formulation, pg_version=release)))})
            host.load_adapter("restored", raw)
            with host.mixer.scales({"restored": 1.0}):
                torch.testing.assert_close(host.response(tokens), expected, rtol=0, atol=0)
            with host.mixer.scales({"restored": 0.0}):
                torch.testing.assert_close(host.response(tokens), baseline, rtol=0, atol=0)
            host.mixer.close()


def test_fresh_native_response_and_raw_replay(tmp_path):
    torch.manual_seed(11)
    host = make_host()
    rows = []
    with torch.no_grad():
        for prompt in ([3, 4, 5], [8, 3, 9]):
            neutral, positive = torch.tensor([prompt]), torch.tensor([[11, *prompt]])
            row = ResponseRow(neutral=neutral, positive=positive, negative=None, latent=None)
            rows.append(PreparedResponse(row, host.response(positive), host.response(neutral)))

    raw = tmp_path / "trained.safetensors"
    # The final callback observes the delivered projection weights. fit()
    # restores the live game when it returns.
    observed = {}

    @torch.no_grad()
    def sample(step):
        observed[step] = host.response(rows[0].row.neutral).clone()

    meta = fit(host, rows, raw, steps=2, check_output=sample)
    assert meta["export_policy"] == verify_receipt(raw)["policy"] == EXPORT_V2
    assert not (tmp_path / "raw-1.safetensors.export-v2.json").exists()
    assert meta["formulation"] == PROFILE == "particle-joint2-r16-v1"
    assert meta["geometry"] == geometry(PROFILE)
    adapter = host.mixer.adapters["training"]
    assert all(isinstance(branch, SharedNetBranch) for branch in adapter.branches)
    assert {id(branch.net) for branch in adapter.branches} == {id(adapter.net)}
    assert len(meta["targets"]) == len(host.tower.layers) * 4
    assert meta["weights"] == "raw" and meta["ema_decay"] is None
    assert meta["updates"] == 2
    fitted = observed[2]
    assert (fitted - rows[0].neutral).abs().max() > 0
    host.mixer.close()
    host.load_adapter("restored", raw)
    with torch.no_grad(), host.mixer.scales({"restored": 1.}):
        assert torch.equal(host.response(rows[0].row.neutral), fitted)
    with torch.no_grad(), host.mixer.scales({}):
        assert torch.equal(host.response(rows[0].row.neutral), rows[0].neutral)
