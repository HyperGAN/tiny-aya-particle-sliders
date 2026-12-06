"""RAW training and loading on a reduced native decoder with grouped-query attention."""
import torch

from particle_sliders.anima_v2 import PROFILE, geometry
from particle_sliders.backends import PreparedResponse, ResponseRow
from particle_sliders_vibe.text_model import TextModel, fit


def make_host():
    decoder = dict(
        hidden_size=32, intermediate_size=64, num_hidden_layers=2, vocab_size=64,
        num_attention_heads=4, num_key_value_heads=2, head_dim=8,
        bos_token_id=1, eos_token_id=2, layer_types=["sliding_attention", "full_attention"],
    )
    from transformers import Cohere2Config, Cohere2ForCausalLM

    model = Cohere2ForCausalLM(Cohere2Config(**decoder))
    return TextModel(model, None, model.model, {"model": "tiny-aya", "revision": "cpu-fixture"})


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
    meta = fit(host, rows, raw, steps=2)
    assert meta["formulation"] == PROFILE
    assert meta["geometry"] == geometry()
    assert len(meta["targets"]) == len(host.tower.layers) * 4
    assert meta["weights"] == "raw" and meta["ema_decay"] is None
    assert meta["updates"] == 2
    with torch.no_grad(), host.mixer.scales({"training": 1.}):
        fitted = host.response(rows[0].row.neutral)
    assert (fitted - rows[0].neutral).abs().max() > 0
    host.mixer.close()
    host.load_adapter("restored", raw)
    with torch.no_grad(), host.mixer.scales({"restored": 1.}):
        assert torch.equal(host.response(rows[0].row.neutral), fitted)
    with torch.no_grad(), host.mixer.scales({}):
        assert torch.equal(host.response(rows[0].row.neutral), rows[0].neutral)
