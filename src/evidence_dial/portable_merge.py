"""Verified portable grounding distributions, stored and replayed as one adapter."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import hashlib
import json
import math
import shutil

from .portable import Portable, load_adapter_values, read_adapter_config


MODEL_ID = "tiny-aya-portable"
SIDECAR = "particle_adapter.json"
WEIGHTS = "particle_adapter.safetensors"
# Ordered logical names, shapes and float32 dtypes for all 144 published v1
# Cohere2 projection branches and their shared particle bank.
SCHEMA_SHA256 = "8c16904c16f4f8da1b10844375c54c31ab5bf863d3d00b4e764cd123c168a76f"


def _cohort(config):
    identity = {name: config[name] for name in (
        "format", "base_model", "base_revision", "rank", "alpha", "bank_shape", "target_modules",
        "native_hidden_width", "projection_source_sha256", "router_source_sha256",
    )}
    schema = json.dumps(config["tensor_schema"], sort_keys=True, separators=(",", ":"))
    identity["tensor_schema_sha256"] = hashlib.sha256(schema.encode()).hexdigest()
    if (identity["tensor_schema_sha256"] != SCHEMA_SHA256
            or (identity["rank"], identity["alpha"], identity["bank_shape"],
                identity["native_hidden_width"]) != (8, 8, [128, 4], 2048)
            or identity["target_modules"] != ["q_proj", "k_proj", "v_proj", "o_proj"]):
        raise ValueError("Unsupported native Tiny Aya portable projection geometry")
    return identity


def _validate(path, _model):
    config = read_adapter_config(path)
    load_adapter_values(path, config)
    return _cohort(config)


def _distribution_path(path):
    if (path.parent / SIDECAR).is_file():
        return path
    # The core CLI resolves symlinks before dispatch. Hub caches keep sidecars
    # in revision snapshots while the resolved tensor lives in the blob store.
    if path.parent.name == "blobs":
        matches = [p for p in (path.parent.parent / "snapshots").glob("*/" + WEIGHTS)
                   if p.is_file() and p.resolve() == path and (p.parent / SIDECAR).is_file()]
        if any((p.parent / "candidate-failed.json").exists() for p in matches):
            raise ValueError("Retained failed candidate cannot run inference")
        if matches and len({(p.parent / SIDECAR).read_bytes() for p in matches}) == 1:
            return matches[0]
    raise ValueError("Portable input requires the adjacent matching particle_adapter.json")


def merge(request):
    from particle_slider_merging.union import is_union, write_union

    if request["model"] != MODEL_ID:
        raise ValueError("Expected the Tiny Aya portable grounding model")
    sources = []
    with TemporaryDirectory(dir=Path(request["output"]).parent) as scratch:
        for index, source in enumerate(request["sources"]):
            path = Path(source["path"])
            if not is_union(path):
                original = _distribution_path(path)
                if (original.parent / "candidate-failed.json").exists():
                    raise ValueError("Retained failed candidate cannot run inference")
                staged = Path(scratch) / str(index)
                staged.mkdir()
                shutil.copyfile(original.parent / SIDECAR, staged / SIDECAR)
                shutil.copyfile(original, staged / WEIGHTS)
                path = staged / WEIGHTS
            sources.append(dict(source, path=str(path)))
        return write_union(dict(request, sources=sources), validate=_validate,
                           companions=lambda path: (path.parent / SIDECAR,))


def install_union(slider, sources, first_config):
    from particle_slider_merging.projections import install_routed_union
    from particle_sliders.backends import AdapterParameters

    network = AdapterParameters(slider.named_parameters(), slider.scaled)
    session = SimpleNamespace(binding=SimpleNamespace(network=network))
    expected = _cohort(first_config)
    packets = [{}]  # The first source is already loaded in the native slider.
    for path, _ in sources[1:]:
        config = read_adapter_config(path)
        if _cohort(config) != expected:
            raise ValueError("Portable grounding sources have different native geometry")
        values = load_adapter_values(path, config)
        state = {f"weights.{idx}": values[name] for idx, name in enumerate(network.names)}
        packets.append({"network": state})
    return install_routed_union(session, packets, [weight for _, weight in sources])


def open_inference(path, *, options=None, operation="render", strength=1., references=False,
                   output_type=None, native_request=None):
    if operation != "render" or references or output_type not in (None, "text"):
        raise ValueError("Portable grounding inference supports native text rendering")
    if not math.isfinite(float(strength)):
        raise ValueError("Portable strength must be finite")
    return Portable(path, **(options or {}))


merge.open_inference = open_inference
