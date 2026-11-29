"""Single-file, signed unions for each native Evidence Dial response protocol."""
from particle_slider_merging.projections import routed_raw_provider


def _provider(name):
    return routed_raw_provider(name, (name,))


base = _provider("tiny-aya-evidence-dial")
curated = _provider("tiny-aya-evidence-dial-curated-v1")
normalized = _provider("tiny-aya-evidence-dial-lengthnorm-diagnostic-v1")

_BEHAVIOR = "tiny-aya-behavior-promptfix-fullanswer-h1024-v4"
behavior = _provider(_BEHAVIOR)
_native_open = behavior.open_inference


def _open_behavior(path, **options):
    from .behavior_promptfix_binding_v4 import inference_backend
    if options.get("backend") is None:
        options["backend"] = inference_backend()
    return _native_open(path, **options)


behavior.open_inference = _open_behavior
