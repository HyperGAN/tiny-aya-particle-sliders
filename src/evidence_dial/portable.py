"""Explicit RAW distribution export; preserves original strict FULL/v2 packets.

The shared native-v2 packet is intentionally tied to its exact source/runtime
and local model configuration. This separate safetensors format distributes
only the same learned parameter values, by logical name, with their provenance.
It cannot resume training or silently migrate a scientific checkpoint.
"""
from __future__ import annotations
from contextlib import ExitStack
import hashlib
import importlib.metadata
import inspect
import json
from pathlib import Path
from threading import RLock
import time

from .protocol import MODEL, REVISION, MAX_NEW_TOKENS, messages
from .io import write_json
from .benchmark import file_sha

FORMAT='evidence-dial-raw-routed-adapter-v1'


def export(full: Path, native: Path, out: Path, *, guard: Path):
    from .guard_scope import admit
    admit(full.parent,checkpoint=full)
    import torch
    from safetensors.torch import save_file
    from particle_sliders.lifecycle import read_packet
    from particle_sliders.inference import read_inference
    from particle_sliders.engine import _hash
    from particle_sliders.routed_projection import TinyParticleProjection
    from particle_sliders.reference import RoutedMLP
    if out.exists():
        raise FileExistsError('Distribution export is immutable')
    q=json.loads(guard.read_text())
    if q['status']!='pass' or q['checkpoint']['sha256']!=file_sha(full):
        raise ValueError('Actual exported FULL itself requires a qualified passing guard')
    checkpoint=read_packet(full)
    packet=read_inference(native)
    state=checkpoint['payload']['game']
    if packet['selection']!='raw' or checkpoint['payload']['ema']!={'decay':None,'values':None}:
        raise ValueError('Only explicit RAW/no-weight-EMA source states can be distributed')
    assert packet['origin']['training_manifest_sha256']==_hash(checkpoint['manifest'])
    assert packet['origin']['completed_steps']==state['completed_steps']==128
    names=state['config']['backend']['adapter_names']
    assert len(names)==len(packet['network'])
    tensors={}
    for i,name in enumerate(names):
        key=f'weights.{i}'
        value=packet['network'][key]
        assert torch.equal(value,state['network'][key]) and value.dtype==torch.float32
        tensors[name]=value.detach().cpu().contiguous()
    out.mkdir(parents=True)
    weights=out/'particle_adapter.safetensors'
    save_file(tensors,str(weights),metadata={'format':FORMAT,'weights_kind':'raw','ema_decay':'None'})
    write_json(out/'particle_adapter.json',{'format':FORMAT,'base_model':MODEL,'base_revision':REVISION,
        'weights_kind':'raw','ema_decay':None,'rank':8,'alpha':8,'bank_shape':[128,4],
        'target_modules':['q_proj','k_proj','v_proj','o_proj'],'native_hidden_width':2048,
        'weights_sha256':file_sha(weights),'keys':list(tensors),
        'tensor_schema':{k:{'shape':list(v.shape),'dtype':'float32'} for k,v in tensors.items()},
        'origin':packet['origin'],'source_full_sha256':file_sha(full),'source_native_v2_sha256':file_sha(native),
        'source_selection':'raw','inference_only':True,'training_resume_supported':False,
        'tensor_values_unchanged':True,'base_weights_included':False,
        'projection_source_sha256':file_sha(inspect.getsourcefile(TinyParticleProjection)),
        'router_source_sha256':file_sha(inspect.getsourcefile(RoutedMLP)),
        'verified_export_environment':{p:importlib.metadata.version(p) for p in ['torch','transformers','particle-sliders-core','particlegan']},
        'licence':'CC-BY-NC-4.0, inherited from Tiny Aya base',
        'qualification':'Distribution tensors equal committed FULL/RAW v2 exactly. Native generation equivalence is recorded separately.'})


def read_adapter_config(weights):
    from particle_sliders.routed_projection import TinyParticleProjection
    from particle_sliders.reference import RoutedMLP

    weights = Path(weights)
    if (weights.parent / 'candidate-failed.json').exists():
        raise ValueError('Retained failed candidate cannot run inference')
    config = json.loads((weights.parent / 'particle_adapter.json').read_text())
    if (config['format'], config['base_model'], config['base_revision'],
            config['weights_kind'], config['ema_decay']) != (FORMAT, MODEL, REVISION, 'raw', None):
        raise ValueError('Unknown adapter/base identity or averaged weights refused')
    if (config['projection_source_sha256'] != file_sha(inspect.getsourcefile(TinyParticleProjection))
            or config['router_source_sha256'] != file_sha(inspect.getsourcefile(RoutedMLP))):
        raise ValueError('Portable native projection or routing source differs from the export')
    if config['weights_sha256'] != file_sha(weights):
        raise ValueError('Portable adapter SHA-256 differs from its manifest')
    return config


def load_adapter_values(weights, config, *, device='cpu'):
    import torch
    from safetensors.torch import load_file

    values = load_file(str(weights), device=device)
    schema = config['tensor_schema']
    if set(values) != set(config['keys']) or set(values) != set(schema):
        raise ValueError('Portable tensor names differ from the manifest')
    for name, value in values.items():
        if (schema[name] != {'shape': list(value.shape), 'dtype': 'float32'}
                or value.dtype != torch.float32 or not torch.isfinite(value).all()):
            raise ValueError(f'Invalid portable tensor {name}')
    return values


class Portable:
    _remove_union = None

    def __init__(self, directory, *, device='cuda:0'):
        from huggingface_hub import snapshot_download

        self._inference_lock = RLock()
        path = Path(directory)
        if path.is_file():
            from safetensors import safe_open
            with safe_open(str(path), framework="pt", device="cpu") as header:
                metadata = header.metadata() or {}
            if metadata.get("format") == FORMAT:
                self._load([(path, 1.)], device)
                return
            from .portable_merge import MODEL_ID
            from particle_slider_merging.union import open_union
            digest = file_sha(path)
            with open_union(path, model=MODEL_ID) as sources:
                self._load(sources, device)
            if file_sha(path) != digest:
                self.close()
                raise ValueError("Portable merge changed while it was being loaded")
            self.config = dict(self.config, weights_sha256=digest)
        else:
            root = path if path.is_dir() else Path(snapshot_download(
                str(directory), allow_patterns=['particle_adapter.json', 'particle_adapter.safetensors']))
            self._load([(root / 'particle_adapter.safetensors', 1.)], device)

    def _load(self, sources, device):
        import torch
        from transformers import AutoTokenizer, AutoModelForCausalLM
        from huggingface_hub import snapshot_download
        from .binding import Slider

        if str(device).startswith('cuda'):
            gpu_device=torch.device(device)
            torch.cuda.set_per_process_memory_fraction(22*1024**3/torch.cuda.get_device_properties(gpu_device).total_memory,gpu_device)
        weights, _ = sources[0]
        config = read_adapter_config(weights)
        if importlib.metadata.version('transformers') != '4.57.6':
            raise ValueError('Use the pinned native Cohere2 Transformers4.57.6 implementation')
        base = snapshot_download(MODEL, revision=REVISION,
            allow_patterns=['*.json','*.safetensors','*.jinja','*.model','*.txt'])
        self.tokenizer = AutoTokenizer.from_pretrained(base)
        self.model = AutoModelForCausalLM.from_pretrained(base,
            torch_dtype=torch.bfloat16, attn_implementation='sdpa').to(device).eval().requires_grad_(False)
        self.slider = Slider(self.model)
        try:
            values = load_adapter_values(weights, config, device=device)
            parameters = dict(self.slider.named_parameters())
            if set(parameters) != set(values):
                raise ValueError("Portable tensor names differ from the native slider")
            with torch.no_grad():
                for name, parameter in parameters.items():
                    if parameter.shape != values[name].shape or parameter.dtype != values[name].dtype:
                        raise ValueError(f"Portable tensor {name} differs from the native layer")
                    parameter.copy_(values[name])
            if len(sources) > 1:
                from .portable_merge import install_union
                self._remove_union = install_union(self.slider, sources, config)
            self.slider.eval().requires_grad_(False)
        except BaseException:
            self.close()
            raise
        self.config = config

    def generate(self, context, question, *, strength=None, options=None, step_gains=None, adaptive=None):
        import torch
        if adaptive is not None and (strength is None or step_gains is not None):
            raise ValueError('Adaptive steering requires explicit strength and no fixed step_gains')
        if strength is None:
            strength = 1.0
        row={'context':context,'question':question,'options':options}
        device=next(self.model.parameters()).device
        inputs=self.tokenizer.apply_chat_template(messages(row),add_generation_prompt=True,
            tokenize=True,return_dict=True,return_tensors='pt').to(device)
        inputs.pop('token_type_ids',None)
        count=inputs['input_ids'].shape[-1]
        if count>2048:
            raise ValueError('Input exceeds2048 tokens; evidence is never truncated')
        start=time.perf_counter()
        applied = adaptive_receipt = None
        base_strength = strength if adaptive is None else 0.0
        with self._inference_lock, self.slider.scaled(base_strength), torch.inference_mode(), ExitStack() as hooks:
            if adaptive is not None:
                from .adaptive_strength import adaptive_token_strengths

                applied, adaptive_receipt = hooks.enter_context(adaptive_token_strengths(
                    self.model, self.slider.scaled, prefix_tokens=count,
                    max_tokens=MAX_NEW_TOKENS, strength=strength, steering=adaptive))
            elif step_gains is not None:
                from .token_strength import token_strengths

                applied = hooks.enter_context(token_strengths(self.model, self.slider.scaled,
                    prefix_tokens=count, max_tokens=MAX_NEW_TOKENS, strength=strength, step_gains=step_gains))
            output=self.model.generate(**inputs,do_sample=False,max_new_tokens=MAX_NEW_TOKENS,
                use_cache=True,eos_token_id=3,pad_token_id=self.tokenizer.pad_token_id)
        ids=output[0,count:].tolist()
        if applied is not None and len(applied) != len(ids):
            raise RuntimeError('Tiny Aya evaluated a different number of steps than it generated')
        result = {'output':self.tokenizer.decode(ids,skip_special_tokens=True),'output_ids':ids,
            'input_tokens':count,'output_tokens':len(ids),'seconds':time.perf_counter()-start,
            'strength':strength,'weights_kind':'raw','ema_decay':None}
        if applied is not None:
            field = 'effective_layer_strengths' if adaptive_receipt and adaptive_receipt['method'] == 'a_psr' else 'effective_strengths'
            result[field] = applied
        if adaptive_receipt is not None:
            adaptive_receipt['base_revision'] = self.config['base_revision']
            if adaptive_receipt['intervention'] == 'raw_adapter':
                adaptive_receipt['raw_sha256'] = self.config['weights_sha256']
            result['adaptive_steering'] = adaptive_receipt
        return result

    def render(self, *, context, question, strength=1., seed=0, images=None, output_type=None, **native):
        if images is not None or output_type not in (None, 'text'):
            raise ValueError("Portable grounding inference produces native text")
        return self.generate(context, question, strength=strength, **native)

    def close(self):
        with self._inference_lock:
            if self._remove_union is not None:
                self._remove_union()
                self._remove_union = None
            self.slider.close()

    def __enter__(self):return self
    def __exit__(self,*args):self.close()
