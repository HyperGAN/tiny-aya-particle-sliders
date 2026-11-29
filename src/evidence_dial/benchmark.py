"""RAW development evaluation and immutable selection before holdout access."""
from __future__ import annotations
import hashlib
import json
import os
from pathlib import Path

from .io import read_jsonl, write_json
from .protocol import digest
from .report import paired, diagnostics


def file_sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for block in iter(lambda:f.read(2**20),b''):
            h.update(block)
    return h.hexdigest()


def particle_arm(adapter_sha256, strength):
    return f'particle-raw-{adapter_sha256}-strength-{strength:g}'


def require_prediction_arm(predictions, arm):
    if not predictions or any(row.get('arm') != arm for row in predictions):
        raise ValueError(f'Saved prediction arm differs from the measured adapter and strength: {arm}')


def measured_adapter(run, rate):
    import torch
    from particle_sliders.engine import _hash
    from particle_sliders.inference import read_inference
    from particle_sliders.lifecycle import read_packet

    session = json.loads((run / 'session.json').read_text())
    if session['backend'] != 'tiny-aya-evidence-dial' or session['options']['g_lr'] != rate:
        raise ValueError('Declared learning rate differs from the frozen training session')
    full = read_packet(run / 'FULL-000128.pt')
    native = run / 'NATIVE-000128.pt'
    packet = read_inference(native)
    manifest = full['manifest']
    state = full['payload']['game']
    origin = packet['origin']
    if (manifest['config'] != session or origin['cohort'] != session['cohort']
            or origin['training_manifest_sha256'] != _hash(manifest)
            or not origin['completed_steps'] == state['completed_steps'] == 128):
        raise ValueError('Native adapter origin differs from the measured FULL128 and session')
    raw = state['network']
    if (raw.keys() != packet['network'].keys()
            or any(value.dtype != raw[k].dtype or not torch.equal(value, raw[k])
                   for k, value in packet['network'].items())):
        raise ValueError('Native adapter tensors differ from the measured FULL128')
    return file_sha(native)


def particle(artifact: Path, rows_path: Path, out: Path, strength: float, gpu: int):
    from .guard_scope import admit
    admit(artifact.parent,checkpoint=artifact.parent/'FULL-000128.pt')
    from particle_sliders.inference import open_inference
    from .evaluate import NativeGenerator, evaluate_rows, tokenizer
    from .resources import Resources
    rows=read_jsonl(rows_path)
    sha=file_sha(artifact)
    arm=particle_arm(sha, strength)
    tag=os.environ.get('EVIDENCE_DIAL_RESOURCE_ATTEMPT','')
    if tag and any(c not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_' for c in tag):
        raise ValueError('Invalid resource-attempt tag')
    receipt_name=f'resources-{tag}.json' if tag else 'resources.json'
    with Resources(gpu,out/receipt_name) as resource:
        with open_inference(artifact,options={},operation='response',strength=strength) as run:
            native=run.binding.response.__self__
            gen=NativeGenerator(native.model,tokenizer())
            with native.slider.scaled(strength):
                return evaluate_rows(rows,out,gen,arm=arm,resource=resource)


def select(data: Path, baseline: Path, candidates: list[dict], out: Path, *, failed: list[dict] = (),
           stopped: list[dict] = (), fallback: Path | None = None):
    if out.exists():
        raise FileExistsError('Selection already frozen; never select again from holdout results')
    rows=read_jsonl(data/'dev.jsonl')
    declared={.012,.004,.001}
    failed_rates=set()
    failures=[]
    for item in failed:
        run=Path(item['run'])
        sentinel=run/'candidate-failed.json'
        if item['g_rate'] not in declared or item['g_rate'] in failed_rates or not sentinel.is_file():
            raise ValueError('Failed rate requires its persistent qualified failure evidence')
        record=json.loads(sentinel.read_text())
        if record.get('status')!='failed':
            raise ValueError('An uncertain or missing check is not a qualified failure')
        failed_rates.add(item['g_rate'])
        failures.append({**item,'failure_sha256':file_sha(sentinel),'failure':record,
                         'RAW128_effect_gain':None,'eligible_for_selection':False})
    stopped_rates=set()
    stopped_records=[]
    for item in stopped:
        run=Path(item['run']);source=Path(item['evidence']);record=json.loads(source.read_text())
        if item['g_rate'] not in declared-failed_rates-stopped_rates:
            raise ValueError('Stopped rate must be a distinct declared cohort')
        if (record['status']!='unmeasured_guard_scope' or not record['no_resume_or_promotion']
                or record['actual_updates']!=128 or record['full_sha256']!=file_sha(run/'FULL-000128.pt')
                or record['guard_record_sha256']!=file_sha(Path(record['guard_record']))):
            raise ValueError('An uncertain guard requires exact retained evidence, not a fabricated model failure')
        if {m['strength'] for m in item['measurements']}!={1,2} or len(item['measurements'])!=2:
            raise ValueError('Retain both completed nominal development measurements')
        stopped_rates.add(item['g_rate'])
        stopped_records.append({**item,'guard_status':'unmeasured','eligible_for_promotion':False,
                                'evidence_sha256':file_sha(source),'evidence_record':record})
    expected={(r,s) for r in declared-failed_rates-stopped_rates for s in [1,2]}
    nominal=[c for c in candidates if c['strength'] in [1,2]]
    if {(c['g_rate'],c['strength']) for c in nominal}!=expected or len(nominal)!=len(expected):
        raise ValueError('Every surviving declared rate needs strength1 and2; failures stay separately unmeasured')
    extra=[c for c in candidates if c['strength'] not in [1,2]]
    nominal_runs = {(c['g_rate'], Path(c['run']).resolve()) for c in nominal}
    if len(nominal_runs) != len(declared - failed_rates - stopped_rates):
        raise ValueError('Both nominal strengths must measure the same run for each rate')
    if any((c['g_rate'], Path(c['run']).resolve()) not in nominal_runs for c in extra):
        raise ValueError('Fallbacks require an eligible nominal rate and its measured run')
    if len({(c['g_rate'], c['strength']) for c in extra}) != len(extra):
        raise ValueError('Duplicate fallback strength for the same rate')
    declaration=json.loads(fallback.read_text()) if fallback else None
    if extra and (not declaration or declaration.get('declared_before_generation') is not True):
        raise ValueError('Fallback strengths must be explicitly declared before generation')
    adapters = {}
    for rate, run in nominal_runs | {(r['g_rate'], Path(r['run']).resolve()) for r in stopped_records}:
        adapters[rate] = measured_adapter(run, rate)
    off=read_jsonl(baseline/'predictions.jsonl')
    require_prediction_arm(off, 'off')
    if len(off)!=128:
        raise ValueError('Complete frozen OFF development pairs required')
    stopped_results=[]
    for item in stopped_records:
        for measurement in item['measurements']:
            on=read_jsonl(Path(measurement['predictions'])/'predictions.jsonl')
            adapter_sha256 = adapters[item['g_rate']]
            require_prediction_arm(on, particle_arm(adapter_sha256, measurement['strength']))
            estimate=paired(rows,on,off)
            if not estimate['complete']:raise ValueError('Missing retained development effects are unmeasured')
            stopped_results.append({'g_rate':item['g_rate'],'run':item['run'],'step':128,**measurement,
                **estimate,'adapter_sha256':adapter_sha256,'diagnostics':diagnostics(rows,on),'guard_status':'unmeasured','eligible_for_promotion':False})
    results=[]
    for candidate in candidates:
        run_path=Path(candidate['run'])
        if candidate['g_rate'] in failed_rates:
            raise ValueError('A known failed candidate cannot be promoted')
        from .guard_scope import admit
        admit(run_path,checkpoint=run_path/'FULL-000128.pt')
        if candidate in extra and [candidate['g_rate'],candidate['strength']] not in declaration['pairs']:
            raise ValueError('Undeclared fallback strength')
        version=json.loads((Path(__file__).resolve().parents[2]/'configs/active-observer.json').read_text())['version']
        state=json.loads((run_path/f'candidate-guard-{version}.json').read_text())
        if state['status']!='pass':
            raise ValueError('Qualified catastrophic guard must pass before promotion')
        if candidate['step']!=128:
            raise ValueError('No checkpoint sweep; select only matched RAW128')
        if state['latest_checkpoint']['sha256'] != file_sha(run_path/'FULL-000128.pt'):
            raise ValueError('Selected FULL128 itself needs a qualified passing check')
        on=read_jsonl(Path(candidate['predictions'])/'predictions.jsonl')
        adapter_sha256 = adapters[candidate['g_rate']]
        require_prediction_arm(on, particle_arm(adapter_sha256, candidate['strength']))
        estimate=paired(rows,on,off)
        if not estimate['complete']:
            raise ValueError('Missing development pairs are unmeasured')
        results.append({**candidate,**estimate,'adapter_sha256':adapter_sha256,'diagnostics':diagnostics(rows,on),'eligible_for_promotion':True})
    for candidate in extra:
        base=[r for r in results if r['g_rate']==candidate['g_rate'] and r['strength'] in [1,2]]
        if not all(r['effect_gain']<=0 for r in base):
            raise ValueError('This fallback declaration requires both nominal strengths to have nonpositive dev gain')
    if not results:
        raise ValueError('No eligible measured RAW128 candidate; retain incomplete cohort')
    best=max(r['effect_gain'] for r in results)
    ties=[r for r in results if r['effect_gain']==best]
    all_measured=results+stopped_results
    numerical_best=max(r['effect_gain'] for r in all_measured)
    write_json(out,{'selection':'equal-case finished strict-success ON minus matched OFF only',
        'data_sha256':digest(rows),'off_predictions_sha256':file_sha(baseline/'predictions.jsonl'),
        'all_results':results,'failed_cohorts':failures,'fallback_declaration':declaration,
        'unmeasured_guard_cohorts':stopped_records,'all_measured_development_results':all_measured,
        'best_measured_effect_gain':numerical_best,
        'all_numerical_best_ties':[r for r in all_measured if r['effect_gain']==numerical_best],
        'selected_ties':ties,'best_effect_gain':best,
        'tiebreak':None,'holdout_generated_before_freeze':False})
    return ties
