import json
from pathlib import Path
import pytest
from evidence_dial.benchmark import select, file_sha
from evidence_dial.io import write_json, write_jsonl


def write_checkpoints(run, rate):
    from dataclasses import asdict
    import torch
    from particle_sliders.engine import _hash
    from particle_sliders.inference import IDENTITY_V1, INFERENCE_V2
    from particle_sliders.lifecycle import Capabilities
    from particle_sliders.response import TRAINING

    session = {'backend':'tiny-aya-evidence-dial', 'cohort':run.name, 'options':{'g_lr':rate}}
    write_json(run/'session.json', session)
    manifest = {'config':session}
    network = {'weights.0':torch.tensor([rate])}
    state = {'completed_steps':128, 'network':network}
    full = {'schema':TRAINING, 'manifest':manifest, 'payload':{'game':state}}
    full['sha256'] = _hash(full)
    torch.save(full, run/'FULL-000128.pt')
    identity = {'schema':IDENTITY_V1, 'model':{}, 'protocol':'cpu-test',
                'architectures':{}, 'sources':{}, 'network_schema':{}}
    spec = {'backend':session['backend'], 'configuration':{}, 'identity':identity, 'response':True,
            'factory_sources':dict.fromkeys(['prepare','validate','preflight']),
            'capabilities':asdict(Capabilities('routed_particle_gan', False))}
    packet = {'schema':INFERENCE_V2, 'specification':spec, 'origin':{'cohort':run.name,
              'training_manifest_sha256':_hash(manifest), 'completed_steps':128,
              'generator_arm':'routed_particle_gan', 'pg_version':'0.11.1'}, 'selection':'raw', 'network':network}
    packet['sha256'] = _hash(packet)
    torch.save(packet, run/'NATIVE-000128.pt')


def fixture(tmp_path):
    data=tmp_path/'data';data.mkdir()
    rows=[{'id':str(i),'family':str(i//4),'case_type':'answerable'} for i in range(128)]
    write_jsonl(data/'dev.jsonl',rows)
    off=tmp_path/'off';off.mkdir()
    predictions=[{'id':str(i),'prompt_sha256':'same','success':0,'output':'x','arm':'off'} for i in range(128)]
    write_jsonl(off/'predictions.jsonl',predictions)
    version=json.loads((Path(__file__).parents[1]/'configs/active-observer.json').read_text())['version']
    candidates=[]
    for rate in [.004,.001]:
        run=tmp_path/str(rate);run.mkdir()
        write_checkpoints(run, rate)
        write_json(run/f'candidate-guard-{version}.json',{'status':'pass','latest_checkpoint':{'sha256':file_sha(run/'FULL-000128.pt')}})
        native=run/'NATIVE-000128.pt'
        for strength in [1,2]:
            out=run/str(strength);out.mkdir()
            arm=f'particle-raw-{file_sha(native)}-strength-{strength:g}'
            write_jsonl(out/'predictions.jsonl',[{**p,'arm':arm,'success':int(i<16)} for i,p in enumerate(predictions)])
            candidates.append({'run':str(run),'step':128,'g_rate':rate,'strength':strength,'predictions':str(out)})
    failed=tmp_path/'failed';failed.mkdir()
    write_json(failed/'candidate-failed.json',{'status':'failed','schema':'test fixture'})
    return data,off,candidates,[{'g_rate':.012,'run':str(failed)}]


def test_failed_cohort_is_unmeasured_and_ties_preserved(tmp_path):
    data,off,candidates,failed=fixture(tmp_path)
    out=tmp_path/'selection.json'
    ties=select(data,off,candidates,out,failed=failed)
    result=json.loads(out.read_text())
    assert len(ties)==4 and result['best_effect_gain']==.125
    assert result['failed_cohorts'][0]['RAW128_effect_gain'] is None
    with pytest.raises(FileExistsError):select(data,off,candidates,out,failed=failed)


def test_known_failed_candidate_never_promotes(tmp_path):
    data,off,candidates,failed=fixture(tmp_path)
    write_json(Path(candidates[0]['run'])/'candidate-failed.json',{'status':'failed'})
    with pytest.raises(ValueError,match='failed candidate'):
        select(data,off,candidates,tmp_path/'selection.json',failed=failed)


@pytest.mark.parametrize('swap', [False, True])
def test_uncertain_guard_retains_measured_effect_and_numerical_ties(tmp_path, swap):
    data,off,candidates,failed=fixture(tmp_path)
    uncertain=[c for c in candidates if c['g_rate']==.004]
    run=Path(uncertain[0]['run']);guard=run/'guard.json';write_json(guard,{'status':'failed'})
    evidence=run/'stop.json'
    write_json(evidence,{'status':'unmeasured_guard_scope','no_resume_or_promotion':True,
        'actual_updates':128,'full_sha256':file_sha(run/'FULL-000128.pt'),
        'guard_record':str(guard),'guard_record_sha256':file_sha(guard)})
    stopped=[{'g_rate':.004,'run':str(run),'evidence':str(evidence),
              'measurements':[{k:c[k] for k in ['strength','predictions']} for c in uncertain]}]
    out=tmp_path/'selection.json'
    eligible = [c for c in candidates if c['g_rate'] == .001]
    if swap:
        stopped[0]['measurements'][0]['predictions'] = eligible[0]['predictions']
        with pytest.raises(ValueError, match='prediction arm'):
            select(data, off, eligible, out, failed=failed, stopped=stopped)
        return
    ties=select(data,off,eligible,out,failed=failed,stopped=stopped)
    saved=json.loads(out.read_text())
    assert len(ties)==2 and len(saved['all_numerical_best_ties'])==4
    assert saved['unmeasured_guard_cohorts'][0]['guard_status']=='unmeasured'
    assert len(saved['all_measured_development_results'])==4


@pytest.mark.parametrize('stopped_rate', [True, False])
def test_fallback_requires_an_eligible_nominal_cohort(tmp_path, stopped_rate):
    data, off, candidates, failed = fixture(tmp_path)
    run = Path(candidates[0]['run'])
    rate = .004 if stopped_rate else .123
    stopped = []
    if stopped_rate:
        guard = run / 'uncertain.json'
        write_json(guard, {'status': 'unmeasured'})
        stop = run / 'stop.json'
        write_json(stop, {'status': 'unmeasured_guard_scope', 'no_resume_or_promotion': True,
                          'actual_updates': 128, 'full_sha256': file_sha(run/'FULL-000128.pt'),
                          'guard_record': str(guard), 'guard_record_sha256': file_sha(guard)})
        stopped = [{'g_rate': rate, 'run': str(run), 'evidence': str(stop),
                    'measurements': [c for c in candidates if c['g_rate'] == rate]}]
        candidates = [c for c in candidates if c['g_rate'] != rate]
    fallback = tmp_path / 'fallback.json'
    write_json(fallback, {'declared_before_generation': True, 'pairs': [[rate, .5]]})
    candidates.append({**candidates[0], 'run': str(run), 'g_rate': rate, 'strength': .5})
    with pytest.raises(ValueError, match='eligible nominal'):
        select(data, off, candidates, tmp_path/'selection.json', failed=failed, stopped=stopped, fallback=fallback)


def test_mismatched_development_strength_cannot_select(tmp_path):
    data, off, candidates, failed = fixture(tmp_path)
    candidates[0]['predictions'] = candidates[1]['predictions']
    with pytest.raises(ValueError, match='prediction arm'):
        select(data, off, candidates, tmp_path/'selection.json', failed=failed)


@pytest.mark.parametrize('legacy', [True, False])
def test_holdout_uses_the_measured_adapter_bytes(tmp_path, monkeypatch, legacy):
    from evidence_dial import benchmark, holdout
    data, off, candidates, failed = fixture(tmp_path)
    selection = tmp_path / 'selection.json'
    ties = select(data, off, candidates, selection, failed=failed)
    run = Path(ties[0]['run'])
    adapter = run / 'NATIVE-000128.pt'
    if legacy:
        frozen = json.loads(selection.read_text())
        for candidate in frozen['selected_ties']:
            candidate.pop('adapter_sha256', None)
        write_json(selection, frozen)
    held = tmp_path/'holdout.jsonl'
    write_jsonl(held, [{'split': 'holdout'}])
    monkeypatch.setattr(benchmark, 'particle', lambda *args: 'measured')
    assert holdout.evaluate(selection, held, tmp_path/'valid', 'particle', 0, adapter=adapter) == 'measured'
    adapter.write_bytes(b'another checkpoint in the same run')
    with pytest.raises(ValueError, match='adapter'):
        holdout.evaluate(selection, held, tmp_path/'stale', 'particle', 0, adapter=adapter)
    assert not (tmp_path/'stale').exists()


def test_declared_fallback_selects_after_both_nominal_effects_are_nonpositive(tmp_path):
    from evidence_dial.io import read_jsonl

    data, off, candidates, failed = fixture(tmp_path)
    run = Path(candidates[0]['run'])
    for candidate in candidates[:2]:
        path = Path(candidate['predictions'])/'predictions.jsonl'
        rows = read_jsonl(path)
        for row in rows:
            row['success'] = 0
        path.unlink()
        write_jsonl(path, rows)
    fallback = tmp_path/'fallback.json'
    write_json(fallback, {'declared_before_generation': True, 'pairs': [[.004, .5]]})
    predictions = run/'half'
    predictions.mkdir()
    arm = f"particle-raw-{file_sha(run/'NATIVE-000128.pt')}-strength-0.5"
    write_jsonl(predictions/'predictions.jsonl', [
        {**row, 'success': 1, 'arm': arm} for row in read_jsonl(off/'predictions.jsonl')
    ])
    candidates.append({**candidates[0], 'strength': .5, 'predictions': str(predictions)})
    ties = select(data, off, candidates, tmp_path/'selection.json', failed=failed, fallback=fallback)
    assert [(c['g_rate'], c['strength'], c['effect_gain']) for c in ties] == [(.004, .5, 1.)]



@pytest.mark.parametrize('change', ['run', 'adapter', 'swapped'])
def test_rate_aliases_cannot_enter_the_leaderboard(tmp_path, change):
    data, off, candidates, failed = fixture(tmp_path)
    if change == 'run':
        for candidate in candidates[2:]:
            candidate['run'] = candidates[0]['run']
        error = 'frozen training session'
    else:
        first = Path(candidates[0]['run'])/'NATIVE-000128.pt'
        second = Path(candidates[-1]['run'])/'NATIVE-000128.pt'
        first_bytes = first.read_bytes()
        if change == 'swapped':
            first.write_bytes(second.read_bytes())
        second.write_bytes(first_bytes)
        error = 'adapter origin'
    with pytest.raises(ValueError, match=error):
        select(data, off, candidates, tmp_path/'selection.json', failed=failed)


def test_native_packet_with_matching_origin_must_contain_full_raw_weights(tmp_path):
    import torch
    from particle_sliders.engine import _hash
    data, off, candidates, failed = fixture(tmp_path)
    native = Path(candidates[0]['run'])/'NATIVE-000128.pt'
    packet = torch.load(native, map_location='cpu', weights_only=True)
    packet['network']['weights.0'].add_(1)
    packet.pop('sha256')
    packet['sha256'] = _hash(packet)
    torch.save(packet, native)
    with pytest.raises(ValueError, match='adapter tensors'):
        select(data, off, candidates, tmp_path/'selection.json', failed=failed)
