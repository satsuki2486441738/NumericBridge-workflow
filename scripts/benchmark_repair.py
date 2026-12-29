"""CPU repair experiment. Run the same file from both clean checkout roots.

The serial control implements one scripted decision per choice with existing
workflow and focused-verification primitives. It reuses red and rejects locally
before rerunning the original, just like the new dispatcher. No model service.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import platform
import subprocess
import sys
from tempfile import TemporaryDirectory
import time

import numpy as np
import tiktoken

from tools.conditions import canonical, load_json
from tools.focused_verify import from_runs, validate_focused
from tools.record_run import record_run
from tools.workflow import run_workflow

ROOT = Path.cwd().resolve()
PYTHON = [sys.executable, '-IB']
METRIC = 'gradient_norm_ratio'
MODES = ['serial', 'batch', 'native', 'prior', 'replay', 'adaptive', 'cold']
SCENARIOS = ['direct', 'masked', 'repeat', 'drift', 'no-solution', 'limit', 'tight']
# Separate unscaling fixture without a supplied replay adapter.
# Entries specify the applied multiplier, candidate divisors and trial cap.
SCALES = {'scale-single': (8, [8], 1), 'scale-open': (8, [2, 4, 8, 16], 4),
          'scale-none': (12, [2, 4, 8, 16], 4), 'scale-two': (16, [2, 4, 8, 16], 2),
          'scale-one': (4, [2, 4, 8, 16], 1)}
CHOICES = {'half': 'divide_by_two', 'rows': 'mean_all_rows', 'valid': 'mean_valid_rows'}
REDUCE = """
def reduce_sum(total, mode, counts):
    divisor = {'sum': 1, 'divide_by_two': 2, 'mean_all_rows': len(counts),
               'mean_valid_rows': sum(counts)}[mode]
    return total/divisor
"""
FOCUS = REDUCE + """
import hashlib,json,math,sys
from pathlib import Path
raw = Path(sys.argv[1]).read_bytes()
# Minimal regression has no padding. The original may have masked rows.
points = [2., 7., 9.]
actual = reduce_sum(sum(points), json.loads(raw)['reduction'], [1]*len(points))
ok = math.isclose(actual, math.fsum(points)/len(points))
print(json.dumps(dict(defect_id='denominator', settings_sha256=hashlib.sha256(raw).hexdigest(),
                      verdict='pass' if ok else 'fail')))
sys.exit(0 if ok else 1)
"""
CAPTURE = REDUCE + """
import hashlib, json, sys, numpy as np
from pathlib import Path
settings, out = map(Path, sys.argv[1:])
raw = settings.read_bytes()
batch = Path('batch.json').read_bytes()
x = json.loads(batch)
counts = x['counts']
total = (np.asarray(x['rows'], dtype=np.float32) * np.array(counts, dtype=np.float32)[:,None]).sum(axis=0)
value = reduce_sum(total, json.loads(raw)['reduction'], counts)
if x['additional_fault']:
    value *= 1.25
np.savez(out/'grad.npz', weight=value)
(out/'observed').write_text(json.dumps(value.tolist()))
identity = dict(workload_sha256=hashlib.sha256(batch).hexdigest(),
                base_sha256=hashlib.sha256(Path('capture.py').read_bytes()+Path('stock.json').read_bytes()).hexdigest(),
                change_sha256=None if raw==Path('stock.json').read_bytes() else hashlib.sha256(raw).hexdigest())
(out/'identity').write_text(json.dumps(identity))
"""
REFERENCE = """
import json, math, sys, numpy as np
from pathlib import Path
x = json.loads(Path('batch.json').read_text())
counts = x['counts']
active = [row for row,c in zip(x['rows'], counts) if c]
out = Path(sys.argv[1])
np.savez(out/'grad.npz', weight=np.array([math.fsum(col)/len(active) for col in zip(*active)]))
(out/'exact').write_text(json.dumps(dict(kind='exact-checks', checks=dict(valid_counts=len(active)==sum(counts)),
                                         missing=[])))
"""
UNSCALE = """
def unscale(gradient, divisor):
    return gradient / divisor
"""
SCALE_FOCUS = UNSCALE + """
import hashlib, json, sys
from pathlib import Path
raw = Path(sys.argv[1]).read_bytes()
multiplier = json.loads(Path('batch.json').read_bytes())['scale']
ok = unscale(3.25*multiplier, json.loads(raw)['unscale_divisor']) == 3.25
print(json.dumps(dict(defect_id='unscale', settings_sha256=hashlib.sha256(raw).hexdigest(),
                      verdict='pass' if ok else 'fail')))
sys.exit(0 if ok else 1)
"""
SCALE_CAPTURE = UNSCALE + """
import hashlib, json, sys, numpy as np
from pathlib import Path
settings, out = map(Path, sys.argv[1:])
raw = settings.read_bytes()
batch = Path('batch.json').read_bytes()
x = json.loads(batch)
grad = np.asarray(x['rows'], dtype=np.float32).mean(axis=0)
value = unscale(grad*x['scale'], json.loads(raw)['unscale_divisor'])
np.savez(out/'grad.npz', weight=value)
(out/'observed').write_text(json.dumps(value.tolist()))
identity = dict(workload_sha256=hashlib.sha256(batch).hexdigest(),
                base_sha256=hashlib.sha256(Path('capture.py').read_bytes()+Path('stock.json').read_bytes()).hexdigest(),
                change_sha256=None if raw==Path('stock.json').read_bytes() else hashlib.sha256(raw).hexdigest())
(out/'identity').write_text(json.dumps(identity))
"""


def sha(data):
    return hashlib.sha256(data).hexdigest()


def save(path, data):
    with path.open('x') as stream:
        stream.write(canonical(data) + '\n')


def git(*args):
    return subprocess.check_output(['git', *args], text=True).strip()


def fixture(root, scenario, criterion, checkout=ROOT):
    """Write the same immutable workload and permitted choices for different drivers."""
    root.mkdir()
    n = {'drift': 5, 'limit': 6}.get(scenario, 4)
    batch = dict(rows=np.arange(1, n*7+1).reshape(n, 7).tolist(),
                 counts=[1]*(n-1) + [int(scenario == 'direct')], additional_fault=scenario == 'no-solution')
    field, stock, defect = 'reduction', 'sum', 'denominator'
    capture, focus, inputs = CAPTURE, FOCUS, []
    limit = 2 if scenario in ('limit', 'tight') else 3
    if scenario in SCALES:
        multiplier, divisors, limit = SCALES[scenario]
        field, stock, defect = 'unscale_divisor', 1, 'unscale'
        capture, focus, inputs = SCALE_CAPTURE, SCALE_FOCUS, ['batch.json']
        batch = dict(rows=[[2, -3, -1], [5, 8, 4], [3, 0, -7], [6, -9, 2]], counts=[1]*4, scale=multiplier)
    save(root / 'batch.json', batch)
    save(root / 'stock.json', {field: stock, 'dtype': 'fp32'})
    (root / 'capture.py').write_text(capture)
    contract = dict(workload_sha256=sha((root / 'batch.json').read_bytes()),
                    base_sha256=sha(capture.encode() + (root / 'stock.json').read_bytes()), **criterion)
    save(root / 'request', dict(original_contract=contract, defect_id=defect, failure_policy='diagnose'))

    def stage(name, argv, inputs, outputs, **kw):
        return dict(id=name, skill='precision-compare', argv=PYTHON+argv, timeout=10, inputs=inputs,
                    outputs=outputs, **kw)

    scripts = checkout / 'skills/precision-compare/scripts'
    arr, gate = (str(scripts / name) for name in ('array_compare.py', 'acceptance.py'))
    stages = [
        stage('reference', ['-c', REFERENCE, '{run}'], ['batch.json'], dict(grad='grad.npz', exact='exact')),
        stage('capture', ['capture.py', 'stock.json', '{run}'], ['batch.json', 'stock.json', 'capture.py'],
              dict(grad='grad.npz', identity='identity', observed='observed')),
        stage('metrics', [arr, '{artifact:reference:grad}', '{artifact:capture:grad}', '--metrics',
                          '--output', '{run}/metrics.json'], [arr], dict(result='metrics.json'),
              depends_on=['reference', 'capture']),
        stage('judge', [gate, '--array-report', 'gradients', '{artifact:metrics:result}',
                        '--exact-report', '{artifact:reference:exact}', '--tested-identity', '{artifact:capture:identity}',
                        '--execution-mode', 'stock', '--dtype', 'fp32', '--exit-zero', '--output', '{run}/decision.json'],
              [gate], dict(result='decision.json'), depends_on=['reference', 'metrics', 'capture'],
              acceptance_output='result')]
    save(root / 'plan', dict(schema_version=1, id='gradients', budget_seconds=60, stages=stages))
    options = list(CHOICES)
    if scenario == 'direct':
        options.reverse()
    choices = [dict(id=k, value=CHOICES[k], when=METRIC) for k in options]
    choices += [dict(id='repeat-rows', value=CHOICES['rows'], when=METRIC),
                dict(id='unchanged', value='sum', when=METRIC)]
    if scenario in SCALES:
        options = [f'd{x}' for x in divisors]
        choices = [dict(id=k, value=v, when=METRIC) for k, v in zip(options, divisors)]
    cfg = dict(schema_version=1, plan='plan', baseline_workspace='base', request='request',
               diagnosis='diag', settings='stock.json', capture='capture',
               field=field, choices=choices, max_candidates=limit,
               focused=dict(argv=PYTHON+['-c', focus, '{settings}'], timeout=5, inputs=inputs),
               budget_seconds=60, jobs=2)
    return cfg, options


def verify_scaling(root, hypothesis):
    """Confirm the scaling fault from operands independently of proposed repairs."""
    batch = load_json(root / 'batch.json')
    ratio = hypothesis['evidence']['norm_ratio']
    expected = batch.get('scale', sum(batch['counts'])*(1.25 if batch.get('additional_fault') else 1))
    if 'scaling' not in hypothesis['statement'] or not math.isclose(ratio, expected, rel_tol=1e-5):
        raise ValueError('scaling hypothesis disagrees with operand control')
    return ('unscale divisor differs from applied loss scale' if 'scale' in batch
            else 'sum is missing the active count denominator')


def prepare(root, scenario, criterion):
    cfg, options = fixture(root, scenario, criterion)
    report = run_workflow(root / 'plan', root / 'base', jobs=2)
    failure = report['next_action']
    assert failure['verdict'] == 'fail'
    decision = failure['outputs']['result']['path']
    script = ROOT / 'skills/precision-repair/scripts/diagnosis_state.py'

    def diagnose(*args):
        return json.loads(subprocess.check_output(PYTHON+[str(script), *args, '--state', 'diag'], cwd=root))

    hypothesis = diagnose('start', '--acceptance', decision)['hypothesis']
    finding = verify_scaling(root, hypothesis)
    action = diagnose('record', '--next', '--hypothesis', hypothesis['id'], '--label', 'config_mismatch',
                      '--evidence', decision, '--finding', finding)
    assert action['action'] == 'recompare'
    save(root / 'config', dict(cfg, hypothesis=hypothesis['id']))
    return decision, options


def scripted(prompt, options):
    # One process per client call, identical policy and priority in both arms.
    return json.loads(subprocess.check_output(PYTHON+['-c', 'import sys;print(sys.argv[2])',
                                                       prompt, canonical(options)]))


def serial(root, decision, options, client):
    cfg = load_json(root / 'config')
    request = load_json(root / 'request')
    contract = request['original_contract']
    stock = load_json(root / 'stock.json')
    field = cfg['field']
    values = {r['id']: r['value'] for r in cfg['choices']}
    search = root / 'search'
    search.mkdir()
    native = search / 'native'
    native.mkdir()
    save(native / 'state.json', load_json(root / 'base/state.json'))
    trials = []

    def focus(name, path):
        argv = [str(path) if a == '{settings}' else a for a in cfg['focused']['argv']]
        folder, cmd = record_run(search / 'runs', 'compare', name, 5, argv, cwd=root)
        result = load_json(folder / 'stdout.bin')
        assert result['settings_sha256'] == sha(path.read_bytes()) and result['defect_id'] == request['defect_id']
        assert cmd['returncode'] == int(result['verdict'] == 'fail')
        return folder, result['verdict']

    red, verdict = focus('focused-before', root / 'stock.json')
    assert verdict == 'fail'
    rejected = {}
    while options and len(trials) < cfg['max_candidates']:
        doc = load_json(decision)
        failed = [{k: r[k] for k in ('name', 'value', 'accept')} for r in doc['checks'] if r['result'] == 'fail']
        payload = canonical(dict(field=field, stock=stock[field], failed=failed,
                                 choices={k: values[k] for k in options}, rejected=rejected))
        prompt = ('<task>Choose one remaining candidate ID for this failed check. Use only the data. No tools.</task>\n'
                  '<evidence>' + payload + '</evidence>\n'
                  '<output>Return one key of choices as a JSON array of one string. '
                  'Copy the key exactly. Omit values and prose.</output>')
        name, = client(prompt, options[:1]) if client else options[:1]
        assert name in options
        options.remove(name)
        settings = search / f'{name}.json'
        save(settings, dict(stock, **{field: values[name]}))
        change = sha(settings.read_bytes())
        trial = dict(id=name, change_sha256=change)
        trials.append(trial)
        after, verdict = focus('focused-after-' + str(len(trials)), settings)
        if verdict == 'fail':
            rejected[name] = trial['outcome'] = 'focused_fail'
            continue
        proof = from_runs(request['defect_id'], contract['base_sha256'], change, red, after, case_dir=root)
        focused = search / f'{name}-focused.json'
        save(focused, validate_focused(proof))
        trial.update(settings=str(settings), focused_report=str(focused))
        spec = load_json(root / 'plan')
        spec['root'] = str(root)
        capture, gate = spec['stages'][1], spec['stages'][-1]
        for key in ('argv', 'inputs'):
            args = capture[key]
            args[args.index('stock.json')] = str(settings)
        gate['argv'][gate['argv'].index('stock')] = 'patched'
        plan = search / f'{name}-plan.json'
        save(plan, spec)
        report = run_workflow(plan, native, jobs=2, time_budget_seconds=cfg['budget_seconds'])
        gate = report['next_action'] or next(s for s in report['stages'] if s['id'] == 'judge')
        trial['acceptance'] = gate['outputs']['result']['path']
        rejected[name] = trial['outcome'] = gate['verdict']
        if report['status'] == 'completed':
            return 'verified', trials
    return 'budget_exhausted' if options else 'exhausted', trials


def replay_order(root, decision):
    """Re-evaluate the captured sum on CPU against a masked FP64 operand control."""
    base = load_json(root / 'base/state.json')['history']
    output = next(r for r in base if r['stage'] == 'capture')['outputs']['observed']
    raw = Path(output['path']).read_bytes()
    assert sha(raw) == output['identity']['sha256']
    total = np.array(json.loads(raw))
    batch = load_json(root / 'batch.json')
    counts = batch['counts']
    expected = np.mean(np.asarray(batch['rows'], dtype=np.float64)[np.array(counts, dtype=bool)], axis=0)

    def error(divisor):
        return float(np.linalg.norm(total/divisor - expected) / np.linalg.norm(expected))

    runs = {}
    for name, divisor in [('half', 2), ('rows', len(counts)), ('valid', sum(counts))]:
        runs[name] = error(divisor)
        runs['revert:' + name] = error(1)
    # Repeated deterministic calculations on identical CPU operands.
    spec = dict(metric='relative_l2', baseline=error(1), noise=abs(error(1)-error(1)), runs=runs)
    save(root / 'interventions', spec)
    tool = ROOT / 'skills/precision-repair/scripts/replay.py'
    subprocess.check_output(PYTHON+[str(tool), 'interventions', '--spec', 'interventions',
                                     '--output', 'effects'], cwd=root)
    binding = dict(path='effects', metric=spec['metric'], sha256=sha((root / 'effects').read_bytes()),
                   acceptance_sha256=sha(Path(decision).read_bytes()))
    save(root / 'replay', dict(load_json(root / 'config'), replay=binding))
    return root / 'replay'


# Runs only when the policy pays for replay. No precomputed ranking or
# knowledge of the scenario. Both paths use the same interventions function.
CPU_ADAPTER = """
import hashlib, json, math, runpy, sys
from pathlib import Path
tool, path = sys.argv[1:]
raw = Path(path).read_bytes()
data = json.loads(raw)
history = json.loads(Path('base/state.json').read_bytes())['history']
observed = next(r for r in history if r['stage']=='capture')['outputs']['observed']
record = Path(observed['path']).read_bytes()
assert hashlib.sha256(record).hexdigest() == observed['identity']['sha256']
total = json.loads(record)
batch = json.loads(Path('batch.json').read_bytes())
counts = batch['counts']
active = [r for r,c in zip(batch['rows'], counts) if c]
expected = [math.fsum(col)/len(active) for col in zip(*active)]
def error(divisor):
    return math.dist([x/divisor for x in total], expected)/math.hypot(*expected)
divisors = dict(divide_by_two=2, mean_all_rows=len(counts), mean_valid_rows=sum(counts))
runs = {}
for name, mode in data['choices'].items():
    runs[name] = error(divisors[mode])
    runs['revert:'+name] = error(1)
spec = dict(metric='relative_l2', baseline=error(1), noise=abs(error(1)-error(1)), runs=runs)
report = runpy.run_path(tool)['interventions'](spec)
print(json.dumps(dict(report, request_sha256=hashlib.sha256(raw).hexdigest())))
"""

# A deterministic stand-in for the optional client on the numerical fixture.
# The only signal is the measured ratio that appears in the model request.
SCALE_CLIENT = """
import json, re, sys
from pathlib import Path
prompt = sys.argv[1] if sys.argv[1].startswith('<task>') else Path(sys.argv[1]).read_text()
data = json.loads(prompt.partition('<evidence>')[2].partition('</evidence>')[0])
ratio = next(r['value'] for r in data['failed'] if r['name']=='gradient_norm_ratio')
choices = data['choices']
rank = sorted(choices, key=lambda k: abs(choices[k]-ratio))
limit = re.search(r'Return exactly ([0-9]+)', prompt)
take = 1 if 'Return one key' in prompt else int(limit[1]) if limit else len(rank)
print(json.dumps(rank[:take]))
"""


def adaptive_config(root, replay, client=None):
    # Forecast a remote client, even in the CPU-only runs. The stub itself
    # incurs only local process cost. No remote calls in the CLI benchmark.
    model = client or dict(argv=PYTHON+['-c', SCALE_CLIENT, '{request}'], inputs=[],
                           estimate_seconds=21.2, timeout=55, max_calls=1, max_prompt_bytes=2048)
    policy = dict(model=model)
    if replay:
        tool = str(ROOT / 'skills/precision-repair/scripts/replay.py')
        policy['replay'] = dict(argv=PYTHON+['-c', CPU_ADAPTER, tool, '{request}'],
                                inputs=[tool, 'batch.json', 'base/state.json'], metric='relative_l2',
                                estimate_seconds=.04, timeout=5)
    save(root / 'adaptive', dict(load_json(root / 'config'), adaptive=policy))
    return root / 'adaptive'


def measure(root, scenario, mode, criterion, tokenizer, *, prior=None, provider=None, model=None):
    scaled = scenario in SCALES
    if scaled and mode not in ('batch', 'native', 'adaptive'):
        raise ValueError('unscaling supports batch, native and adaptive modes')
    decision, options = prepare(root, scenario, criterion)
    search = root / 'search'
    prompts = []
    frozen = {file: sha((root / file).read_bytes()) for file in ('plan', 'request', 'stock.json', 'batch.json',
                                                                 'base/state.json', 'capture.py', 'diag')}

    def client(prompt, expected):
        prompts.append(prompt)
        if scaled and provider is None:
            return json.loads(subprocess.check_output(PYTHON+['-c', SCALE_CLIENT, prompt]))
        return (provider or scripted)(prompt, expected)

    start = time.perf_counter()
    preferred = None
    decisions = []
    effects = None
    if mode == 'serial':
        status, trials = serial(root, decision, options, client)
    else:
        from tools.repair_loop import rank_prompt, repair
        cfg = root / 'config'
        if mode in ('adaptive', 'cold'):
            cfg = adaptive_config(root, not scaled, model)
        if mode == 'replay':
            cfg = replay_order(root, decision)
        if mode == 'batch':
            cfg = root / 'ranked'
            save(cfg, dict(load_json(root / 'config'), order='order'))
            ranked = client(rank_prompt(cfg), options)
            assert sorted(ranked) == sorted(options)
            save(root / 'order', ranked)
        result = repair(cfg, search, prefer=prior if mode in ('prior', 'adaptive') else None)
        status = result['status']
        assert status in ('verified', 'exhausted', 'budget_exhausted'), result
        preferred = result['preferred']
        ledger = load_json(search / 'state.json')
        trials = ledger['attempts']
    ms = round((time.perf_counter()-start)*1000, 3)
    if mode == 'replay':
        effects = load_json(root / 'effects')
    if mode in ('adaptive', 'cold'):
        for i, row in enumerate(ledger['decisions'], 1):
            decisions.append({k: v for k, v in row.items() if k != 'run'})
            if row.get('adapter') == 'model':
                prompt = (search / f'request-{i}').read_text()
                assert sha(prompt.encode()) == row['request_sha256']
                prompts.append(prompt)
            elif row.get('adapter') == 'replay':
                effects = load_json(Path(row['run']) / 'stdout.bin')
                assert effects.pop('request_sha256') == row['request_sha256']
            if 'adapter' in row and model is None:
                assert row['result'] == 'ranked', row
    history = load_json(search / 'native/state.json')['history']
    if mode != 'serial':
        initial = (search / 'state.json').read_bytes()
        assert result == repair(cfg, search)
        assert initial == (search / 'state.json').read_bytes()
        assert history == load_json(search / 'native/state.json')['history']
    assert all(sha((root / file).read_bytes()) == value for file, value in frozen.items())
    assert sum(s['stage'] == 'reference' for s in history) == 1
    contract = load_json(root / 'request')['original_contract']
    records = []
    for item in trials:
        event = {k: item[k] for k in ('id', 'outcome', 'change_sha256')}
        if 'acceptance' in item:
            doc = load_json(item['acceptance'])
            identity = doc['tested_identity']
            assert identity == dict(workload_sha256=contract['workload_sha256'], base_sha256=contract['base_sha256'],
                                    change_sha256=item['change_sha256'])
            assert doc['criterion_sha256'] == contract['criterion_sha256']
            assert doc['execution_mode'] == 'patched' and doc['verdict'] == item['outcome']
            event['checks'] = [{k: v for k, v in r.items() if k != 'report'} for r in doc['checks']+doc['exact']]
        records.append(event)
    if scaled and provider is None and model is None:
        expected = 'exhausted' if scenario == 'scale-none' else 'verified'
        if mode == 'native' and scenario in ('scale-two', 'scale-one'):
            expected = 'budget_exhausted'
        assert status == expected, (scenario, mode, status)
        if mode == 'adaptive':
            wanted = {'scale-two': 'batch', 'scale-one': 'step'}.get(scenario, 'direct')
            assert decisions and all(d['strategy'] == wanted for d in decisions), (scenario, decisions)
    elif provider is None and model is None:
        expected = {'limit': 'budget_exhausted', 'no-solution': 'exhausted'}.get(scenario, 'verified')
        if scenario == 'limit' and mode in ('replay', 'adaptive', 'cold'):
            expected = 'verified'
        if scenario == 'tight' and mode not in ('prior', 'replay', 'adaptive', 'cold'):
            expected = 'budget_exhausted'
        assert status == expected, (scenario, mode, status)
        assert (preferred == 'valid') == (mode in ('prior', 'adaptive') and scenario in ('repeat', 'tight'))
        if status == 'verified':
            assert records[-1]['id'] == 'valid' and records[-1]['outcome'] == 'pass'
    focus = len(list((search / 'runs').glob('*/command.json')))
    assert focus == 1+len(trials)
    return dict(status=status, preferred=preferred, attempts=len(trials), records=records, contract=contract,
                replays=int(effects is not None), effects=effects, decisions=decisions,
                commands=len(history)-4, focused=focus, ms=ms, calls=len(prompts),
                prompt_tokens=sum(len(tokenizer.encode(p)) for p in prompts), prompts=prompts)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--suite', choices=['reduction', 'unscale'], default='reduction')
    p.add_argument('--mode', choices=MODES, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    assert not git('status', '--porcelain') and not args.output.exists()
    import tools.workflow as workflow
    assert Path(workflow.__file__).resolve().parent == ROOT / 'tools'
    gate = ROOT / 'skills/precision-compare/scripts/acceptance.py'
    criterion = json.loads(subprocess.check_output(PYTHON+[str(gate), '--dtype', 'fp32', '--criterion-only']))
    tokenizer = tiktoken.get_encoding('o200k_base')
    with TemporaryDirectory() as temp:
        folder = Path(temp).resolve()
        scenarios = SCENARIOS if args.suite == 'reduction' else SCALES
        cases = {s: measure(folder / s, s, args.mode, criterion, tokenizer, prior=folder / 'masked/search')
                 for s in scenarios}
    save(args.output, dict(suite=args.suite, mode=args.mode, commit=git('rev-parse', 'HEAD'), cases=cases,
                           script_sha256=sha(Path(__file__).read_bytes()), python=platform.python_version(),
                           numpy=np.__version__, tiktoken=tiktoken.__version__, encoding=tokenizer.name))


if __name__ == '__main__':
    main()
