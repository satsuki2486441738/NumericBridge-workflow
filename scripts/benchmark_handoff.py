"""Measure CPU comparison, diagnosis, bounded repair and preparation for audit.

Run with python -B -m scripts.benchmark_handoff from the candidate checkout.
The original release uses its own primitives with an external decision loop.
One previous-release control gets the same scaling assumption as the new policy.
No model, accelerator, deployment, community interaction or acceptance override.
"""
import argparse
import inspect
import json
from pathlib import Path
import platform
import re
import shlex
import shutil
from statistics import median
import subprocess
import sys
from tempfile import TemporaryDirectory
import time

import numpy as np
import tiktoken

from tools import case_state
from tools.conditions import load_json
from tools.focused_verify import validate_focused
from . import benchmark_repair as bench
from .benchmark_replay_round import pin, require, sha

ARMS = dict(baseline='baseline', previous='previous', legacy='candidate',
            handoff='candidate', informed='previous', scaled='candidate', joined='candidate')
CASES = ['direct', 'masked', 'no-solution', *bench.SCALES]
# Run only the serial fixture with the chosen checkout's own execution primitives.
DRIVER = """import hashlib, json, sys
from pathlib import Path
from tools.conditions import canonical, load_json
from tools.focused_verify import from_runs, validate_focused
from tools.record_run import record_run
from tools.workflow import run_workflow
""" + '\n'.join(inspect.getsource(f) for f in (bench.sha, bench.save, bench.serial)) + """
root = Path(sys.argv[1])
status, rows = serial(root, sys.argv[2], json.loads(sys.argv[3]), None)
save(root/'search'/'state.json', dict(attempts=rows))
result = dict(status=status, attempts=len(rows))
if status == 'verified':
    last = rows[-1]
    result.update(candidate=last['id'], verdict=last['outcome'], **{k: last[k] for k in
                  ('acceptance', 'settings', 'focused_report', 'change_sha256')})
print(canonical(result))
"""


def prior_order(cfg, options, decision):
    """Give older tools a cheap external sort with the same inverse scale law on this fixture."""
    ratio, = [r for r in decision['checks'] if r['name'] == bench.METRIC]
    cosine, = [r for r in decision['checks'] if r['name'] == 'gradient_cosine']
    require(cosine['result'] == 'pass' and cosine['report'] == ratio['report'], 'direction')
    lo, hi = ratio['accept']
    winner = [c['id'] for c in cfg['choices'] if lo <= ratio['value'] / c['value'] <= hi]
    if len(winner) == 1:
        cfg['choices'].sort(key=lambda c: c['id'] != winner[0])
        options.sort(key=lambda key: key != winner[0])


def draft(root, result, stock):
    """External equivalent of the delivery fragment for versions without automatic handoff."""
    def relative(path):
        return str(Path(path).relative_to(root))

    def workload(path, verdict):
        return dict(verdict=verdict, verification='supported_native', evidence=[relative(path)])

    focus = relative(result['focused_report'])
    verified = workload(result['acceptance'], result['verdict'])
    original = dict(verified, baseline=workload(stock, 'fail'))
    proof = load_json(root / focus)
    candidate = dict(id=result['candidate'], focused='pass', original_relation='verified_fix',
                     focused_report=focus, evidence=[focus], original_workload=verified,
                     base_sha256=proof['base_sha256'], change_sha256=result['change_sha256'])
    delivery = dict(candidate_id=candidate['id'], execution_mode='patched', outcome='acceptance_restored',
                    evidence=[relative(result['settings']), focus, *verified['evidence']])
    summary = dict(schema_version=1, original=original, candidates=[candidate], delivery=delivery)
    validate(root, summary)
    bench.save(root / 'search/delivery-summary.json', summary)
    shutil.copyfile(root / 'diag', root / 'search/diagnosis.json')
    return delivery['evidence']


def validate(root, summary):
    problems = []
    case_state._delivery_summary(summary, problems, done=True, goal='repair_defect_and_restore_acceptance',
                                 failure_policy='diagnose', request=load_json(root / 'request'), case_dir=root)
    require(not problems, str(problems))


def assess(root, scenario, status, rows, history):
    contract = load_json(root / 'request')['original_contract']
    expected = 'exhausted' if scenario in ('no-solution', 'scale-none') else 'verified'
    require(expected == status, f'{scenario}: unexpected stop {status}')
    require(sum(s['stage'] == 'reference' for s in history) == 1, 'recomputed reference capture')
    search = root / 'search'
    require(len(list((search / 'runs').glob('*/command.json'))) == len(rows)+1, 'missing/extra focused execution')
    require(len(history) == 4 + 3*sum('acceptance' in row for row in rows), 'native command count')
    require((search / 'delivery-summary.json').exists() == (status == 'verified'), 'incorrect handoff')
    if status == 'verified':
        validate(root, load_json(search / 'delivery-summary.json'))
        saved = load_json(search / 'diagnosis.json')
        source = search / 'finding.json' if (search / 'finding.json').exists() else root / 'diag'
        require(saved['checks'][:-1] == load_json(source)['checks']
                and [c['label'] for c in saved['checks']] == ['config_mismatch', 'config_corrected'],
                'post-repair diagnosis')
    controls = []
    for row in rows:
        event = {k: row[k] for k in ('id', 'outcome', 'change_sha256')}
        if 'acceptance' in row:
            proof = validate_focused(load_json(row['focused_report']))
            change = sha(Path(row['settings']).read_bytes())
            report = load_json(row['acceptance'])
            require(proof['change_sha256'] == change == row['change_sha256']
                    and proof['base_sha256'] == contract['base_sha256'], 'focused change')
            require(report['tested_identity'] == dict(workload_sha256=contract['workload_sha256'],
                    base_sha256=contract['base_sha256'], change_sha256=change)
                    and report['criterion_sha256'] == contract['criterion_sha256']
                    and report['execution_mode'] == 'patched' and report['verdict'] == row['outcome'],
                    'original workload or criterion changed')
            event['checks'] = [{k: v for k, v in r.items() if k != 'report'} for r in report['checks']+report['exact']]
        controls.append(event)
    return controls


def measure(root, repo, arm, scenario, enc, criterion):
    def normalize(text):
        for source, target in [(sys.executable, 'python'), (str(root), 'CASE'), (str(repo), 'NB')]:
            text = text.replace(source, target)
        return re.sub(r'\d{8}T\d{6}Z', '20260101T000000Z', text)

    events = []

    def invoke(stage, args, codes=(0,), *, local=False):
        start = time.perf_counter_ns()
        run = subprocess.run([sys.executable, *args], cwd=root if local else repo, text=True,
                             capture_output=True, timeout=90)
        ns = time.perf_counter_ns() - start
        require(run.returncode in codes, run.stderr[-1200:] + run.stdout[-900:])
        shown = ['python', *args]
        if DRIVER in shown:
            shown[2:4] = ['serial.py']
        cmd, stdout = normalize(shlex.join(shown)), normalize(run.stdout)
        events.append(dict(stage=stage, argv=cmd, stdout=stdout, ns=ns,
                           command_tokens=len(enc.encode_ordinary(cmd)), stdout_tokens=len(enc.encode_ordinary(stdout))))
        return run.stdout

    baseline = arm == 'baseline'
    auto = arm in ('handoff', 'scaled', 'joined')
    cfg, options = bench.fixture(root, scenario, criterion, repo)
    cfg['adaptive'] = {}
    stock_args = ['-B', '-m', 'tools.workflow', 'run', '--plan', str(root/'plan'),
                  '--workspace', str(root/'base'), '--jobs', '2']
    report = json.loads(invoke('stock', stock_args + ([] if baseline else ['--summary']), (1,)))
    gate = report['next_action'] if baseline else report['acceptance'][0]
    require(gate['verdict'] == 'fail' and gate['route'] == 'diagnose', 'stock failure')
    decision = Path(gate['run']) / 'decision.json'
    stock = str(decision.relative_to(root))
    tools = repo / 'skills/precision-repair/scripts'

    def diagnose(*args, state='diag', stage='diagnose'):
        return invoke(stage, ['-IB', str(tools/'diagnosis_state.py'), *args, '--state', state], local=True)

    if baseline:
        invoke('diagnose', ['-IB', str(tools/'triage.py'), '--acceptance', stock, '--output', 'triage'], local=True)
        row = json.loads(diagnose('init', '--acceptance', stock, '--triage', 'triage'))
    else:
        row = json.loads(diagnose('start', '--acceptance', stock))
    hypothesis = row['hypothesis']
    cfg['hypothesis'] = hypothesis['id']
    finding = bench.verify_scaling(root, hypothesis)
    if arm == 'joined':
        cfg['config_mismatch'] = dict(finding=finding, evidence=['batch.json', 'stock.json'])
    else:
        reply = diagnose('record', '--hypothesis', cfg['hypothesis'], '--label', 'config_mismatch',
                         '--finding', finding, '--evidence', 'batch.json', '--evidence', 'stock.json',
                         *([] if baseline else ['--next']))
        action = json.loads(diagnose('next') if baseline else reply)
        require(action['action'] == 'recompare' and action['hypotheses'] == [cfg['hypothesis']], 'diagnosis')
    external_ns = 0
    if scenario in bench.SCALES:
        if arm in ('informed', 'baseline'):
            start = time.perf_counter_ns()
            prior_order(cfg, options, load_json(decision))
            external_ns += time.perf_counter_ns()-start
        else:
            (root/'sort.py').write_text(bench.SCALE_CLIENT)
            cfg['adaptive']['model'] = dict(argv=bench.PYTHON + ['sort.py', '{request}'], inputs=['sort.py'],
                                            estimate_seconds=21.2, timeout=55, max_calls=1, max_prompt_bytes=2048)
            if arm in ('scaled', 'joined'):
                cfg['adaptive']['gradient_scale'] = 'inverse'
    bench.save(root/'config', cfg)
    fixed = {f: sha((root/f).read_bytes()) for f in ['stock.json', 'capture.py', 'request', 'batch.json',
                                                       'diag', 'config', 'plan', 'base/state.json', stock]}
    search = root / 'search'
    repair = ['-B', '-m', 'tools.repair_loop', '--config', str(root/'config'), '--workspace', str(search)]
    if baseline:
        repair = ['-B', '-c', DRIVER, str(root), str(decision), json.dumps(options, separators=(',', ':'))]
    if auto:
        repair.append('--handoff')
    result = json.loads(invoke('repair', repair, (0, 1)))
    status = result['status']
    if status == 'verified' and not auto:
        start = time.perf_counter_ns()
        refs = draft(root, result, decision)
        external_ns += time.perf_counter_ns()-start
        args = [item for p in refs for item in ('--evidence', p)]
        diagnose('record', '--hypothesis', cfg['hypothesis'], '--label', 'config_corrected',
                 '--finding', 'focused pass and original workload pass', *args,
                 state='search/diagnosis.json', stage='record')
    state, history = load_json(search/'state.json'), load_json(search/'native/state.json')['history']
    rows = state['attempts']
    if arm == 'joined':
        entry, = load_json(search/'finding.json')['checks']
        require(entry['finding'] == finding and entry['hypothesis'] == hypothesis['id']
                and not load_json(root/'diag')['checks'], 'wrong saved finding')
    require(result['attempts'] == len(rows) <= cfg['max_candidates'], 'attempt count')
    controls = assess(root, scenario, status, rows, history)
    if not baseline:
        def snapshot():
            return {p: sha(p.read_bytes()) for p in search.rglob('*') if p.is_file()}
        before = snapshot()
        require(result == json.loads(invoke('resume', repair, (0, 1))) and snapshot() == before,
                'resume changed evidence or launched work')
    require(all(sha((root/f).read_bytes()) == h for f, h in fixed.items()), 'changed immutable inputs')
    calls = []
    for i, row in enumerate(state.get('decisions', []), 1):
        if row.get('adapter') == 'model':
            require(row['result'] == 'ranked', 'scripted ranking')
            prompt = (search/f'request-{i}').read_text()
            reply = (Path(row['run'])/'stdout.bin').read_text()
            calls.append(dict(prompt=prompt, reply=reply, tokens=len(enc.encode_ordinary(prompt))+
                              len(enc.encode_ordinary(reply))))
    config = normalize((root/'config').read_text())
    return dict(events=events, external_ns=external_ns, config=config, config_tokens=len(enc.encode_ordinary(config)),
                ranking=calls, decisions=[d['strategy'] for d in state.get('decisions', [])],
                status=status, controls=controls, contract=load_json(root/'request')['original_contract'])


def run(repos, trials, enc):
    """Rotate start position and scenario order, keeping fresh native workspaces."""
    criteria = [json.loads(subprocess.check_output(bench.PYTHON + [
        str(p/'skills/precision-compare/scripts/acceptance.py'), '--criterion-only', '--dtype', 'fp32']))
        for p in repos.values()]
    require(all(c == criteria[0] for c in criteria), 'FP32 criteria differ')
    blocks, evidence = [], {}
    order = list(ARMS)
    for i in range(trials):
        block = {}
        for arm in order:
            records = {}
            first = i % len(CASES)
            for scenario in CASES[first:] + CASES[:first]:
                with TemporaryDirectory() as temp:
                    row = measure(Path(temp).resolve() / 'job', repos[ARMS[arm]], arm, scenario, enc, criteria[0])
                group = 'ordered' if arm in ('baseline', 'informed', 'scaled', 'joined') else 'adaptive'
                key = (group if scenario == 'scale-open' else 'all') + '/' + scenario
                saved = {k: row[k] for k in ('status', 'contract', 'controls')}
                require(evidence.setdefault(key, saved) == saved, f'{scenario}/{arm}: changed outcomes or checks')
                require(bool(row['ranking']) == (arm in ('previous', 'legacy', 'handoff')
                        and scenario in ('scale-one', 'scale-two')), f'{scenario}/{arm}: changed decisions')
                records[scenario] = row
            block[arm] = records
        require(evidence['ordered/scale-open']['controls'][-1] == evidence['adaptive/scale-open']['controls'][-1],
                'different verified candidate')
        blocks.append(block)
        order = order[1:] + order[:1]
        print('completed block', i + 1, flush=True)
    return blocks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('baseline', 'previous', 'candidate', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--trials', type=int, default=len(ARMS))
    args = parser.parse_args()
    require(not args.output.exists() and args.trials >= 1, 'new output and positive trials required')
    repos = {k: getattr(args, k).resolve() for k in set(ARMS.values())}
    require(Path.cwd().resolve() == repos['candidate'], 'run from the candidate checkout')
    commits = {k: pin(p) for k, p in repos.items()}
    enc = tiktoken.get_encoding('o200k_base')
    blocks = run(repos, args.trials, enc)
    require(commits == {k: pin(p) for k, p in repos.items()}, 'checkout changed')
    result = dict(commits=commits, arms=ARMS, scenarios=CASES, trials=args.trials, blocks=blocks,
                  driver=DRIVER, script_sha256=sha(Path(__file__).read_bytes()),
                  fixture_sha256=sha(Path(bench.__file__).read_bytes()), python=platform.python_version(),
                  system=platform.system(), machine=platform.machine(), numpy=np.__version__,
                  encoding=enc.name, tiktoken=tiktoken.__version__)
    with args.output.open('x') as stream:
        json.dump(result, stream, allow_nan=False, separators=(',', ':'))
        stream.write('\n')
    for name in ARMS:
        elapsed = [sum(r['external_ns']+sum(e['ns'] for e in r['events'] if e['stage'] != 'resume')
                       for r in block[name].values()) for block in blocks]
        print(name, 'median total ms', round(median(elapsed)/1e6, 2))


if __name__ == '__main__':
    main()
