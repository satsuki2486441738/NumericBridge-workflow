"""NumericBridge CPU workflow comparison, independent of the checkout being measured.

Run from a clean checkout root with Python 3.12, numpy and tiktoken installed.
    python -B /path/to/benchmark_workflow.py --output /path/to/new-result.json
Use --agent-output to measure the compact tool interface on supported revisions.
Run the same file on each revision. The controller gets a no-op subprocess,
never a model client. Synthetic captures use the real comparators and acceptance.
All fixture paths are temporary. Token counts cover CLI stdout only.
"""
import argparse
import hashlib
import json
import os
import platform
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import tiktoken

REPO = Path.cwd().resolve()
sys.path.insert(0, str(REPO))
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
from tools.workflow import init_plan, bind_plan
from tools.continuation import continue_case

CAPTURE = """
import json, shutil, sys
from pathlib import Path
run, source = map(Path, sys.argv[1:3])
side, timing = sys.argv[3:]
shutil.copytree(source, run / 'capture')
# Only timing in the repeat receipt changes. Numerical artifacts stay identical.
duration = 0.25
if side == 'A-repeat' and timing == 'varying':
    duration = int(run.name.rsplit('-attempt', 1)[1].split('-')[0]) / 1000
receipt = dict(ready=True, side_id=side, wall_seconds=duration)
(run / 'receipt.json').write_text(json.dumps(receipt))
"""

CHECK = """
import json, sys
from pathlib import Path
tokens = [json.loads(Path(x).read_text())['scores'][0]['token'] for x in sys.argv[1:3]]
result = dict(kind='exact-checks', checks={'token-ids': tokens[0] == tokens[1]}, missing=[])
Path(sys.argv[3]).write_text(json.dumps(result))
"""


def write(path, value):
    with path.open('x', encoding='utf-8') as file:
        json.dump(value, file, indent=2, allow_nan=False)
        file.write('\n')


def read(path):
    return json.loads(path.read_text())


def prepare(root, verdict, timing, controller=False):
    root.mkdir()
    for sub in ['contracts', 'environments', 'inputs']:
        (root / sub).mkdir()
    plan = init_plan('inference', ['A', 'B'], dtype='fp32')
    if controller:
        gate = next(s for s in plan['stages'] if s['id'] == 'acceptance')
        gate['checks'] = [dict(output='acceptance', pointer='/passed', equals=True)]
    write(root / 'template.json', plan)
    for side in ('A','B'):
        write(root / 'environments' / f'{side}.json', dict(env={}, path_prepend=[], argv_prefix=[]))
    common = dict(model='synthetic-cpu', inputs={'sample':'demo'}, numerics={'dtype':'fp32'}, scope='inference')
    ranks = {'A':[0], 'B':[0], 'A-repeat':[0]}
    target = dict(sample='demo', position=1, token=3)
    pos = dict(sample='demo', position=0, history=[1])
    base = dict(thresholds=None, common=common, expected_ranks=ranks)
    write(root / 'contracts/scores.json',
          dict(base, kind='target-scores', schema_version=1, targets=[target]))
    write(root / 'contracts/distributions.json',
          dict(base, kind='distributions', schema_version=2, vocab_size=128,
               normalization_tolerance=1e-6, renormalization='none', positions=[pos]))
    write(root / 'contracts/exact-checks.json', dict(required_checks=['token-ids']))
    bindings = {}
    for side in ranks:
        folder = root / 'inputs' / side
        folder.mkdir()
        write(folder/'environment.json', dict(rank=0, versions={'numpy':np.__version__}, actual=common))
        write(folder/'status.json', dict(rank=0, status='completed'))
        manifest = dict(side=side, common=common, expected_ranks=[0],
                        ranks=[dict(rank=0, environment='environment.json', status='status.json')])
        probs = np.arange(1, 129, dtype=np.float64)
        if verdict == 'fail' and side == 'B':
            probs[3] *= 4
        row = np.log(probs / probs.sum())
        np.save(folder/'rows.npy', row)
        write(folder/'scores.json', dict(manifest, kind='target-scores', schema_version=1,
                                         scores=[dict(target, logprob=float(row[3]))]))
        write(folder/'tensors.json', dict(manifest, kind='distributions', schema_version=2,
                                          positions=[dict(pos, scores=dict(path='rows.npy'))]))
        bindings['capture-'+side] = dict(inputs=['inputs/'+side],
            argv=[sys.executable, '-B', '-c', CAPTURE, '{run}', 'inputs/'+side, side, timing])
    bindings['check-exact'] = dict(argv=[sys.executable, '-B', '-c', CHECK,
        '{artifact:capture-A:scores}', '{artifact:capture-B:scores}', '{run}/report.json'])
    write(root/'bindings.json', bindings)
    bind_plan(root/'template.json', root/'bindings.json', root/'plan.json')


def acceptance_digest(gate):
    # Preserve all metrics, thresholds, coverage, noise and exact checks.
    # Only paths into temporary run directories vary between executions.
    doc = read(Path(gate['outputs']['acceptance']['path']))
    if not doc['checks'] or not doc['exact'] or doc['unavailable']:
        raise ValueError('Synthetic fixture lost coverage')
    for row in doc['checks'] + doc['exact']:
        row.pop('report', None)
    return hashlib.sha256(json.dumps(doc, sort_keys=True, allow_nan=False).encode()).hexdigest()


def cli(root, expected, enc, agent_output):
    prepare(root, expected, 'varying')
    results = {}
    previous = 0
    for label, mode in [('first','run'), ('inspect','status'), ('resume','run')]:
        args = [sys.executable, '-B', '-m', 'tools.workflow', mode,
                '--plan', str(root/'plan.json'), '--workspace', str(root/'ws')]
        if mode == 'run':
            args.extend(['--jobs', '2'])
        if agent_output:
            args.extend(['--summary'] if mode == 'status' else ['--output', str(root/f'{label}.json')])
        start = time.perf_counter()
        result = subprocess.run(args, capture_output=True, text=True, timeout=60)
        elapsed = time.perf_counter() - start
        if result.returncode != int(expected == 'fail'):
            raise RuntimeError((result.stderr + result.stdout)[-1200:])
        doc = json.loads(result.stdout)
        history = read(root/'ws/state.json')['history']
        new = [s['stage'] for s in history[previous:]]
        previous = len(history)
        gate = next(s for s in reversed(history) if s['stage'] == 'acceptance')
        route = 'deliver' if expected == 'pass' else 'diagnose'
        if gate['verdict'] != expected or gate['route'] != route or (mode == 'status' and new):
            raise ValueError('Unexpected verdict, route or non-read-only inspection')
        if doc['status'] != ('completed' if expected == 'pass' else 'needs_action'):
            raise ValueError('Unexpected workflow status')
        if agent_output:
            if [(r['verdict'], r['route']) for r in doc['acceptance']] != [(expected, route)]:
                raise ValueError('Summary disagrees with the verified acceptance gate')
            if mode == 'run':
                full = read(root/f'{label}.json')
                if full['status'] != doc['status'] or full['attempts'] != doc['attempts']:
                    raise ValueError('Summary disagrees with the saved workflow report')
        # Replace the variable directory prefix to compare different checkout locations.
        canonical = result.stdout.replace(str(root), '/case').replace(str(REPO), '/repo')
        results[label] = dict(seconds=round(elapsed, 4), stdout_tokens=len(enc.encode_ordinary(result.stdout)),
            normalized_stdout_tokens=len(enc.encode_ordinary(canonical)), commands=len(new),
            acceptance_sha256=acceptance_digest(gate), stages=new, verdict=gate['verdict'], route=gate['route'])
    if len({step['acceptance_sha256'] for step in results.values()}) != 1:
        raise ValueError('Numerical acceptance changed on resume')
    return results


def controller(root, timing):
    prepare(root, 'fail', timing, controller=True)
    cfg = dict(plan='plan.json', agent_argv=[sys.executable, '-B', '-c', 'pass', '{prompt}'],
               agent_stages=['acceptance'], completion_stage='acceptance', max_calls=4, budget_seconds=60)
    write(root/'config.json', cfg)
    start = time.perf_counter()
    result = continue_case(root/'config.json', root/'controller')
    elapsed = time.perf_counter() - start
    history = read(root/'controller/native/state.json')['history']
    repeats = [s for s in history if s['stage'] == 'capture-A-repeat']
    packets = {s['outputs']['packet']['identity']['sha256'] for s in repeats}
    verdicts = [s['verdict'] for s in history if s['stage'] == 'acceptance']
    if len(packets) != 1 or set(verdicts) != {'fail'}:
        raise ValueError('Inconsistent repeat capture or acceptance')
    return dict(seconds=round(elapsed, 4), mock_agent_calls=result['calls'], commands=len(history),
                repeats=len(repeats), acceptance_runs=len(verdicts), verdict='fail',
                packet_sha256=next(iter(packets)), stop=result['reason'])


def git(*args):
    return subprocess.check_output(['git', *args], text=True).strip()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--agent-output', action='store_true', help='use --output for runs and --summary for status')
    parser.add_argument('--trials', type=int, default=3)
    args = parser.parse_args()
    if args.output.exists() or args.trials < 1:
        parser.error('Provide a fresh result path and a positive trial count')
    if git('status','--porcelain','--untracked-files=no'):
        parser.error('Use a checkout without tracked modifications for commit-level comparisons')
    enc = tiktoken.get_encoding('o200k_base')
    report = dict(agent_output=args.agent_output, commit=git('rev-parse','HEAD'), benchmark_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        python=platform.python_version(), system=platform.system(), machine=platform.machine(),
        numpy=np.__version__, tiktoken=tiktoken.__version__, encoding=enc.name,
        scope='Synthetic CPU captures, real comparison and acceptance, no-op model client. Tokens cover CLI stdout only.',
        normalization='Replace case and repo path prefixes with /case and /repo before tokenization.',
        trials=[], median={})
    guides = ('numericbridge/SKILL.md', 'numericbridge/references/workflow.md',
              'numericbridge/references/request.md', 'numericbridge/references/stage-setup-compare.md',
              'numericbridge/references/stage-deliver-contribute.md')
    report['guide_tokens'] = {path: len(enc.encode_ordinary((REPO/'skills'/path).read_text())) for path in guides}
    for _ in range(args.trials):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp).resolve()
            trial = {}
            for verdict in ['pass','fail']:
                for step, values in cli(base/verdict, verdict, enc, args.agent_output).items():
                    trial[f'{verdict}_{step}'] = values
            for timing in ['stable','varying']:
                trial[timing] = controller(base/timing, timing)
            if trial['stable']['packet_sha256'] != trial['varying']['packet_sha256']:
                raise ValueError('Control and experiment capture contents differ')
            report['trials'].append(trial)
    for name, values in report['trials'][0].items():
        report['median'][name] = {key: statistics.median(t[name][key] for t in report['trials'])
                                  for key, value in values.items() if isinstance(value,(int,float))}
    write(args.output, report)
    print(json.dumps(report['median'], indent=2))


if __name__ == '__main__':
    main()
