"""Cross-check controller decisions with real local tasks and deterministic mock clients.

Run this same file from each measured checkout with Python 3.12, NumPy and tiktoken.
No network, model or accelerators required once o200k_base is cached. Use the
default policy on any revision and parallel or single on revisions supporting them.
"""
import argparse
import hashlib
import json
from pathlib import Path
import platform
import statistics
import sys
from tempfile import TemporaryDirectory
import time

import numpy as np
import tiktoken

# Import the *same* synthetic fixture on every checkout. Its workflow imports
# resolve to the current repository, including when this file lives elsewhere.
from benchmark_workflow import REPO, acceptance_digest, git, prepare, read, write
from tools.continuation import continue_case

CLIENT = """
import json, sys
from pathlib import Path
kind, prompt = sys.argv[1:]
# Both the original and current clients receive one JSON line.
action = next(json.loads(line) for line in prompt.splitlines() if line.startswith('{'))
if action['stage'] == 'B':
    if kind in ('siblings', 'repair') or (kind == 'second_try' and Path('seen').exists()):
        Path('B').write_text('true')
    Path('seen').touch()
print('done')
"""

NATIVE = """
from pathlib import Path
import sys
kind, name, path = sys.argv[1:]
if kind == 'transient' and name == 'A' and not Path('seen').exists():
    Path('seen').touch()
    sys.exit(75)
Path(path).write_text(Path(name).read_text())
"""

SCENARIOS = ('pass', 'fail', 'repair', 'siblings', 'second_try', 'transient')


def fixture(root, kind):
    if kind in ('pass', 'fail'):
        prepare(root, kind, 'varying', controller=True)
        return 'acceptance', ['acceptance']
    root.mkdir()
    stages = []
    for name in ('A', 'B', 'gate'):
        fail = (name == 'A' and kind == 'siblings') or (name == 'B' and kind != 'transient')
        (root / name).write_text('false' if fail else 'true')
        stages.append(dict(id=name, skill='framework-adapt', timeout=5, inputs=[name],
                           depends_on=['A', 'B'] if name == 'gate' else [],
                           argv=[sys.executable, '-B', '-c', NATIVE, kind, name, '{run}/check'],
                           outputs=dict(out='check'), checks=[dict(output='out', pointer='', equals=True)]))
    write(root / 'plan.json', dict(schema_version=1, id='fixture', budget_seconds=60, stages=stages))
    return 'gate', ['A', 'B']


def measure(root, kind, policy, enc):
    gate, allowed = fixture(root, kind)
    cfg = dict(plan='plan.json', agent_argv=[sys.executable, '-B', '-c', CLIENT, kind, '{prompt}'],
               agent_stages=allowed, completion_stage=gate, max_calls=6, budget_seconds=60)
    if policy != 'default':
        cfg['jobs'] = 2
        if kind == 'transient':
            cfg['retry_exit_codes'] = {'A': [75]}
        if policy == 'single':
            cfg['max_unchanged_calls'] = 1
    write(root / 'config.json', cfg)
    ws = root / 'controller'
    start = time.perf_counter()
    result = continue_case(root / 'config.json', ws)
    elapsed = time.perf_counter() - start
    state = read(ws / 'state.json')
    history = read(ws / 'native/state.json')['history']
    prompts = [read(Path(item['run']) / 'command.json')['argv'][-1] for item in state['history']]
    dispatch = [h['identity']['stage'] for h in state['history']]
    if len(prompts) != result['calls'] or not set(dispatch) <= set(allowed):
        raise ValueError('client count or grant mismatch')
    # A client claiming success can never satisfy a check.
    passed = [s['id'] for s in result['workflow']['stages']]
    completed = result['status'] == 'completed'
    if completed != (gate in passed) or (kind in ('siblings', 'fail') and completed):
        raise ValueError('incorrect terminal decision')
    if kind == 'siblings' and 'B' not in passed:
        raise ValueError('the repairable branch was starved')
    row = dict(ms=round(1000 * elapsed, 2), calls=result['calls'], commands=len(history),
               prompt_tokens=sum(len(enc.encode_ordinary(p)) for p in prompts),
               normalized_tokens=sum(len(enc.encode_ordinary(p.replace(str(root), '/case')
                                     .replace(str(REPO), '/repo'))) for p in prompts),
               state_bytes=(ws / 'state.json').stat().st_size, status=result['status'],
               dispatch=dispatch, verified=sorted(passed), stop=result['reason'])
    if gate == 'acceptance':
        gates = [r for r in history if r['stage'] == gate]
        checks = {acceptance_digest(r) for r in gates}
        if len(checks) != 1 or any(r['verdict'] != kind for r in gates):
            raise ValueError('acceptance drift')
        row.update(acceptance_sha256=checks.pop(), verdict=kind, route=gates[-1]['route'])
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--policy', choices=['default', 'parallel', 'single'], default='default')
    parser.add_argument('--trials', type=int, default=5)
    args = parser.parse_args()
    if args.output.exists() or args.trials < 1 or git('status', '--porcelain', '--untracked-files=no'):
        parser.error('Need a clean checkout, positive trial count and fresh output path')
    enc = tiktoken.get_encoding('o200k_base')
    files = [Path(__file__), Path(__file__).with_name('benchmark_workflow.py')]
    result = dict(commit=git('rev-parse', 'HEAD'), policy=args.policy, python=platform.python_version(),
                  system=platform.system(), machine=platform.machine(), numpy=np.__version__,
                  tiktoken=tiktoken.__version__, encoding=enc.name,
                  scripts={f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in files},
                  scope='CPU fixtures and mock clients. Tokens only count prompts dispatched to the client.',
                  trials=[], median={})
    for _ in range(args.trials):
        with TemporaryDirectory() as folder:
            trial = {k: measure(Path(folder).resolve() / k, k, args.policy, enc) for k in SCENARIOS}
            result['trials'].append(trial)
    for kind in SCENARIOS:
        rows = [t[kind] for t in result['trials']]
        for field in ('status', 'dispatch', 'verified', 'calls', 'commands'):
            if any(r[field] != rows[0][field] for r in rows):
                raise ValueError(f'Unstable {field} in {kind}')
        result['median'][kind] = {k: statistics.median(r[k] for r in rows)
                                  for k, v in rows[0].items() if type(v) in (int, float)}
    write(args.output, result)
    print(json.dumps(result['median'], indent=2))


if __name__ == '__main__':
    main()
