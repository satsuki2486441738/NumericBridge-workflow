"""Compare offline setup and pre-capture parity CLIs across three clean checkouts.

Run from the candidate checkout with Python 3.12 and cached tiktoken o200k_base.
Use --baseline ORIGINAL --previous PREVIOUS --candidate . --trials 10 --output NEW.json.
The synthetic cases keep workloads, comparison stages and parity inputs identical.
Timings cover CLI subprocesses. Token counts cover normalized stdout and argv
separately, excluding all model traffic. No model or device access.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import random
import shlex
from statistics import median
import subprocess
import sys
from tempfile import TemporaryDirectory
import time

import tiktoken

SETUP = [('rl', 'verl', 'cpu'), ('rl', 'TRL', 'paired'), ('rl', 'AReaL', 'cpu'),
         ('inference', 'vLLM', 'paired'), ('sft', 'PyTorch', 'paired')]
PARITY = [('rl', 'OpenRLHF', 'cpu', 'ok'), ('rl', 'verl', 'paired', 'ok'),
          ('rl', 'TRL', 'paired', 'skew'), ('rl', 'slime', 'paired', 'dirty-checkpoint')]
SEED = 4177


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def pin(repo):
    def git(*args):
        return subprocess.check_output(['git', '-C', str(repo), *args], text=True).strip()
    check(not git('status', '--porcelain'), 'benchmark requires clean checkouts')
    return git('rev-parse', 'HEAD')


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, allow_nan=False).encode()).hexdigest()


def bundle(framework, backend, variant):
    fw = framework.lower()
    torch = '2.8.0' if variant == 'skew' else '2.9.0'
    state = dict(status='installed_wheel')
    if variant == 'dirty-checkpoint':
        state = dict(status='git_checkout', commit='a' * 40, dirty=True)
    return dict(kind='environment-parity-input', schema_version=1, backend=backend,
                framework=dict(name=fw, value='1.2.0', status='observed', source='installed-distribution'),
                libraries={fw: '1.2.0', 'torch': torch + '+' + backend, 'peft': '0.16.0'},
                source_state=dict(framework=state),
                checkpoint_sha256=('e' if variant == 'dirty-checkpoint' else 'f') * 64)


def measure(repo, arm, case, enc):
    task, fw, mode, *parity = case
    cpu = mode == 'cpu'
    summary = arm in ('summary', 'merged')
    merged = arm == 'merged'
    with TemporaryDirectory() as temp:
        base = Path(temp).resolve()
        root = base / 'case'
        env = dict(PATH=os.defpath, HOME=temp, PYTHONNOUSERSITE='1', PYTHONHASHSEED='0', PYTHONUTF8='1')
        calls = []

        def normalize(text):
            return text.replace(sys.executable, '<PY>').replace(str(repo), '<REPO>').replace(str(base), '<TEMP>')

        def read(name):
            return json.loads(normalize((root / name).read_text(encoding='utf-8')))

        def invoke(module, args, code=0):
            cmd = [sys.executable, '-B', '-m', 'tools.' + module, *map(str, args)]
            start = time.perf_counter_ns()
            p = subprocess.run(cmd, env=env, cwd=repo, capture_output=True, timeout=30)
            ms = (time.perf_counter_ns() - start) / 1e6
            check(p.returncode == code, f'{arm} {case} {p.stdout} {p.stderr}')
            out = normalize(p.stdout.decode())
            command = normalize(shlex.join(cmd))
            calls.append(dict(command=command, stdout=out, code=code, ms=ms,
                              argv_tokens=len(enc.encode_ordinary(command)), stdout_tokens=len(enc.encode_ordinary(out))))
            return json.loads(out)

        args = ['--case-dir', root, '--model', 'toy', '--framework', fw, '--task', task, '--dtype', 'bf16',
                '--sides', 'ascend-910c' if cpu else 'ascend-910c,nvidia-h100']
        if cpu:
            args += ['--mode', 'cpu-ref', '--param-count', '1000000', '--host-ram-bytes', str(32 * 1024**3)]
        if summary:
            args += ['--summary']
        expected = []
        if parity:
            left, right = base / 'a.json', base / 'b.json'
            left.write_text(json.dumps(bundle(fw, 'cann', 'ok')))
            right.write_text(json.dumps(bundle('transformers' if cpu else fw, 'cpu' if cpu else 'cuda', parity[0])))
            expected = {'ok': [], 'skew': ['torch'], 'dirty-checkpoint': ['side_b:framework', 'checkpoint']}[parity[0]]
            if merged:
                args += ['--parity-a', left, '--parity-b', right]
        output = invoke('bootstrap_case', args, int(merged and bool(expected)))
        if parity and not merged:
            invoke('check_env_parity', ['--side-a', left, '--side-b', right, '--output', root / 'parity.json'],
                   int(bool(expected)))
        report = read('parity.json') if parity else None
        if report:
            if merged:
                check(report.pop('input_sha256') == {k: hashlib.sha256(p.read_bytes()).hexdigest()
                                                     for k, p in [('side_a', left), ('side_b', right)]}, 'parity binding')
                check(output['parity'] == report['status'] and output.get('mismatches', []) == expected, 'parity summary')
                check(('resolve_parity' in output['next']) == bool(expected), 'wrong next action')
            check([r['library'] for r in report['mismatches']] == expected, 'unexpected parity decision')
            check(report['passed'] == (not expected), 'parity pass state')
        plan, req = read('plan.json'), read('request.json')
        todo = [s['id'] for s in plan['stages'] if any(a.startswith('TODO-') for a in s['argv'])]
        check(len(todo) == 4 and output['status'] == 'bootstrapped', 'incomplete setup')
        if arm != 'baseline':
            check(output['runnable'] is False and todo == output['todo'], 'lost readiness')
        required = read('contracts/exact-checks.json')['required_checks']
        recipes = read('recipe-lookup.json')
        hits = {key: [r['id'] for r in side['recipes'] if r['profile'] == req['profile']]
                for key, side in recipes.items()}
        if arm not in ('baseline', 'previous'):
            check(hits == output['recipes'] and all(hits.values()), 'missing or off-profile recipe')
            if task == 'rl':
                check({'action-mask', 'valid-action-count', 'rewards', 'action-positions'} <= set(required), 'RL checks')
            if task != 'inference':
                check(not any(req['recommended_adapters'].values()), 'inference adapter on a training case')
        # Earlier revisions differ in run binding and repeat-cache policy.
        # Record those differences and compare the rest of every stage, including acceptance.
        policy = {}
        for stage in plan['stages']:
            if stage['id'].startswith('capture-'):
                policy[stage['id']] = {k: stage.pop(k) for k in ('bind_run', 'cache') if k in stage}
        invariant = dict(plan=plan, parity=report, request={k: req[k] for k in (
            'model', 'task', 'dtype', 'mode', 'profile', 'sides', 'hardware', 'framework', 'failure_policy', 'completion_goal')})
        stable = dict(invariant_sha256=digest(invariant), capture_policy=policy, recipes=hits, required=required,
                      parity=report['status'] if report else 'pending',
                      stdout_tokens=sum(c['stdout_tokens'] for c in calls), argv_tokens=sum(c['argv_tokens'] for c in calls),
                      calls=[{k: v for k, v in c.items() if k != 'ms'} for c in calls])
        return stable, [c['ms'] for c in calls]


def benchmark(repos, trials, enc):
    arms = dict(repos, summary=repos['full'], merged=repos['full'])
    output = {}
    for name, cases in [('setup', SETUP), ('with_parity', PARITY)]:
        modes = [arm for arm in arms if name == 'with_parity' or arm != 'merged']
        runs, stable, summary = [], {}, {}
        for arm in modes:
            measure(arms[arm], arm, cases[0], enc)
        for n in range(trials):
            order = list(enumerate(cases))
            random.Random(SEED + n).shuffle(order)
            block = {arm: [] for arm in modes}
            for i, case in order:
                key = '-'.join(case)
                offset = (n + i) % len(modes)
                results = stable.setdefault(key, {})
                for arm in modes[offset:] + modes[:offset]:
                    facts, ms = measure(arms[arm], arm, case, enc)
                    check(results.setdefault(arm, facts) == facts, 'unstable setup result')
                    block[arm].append(dict(case=key, ms=ms))
                check(len({r['invariant_sha256'] for r in results.values()}) == 1, 'workload, plan or parity changed')
                check(results['previous']['capture_policy'] == results['summary']['capture_policy'], 'capture policy')
                check(set(results['baseline']['required']) <= set(results['summary']['required']), 'dropped exact checks')
            runs.append(block)
        for arm in modes:
            facts = [r[arm] for r in stable.values()]
            walls = [sum(sum(c['ms']) for c in b[arm]) for b in runs]
            summary[arm] = dict(calls=sum(len(r['calls']) for r in facts), block_ms=walls, median_ms=median(walls),
                                stdout_tokens=sum(r['stdout_tokens'] for r in facts),
                                argv_tokens=sum(r['argv_tokens'] for r in facts))
        output[name] = dict(cases=stable, runs=runs, summary=summary)
        print(name, json.dumps(summary), flush=True)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('baseline', 'previous', 'candidate', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--trials', type=int, default=10)
    args = parser.parse_args()
    check(args.trials > 0 and not args.output.exists(), 'expected positive trials and new output file')
    repos = dict(baseline=args.baseline.resolve(), previous=args.previous.resolve(), full=args.candidate.resolve())
    versions = {key: pin(repo) for key, repo in repos.items()}
    enc = tiktoken.get_encoding('o200k_base')
    runs = benchmark(repos, args.trials, enc)
    check(versions == {key: pin(repo) for key, repo in repos.items()}, 'revision changed during benchmark')
    output = dict(commits=versions, python=platform.python_version(), platform=platform.system() + '-' + platform.machine(),
                  encoding=enc.name, tiktoken=tiktoken.__version__, trials=args.trials, seed=SEED, suites=runs)
    with args.output.open('x', encoding='utf-8') as stream:
        json.dump(output, stream, indent=2, allow_nan=False)
        stream.write('\n')


if __name__ == '__main__':
    main()
