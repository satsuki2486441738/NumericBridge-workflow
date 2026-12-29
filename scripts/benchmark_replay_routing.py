"""Rotate seven diagnosis interfaces over the same CPU fixtures, including a shared-process control.

Run with python -B -m scripts.benchmark_replay_routing from the candidate checkout.
Measure CLI processes only. Count stdout, normalized commands and the group manifest
separately. Reconcile every ledger, saved metric and resume before comparing timings.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import platform
import shlex
import shutil
from statistics import median
import subprocess
import sys
from tempfile import TemporaryDirectory
import time

import numpy as np
import tiktoken

from . import benchmark_replay_round as bench
from .benchmark_replay_round import CASES, encode, module, pin, require, sha


# This control gives the previous release the same amortized imports and
# input manifest as batch. No changes to the previous scheduler or reports.
SHARED = """import importlib.util, json, sys
spec = importlib.util.spec_from_file_location('runner', sys.argv[1])
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)
with open(sys.argv[2]) as stream:
    doc = json.load(stream)
reports = {name: runner.run(name+'/'+doc['input'], name+'/'+doc['state']) for name in doc['directories']}
print(json.dumps(dict(cases=reports), separators=(',', ':'), ensure_ascii=False, allow_nan=False))
"""
ARMS = {'baseline': 'baseline', 'previous': 'previous', 'legacy': 'candidate',
        'auto': 'candidate', 'shared': 'previous', 'batch': 'candidate', 'compact': 'candidate'}
GROUPED = ('shared', 'batch', 'compact')


def invoke(enc, root, tools, arm):
    grouped = arm in GROUPED
    args = ['--batch', 'cases.json'] if grouped else ['--input', 'plan.json', '--state', 'progress.json']
    if arm == 'auto':
        args.append('--auto')
    if arm == 'compact':
        args.append('--compact')
    prefix = ['shared.py'] if arm == 'shared' else []
    if prefix:
        args = ['cases.json']
    cmd = [sys.executable, '-IB', *prefix, str(tools / 'replay_round.py'), *args]
    argv = shlex.join(['python', '-IB', *prefix, 'scripts/replay_round.py', *args])
    start = time.perf_counter_ns()
    stdout = subprocess.check_output(cmd, cwd=root, text=True)
    ns = time.perf_counter_ns() - start
    return dict(argv=argv, stdout=stdout, argv_tokens=len(enc.encode_ordinary(argv)),
                stdout_tokens=len(enc.encode_ordinary(stdout))), ns


def inspect(root, case, evidence, scheduler, reply, compact, resumed):
    state = root / 'progress.json'
    plan = json.loads((state if state.exists() else root / 'plan.json').read_bytes())
    final = scheduler.next_action(plan)
    rows = [r for r in plan['checks'] if 'replay_report' in r]
    reports = {r['id']: r['replay_report'] for r in rows}
    decisions = [dict(id=k, label=v['label']) for k, v in reports.items()]
    count, expected = CASES[case][-2:]
    stop = reply['reason'] if reply['action'] == 'review' else reply['action']
    require(stop == expected and len(rows) == count and state.exists() == bool(count), 'wrong stop or charge')
    reference = scheduler.summary(final)
    for key in set(reference) - {'reused', 'deferred'}:
        require(reply.get(key) == reference[key], 'changed decision: ' + key)
    require(reply.get('reused', []) == reference['reused'], 'changed reuse')
    count = 0 if resumed else count
    if compact:
        mode = 'summary' if count == 0 else 'single' if count == 1 else 'chain'
        require(reply['mode'] == mode and reply.get('added') == (count if count > 1 else None), 'wrong mode')
        waiting = Counter(r['reason'] for r in reference['deferred'] if r['reason'] in ('budget', 'pending_dependency'))
        blockers = [r for r in reference['deferred'] if r['reason'] not in waiting]
        require(reply.get('waiting', {}) == waiting and reply.get('deferred', []) == blockers, 'lost blockers')
        if count and reply['action'] != 'review':
            require(reply['last_propagation'] == decisions[-1]['id'], 'lost final boundary')
    else:
        require(reply['recorded'] == ([] if resumed else decisions), 'new or missing checks')
        require(reply['deferred'] == reference['deferred'], 'changed deferrals')
    for name, stamp in evidence['inputs'].items():
        require(sha((root / name).read_bytes()) == stamp, 'changed input: ' + name)
    return dict(stop=stop, decisions=decisions, reports=reports,
                **{k: final[k] for k in ('budget', 'original_verdict', 'reused', 'deferred', 'settled')})


def measure(root, cases, repo, arm, enc):
    tools = repo / 'skills/precision-repair/scripts'
    calls, repeat, timings, resumed = [], [], [], []
    controls = {}
    if arm == 'baseline':
        for name, row in cases.items():
            facts, elapsed = bench.measure(root / name, name, repo, arm, enc, row['fixture'])
            calls.extend(dict(event, case=name) for event in facts['calls'])
            timings.extend(elapsed['times_ns'])
            controls[name] = facts['control']
    else:
        scheduler = module(tools / 'diagnostic_round.py')
        groups = [None] if arm in GROUPED else list(cases)
        for key in groups:
            folder = root if key is None else root / key
            names = list(cases) if key is None else [key]
            before = {}
            for resume, events, times in [(False, calls, timings), (True, repeat, resumed)]:
                event, ns = invoke(enc, folder, tools, arm)
                events.append(dict(event, case=key))
                times.append(ns)
                reply = json.loads(event['stdout'])
                results = reply['cases'] if key is None else {key: reply}
                require(list(results) == names, 'case routing')
                for name, item in results.items():
                    if arm == 'compact':
                        common = reply.get('budget_per_case', {})
                        require(not set(common).intersection(item['budget']), 'overlapping budget')
                        item['budget'].update(common)
                        if item.get('reason') in reply.get('next_by_reason', {}):
                            require(item['action'] == 'review' and 'next' not in item, 'ambiguous advice')
                            item['next'] = reply['next_by_reason'][item['reason']]
                    path = root / name / 'progress.json'
                    content = path.read_bytes() if path.exists() else None
                    require(before.setdefault(name, content) == content, 'resume rewrote progress')
                    result = inspect(root / name, name, cases[name]['fixture'], scheduler, item,
                                     arm in ('auto', 'batch', 'compact'), resume)
                    require(controls.setdefault(name, result) == result, 'resume changed evidence')
    for name, check in controls.items():
        require(cases[name].setdefault('control', check) == check, f'{arm}/{name}: decision or metrics differ')
    return dict(calls=calls, repeat=repeat), dict(times_ns=timings, resume_ns=resumed)


def run(repos, trials, enc):
    cases, events, blocks = {}, {}, []
    manifest = dict(schema_version=1, directories=list(CASES), input='plan.json', state='progress.json')
    with TemporaryDirectory() as folder:
        parent = Path(folder)
        inputs = parent / 'inputs'
        inputs.mkdir()
        for name in CASES:
            path = inputs / name
            path.mkdir()
            cases[name] = dict(fixture=bench.fixture(path, name, repos))
        (inputs / 'cases.json').write_bytes(encode(manifest))
        (inputs / 'shared.py').write_text(SHARED, encoding='utf-8')
        order = list(ARMS)
        for index in range(trials):
            block = {}
            for arm in order:
                with TemporaryDirectory(dir=parent) as target:
                    root = shutil.copytree(inputs, Path(target) / 'round')
                    trace, timing = measure(root, cases, repos[ARMS[arm]], arm, enc)
                require(events.setdefault(arm, trace) == trace, f'{arm}: output changed')
                block[arm] = timing
            blocks.append(block)
            order = order[1:] + order[:1]
            print('completed block', index + 1, flush=True)
    totals = {}
    for name, trace in events.items():
        times = [sum(block[name]['times_ns']) / 1e6 for block in blocks]
        totals[name] = dict(median_ms=median(times), commands=len(trace['calls']),
                            stdout_tokens=sum(c['stdout_tokens'] for c in trace['calls']),
                            argv_tokens=sum(c['argv_tokens'] for c in trace['calls']),
                            manifest_tokens=len(enc.encode_ordinary(encode(manifest).decode()))
                            if name in GROUPED else 0)
    return dict(cases=cases, events=events, blocks=blocks, summary=totals, manifest=manifest, shared_code=SHARED)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ('baseline', 'previous', 'candidate', 'output'):
        parser.add_argument('--' + k, required=True, type=Path)
    parser.add_argument('--trials', type=int, default=7)
    args = parser.parse_args()
    require(not args.output.exists() and args.trials >= 1, 'use a fresh output and positive trials')
    repos = {name: getattr(args, name).resolve() for name in ('baseline', 'previous', 'candidate')}
    versions = {name: pin(repo) for name, repo in repos.items()}
    enc = tiktoken.get_encoding('o200k_base')
    report = run(repos, args.trials, enc)
    require(versions == {name: pin(repo) for name, repo in repos.items()}, 'checkouts changed')
    report.update(commits=versions, trials=args.trials, seed=bench.SEED, script_sha256=sha(Path(__file__).read_bytes()),
                  fixture_sha256=sha(Path(bench.__file__).read_bytes()), python=platform.python_version(),
                  system=platform.system(), machine=platform.machine(), numpy=np.__version__,
                  encoding=enc.name, tiktoken=tiktoken.__version__)
    with args.output.open('x') as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write('\n')
    print(json.dumps(report['summary'], indent=2))


if __name__ == '__main__':
    main()
