"""Compare saved-array diagnosis across three clean checkouts. No models or devices.

One seeded CPU chain per scenario. All arms receive the same ledger and tensors.
Times include CLI subprocesses only. Verify the initial and post-intervention
FP32 endpoints separately. Keep full CLI transcripts for independent accounting.
"""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import platform
import random
import shlex
import shutil
from statistics import median
import subprocess
import sys
from tempfile import TemporaryDirectory
import time

import numpy as np
import tiktoken


SEED = 2731
# Length, sign errors (layer, channel start), budget, expected executions, terminal action.
CASES = {
    'first': (2, [(1, 0)], 2, 1, 'local_source_candidate'),
    'four': (4, [(0, 0)], 4, 4, 'local_source_candidate'),
    'masked-alias': (6, [(1, 0)], 5, 5, 'local_source_candidate'),
    'residual': (6, [(0, 0), (3, 8)], 6, 3, 'local_source_candidate'),
    'deep': (12, [(0, 0)], 12, 12, 'local_source_candidate'),
    'budget': (8, [(1, 0)], 3, 3, 'summarize'),
    'unstable': (5, [(0, 0)], 5, 2, 'replay_invalid'),
    'quiet-branch': (4, [(3, 0)], 4, 1, 'not_reproduced'),
    'in-flight': (3, [(0, 0)], 3, 0, 'reconcile_running'),
    'native-first': (3, [(0, 0)], 3, 0, 'run_check'),
}
PROP = 'propagation_candidate'
LOCAL = 'local_source_candidate'


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def encode(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def pin(repo):
    def git(*args):
        return subprocess.check_output(['git', '-C', str(repo), *args], text=True).strip()
    require(not git('status', '--porcelain'), 'need clean worktrees')
    return git('rev-parse', 'HEAD')


def module(path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def layer(value, index, faults):
    # Signed permutation. Both implementations preserve norm, including on replay.
    y = np.roll(value, index % 3 + 1, axis=1)
    if index in faults:
        first = faults[index]
        y[:, first:first+4] *= -1
    return y


def forward(x, length, faults):
    values = [x]
    for i in range(length):
        values.append(layer(values[-1], i, faults))
    return values


def endpoint(repo, a, b):
    compare = repo / 'skills/precision-compare/scripts'
    gate = module(compare / 'acceptance.py')
    criterion = gate.criterion_sha256(dtype='fp32', require_numeric=True)
    with TemporaryDirectory() as folder:
        np.savez(Path(folder) / 'a.npz', grad=a)
        np.savez(Path(folder) / 'b.npz', grad=b)
        subprocess.check_output([sys.executable, '-IB', str(compare / 'array_compare.py'),
                                 'a.npz', 'b.npz', '--metrics', '--output', 'result.json'], cwd=folder)
        report = json.loads((Path(folder) / 'result.json').read_bytes())
    coverage = report['coverage']
    require(coverage['compared_elements'] == a.size, 'missing endpoint elements')
    inventory = all(coverage[k] == 1 for k in ('expected_arrays', 'paired_arrays', 'compared_arrays',
                                               'side_a_arrays', 'side_b_arrays'))
    exact = dict(kind='exact-checks', checks={'inventory': inventory, 'valid_counts': len(a) == len(b)}, missing=[])
    decision = gate.evaluate([('gradient', report | dict(stage='gradients')), ('exact', exact)],
                             dtype='fp32', require_numeric=True)
    return dict(criterion=criterion, acceptance=decision, elements=a.size)


def fixture(root, case, repos):
    length, defects, cap, _, expected = CASES[case]
    faults = dict(defects)
    rng = np.random.default_rng(SEED + list(CASES).index(case))
    x = rng.choice([-1., 1.], (32, 16)).astype(np.float32)
    mask = np.ones(len(x), dtype=bool)
    if case == 'masked-alias':
        mask[::4] = False
    a, b = forward(x, length, {}), forward(x, length, faults)
    original, intervention = [], []
    for repo in repos.values():
        original.append(endpoint(repo, a[-1][mask], b[-1][mask]))
        if expected == LOCAL:
            # One targeted change on the original chain. With two errors the endpoint still fails.
            changed = {i: col for i, col in faults.items() if i != max(faults)}
            intervention.append(endpoint(repo, a[-1][mask], forward(x, length, changed)[-1][mask]))
    require(all(r == original[0] and r['acceptance']['verdict'] == 'fail' for r in original), 'initial gate')
    require(all(r == intervention[0] and r['criterion'] == original[0]['criterion']
                and r['acceptance']['verdict'] == ('fail' if case == 'residual' else 'pass')
                for r in intervention), 'post-intervention gate')
    (root / 'acceptance.json').write_bytes(encode(original[0]['acceptance']))
    checks = []
    # Inspect downstream to upstream. The quiet branch samples only before the defect.
    for i in reversed(range(length - int(case == 'quiet-branch'))):
        key = f'b{i}'
        file = key + '.npz'
        values = dict(x=a[i], y=b[i], aa=layer(a[i], i, {}), ab=layer(b[i], i, {}),
                      ba=layer(a[i], i, faults), bb=layer(b[i], i, faults),
                      left=a[i+1], right=b[i+1], mask=mask)
        if case == 'unstable' and i == length - 2:
            values['right'] = -values['right']
        np.savez(root / file, **values)
        ref = lambda k: file + ':' + k
        spec = dict(inputs=dict(xT=ref('x'), xI=ref('y')), mask=ref('mask'),
                    outputs={k: ref(v) for k, v in zip(('T(xT)', 'T(xI)', 'I(xT)', 'I(xI)'),
                                                       ('aa', 'ab', 'ba', 'bb'))},
                    self=dict(T=[ref('aa'), ref('left')], I=[ref('bb'), ref('right')]))
        name = key + '.json'
        (root / name).write_bytes(encode(spec))
        check = dict(id=key, kind='offline', phase='planned', estimated_accelerator_seconds=0,
                     fingerprint=sha(encode(spec) + (root / file).read_bytes()), cross_replay=name,
                     question='Local signature at ' + key + '?', on_match='Check FP64', on_mismatch='Trace upstream',
                     depends_on=[checks[-1]['id']] if checks else [])
        checks.append(check)
        if case == 'masked-alias' and i == length - 1:
            checks.append(check | dict(id='reuse'))
    if case in ('in-flight', 'native-first'):
        job = dict(id='capture', kind='native', phase='planned', estimated_accelerator_seconds=12,
                   question='Pilots agree?', fingerprint=sha(b'pilot'), on_match='Proceed', on_mismatch='Check pilot')
        if case == 'in-flight':
            job.update(phase='running', job_receipt='pilot.json')
        checks.insert(0, job)
    ledger = dict(schema_version=1, trigger=dict(verdict='fail', evidence='acceptance.json'),
                  accelerator_seconds_limit=12, check_limit=cap, checks=checks)
    (root / 'plan.json').write_bytes(encode(ledger))
    return dict(original=original[0], intervention=intervention[0] if intervention else None,
                inputs={p.name: sha(p.read_bytes()) for p in root.iterdir()}, plan=ledger)


def measure(root, case, repo, arm, enc, fixture):
    scripts = repo / 'skills/precision-repair/scripts'
    calls = []
    times = []
    progress = root / 'progress.json'
    ledger = json.loads((root / 'plan.json').read_bytes())

    def invoke(tool, *args, resume=False):
        cmd = [sys.executable, '-IB', str(scripts / tool), *args]
        start = time.perf_counter_ns()
        raw = subprocess.check_output(cmd, cwd=root, text=True)
        ns = time.perf_counter_ns() - start
        if resume:
            return json.loads(raw), ns
        times.append(ns)
        argv = shlex.join(['python', '-IB', 'scripts/' + tool, *args])
        calls.append(dict(argv=argv, stdout=raw, argv_tokens=len(enc.encode_ordinary(argv)),
                          stdout_tokens=len(enc.encode_ordinary(raw))))
        return json.loads(raw)

    resume_ns = None
    if arm == 'automatic':
        args = ['replay_round.py', '--input', 'plan.json', '--state', 'progress.json']
        result = invoke(*args)
        before = progress.read_bytes() if progress.exists() else None
        if before:
            ledger = json.loads(before)
        recorded = result['recorded']
        after, resume_ns = invoke(*args, resume=True)
        require(after == result | dict(recorded=[]) and
                (progress.read_bytes() if progress.exists() else None) == before, 'resume changed progress')
        stop = result['reason'] if result['action'] == 'review' else result['action']
    else:
        recorded = []
        summary = ['--summary'] if arm == 'summary' else []
        while True:
            name = 'progress.json' if recorded else 'plan.json'
            result = invoke('diagnostic_round.py', 'round', '--input', name, *summary)
            if result['action'] != 'run_check':
                stop = result['action']
                break
            row = next(r for r in ledger['checks'] if r['id'] == result['check_id'])
            if 'cross_replay' not in row:
                stop = 'run_check'
                break
            target = row['id'] + '-result.json'
            event = invoke('replay.py', 'cross', '--spec', row['cross_replay'], '--output', target)
            report = json.loads((root / target).read_bytes())
            label = event['label']
            require(label == report['label'], 'stdout differs from full replay')
            recorded.append(dict(id=row['id'], label=label))
            row.update(phase='finished', outcome={LOCAL: 'match', PROP: 'mismatch'}.get(label, 'inconclusive'),
                       actual_accelerator_seconds=0, evidence=[row['cross_replay']], replay_report=report)
            progress.write_bytes(encode(ledger))
            # The replay already tells the caller to pause. No redundant final CLI.
            if label != PROP:
                stop = label
                break
    # Independent of timing, reconcile each final ledger with its own checkout.
    final = module(scripts / 'diagnostic_round.py').next_action(ledger)
    count, expected = CASES[case][-2:]
    require(stop == expected and final['original_verdict'] == 'fail', f'{arm}/{case}: wrong stop {stop}')
    require(final['budget']['checks_finished'] == len(recorded) == count, 'check accounting')
    if arm == 'automatic':
        require(result['budget'] == final['budget'], 'reported budget differs from ledger')
    if expected == LOCAL:
        require(recorded[-1]['id'] == 'b' + str(max(dict(CASES[case][1]))), 'wrong intervention')
    if case == 'masked-alias':
        require(final['reused'] == [dict(id='reuse', source='b5')], 'lost reusable evidence')
    require(all(sha((root / name).read_bytes()) == digest for name, digest in fixture['inputs'].items()),
            'original evidence changed')
    reports = {c['id']: c['replay_report'] for c in ledger['checks'] if 'replay_report' in c}
    require(all(r['label'] == reports[r['id']]['label'] for r in recorded), 'lost replay evidence')
    control = dict(stop=stop, decisions=recorded, reports=reports,
                   **{k: final[k] for k in ('budget', 'original_verdict', 'reused', 'deferred', 'settled')})
    return dict(control=control, calls=calls), dict(times_ns=times, resume_ns=resume_ns)


def run(repos, trials, enc):
    arms = dict(repos, summary=repos['split'], automatic=repos['split'])
    modes = list(arms)
    cases, runs = {}, []
    with TemporaryDirectory() as folder:
        root = Path(folder)
        for case in CASES:
            directory = root / case
            directory.mkdir()
            cases[case] = dict(fixture=fixture(directory, case, repos), events={})

        for n in range(trials):
            order = list(enumerate(CASES))
            random.Random(SEED + n).shuffle(order)
            block = []
            for i, case in order:
                row = cases[case]
                offset = (n + i) % len(modes)
                for arm in modes[offset:] + modes[:offset]:
                    with TemporaryDirectory() as temp:
                        directory = shutil.copytree(root / case, Path(temp) / 'case')
                        facts, timing = measure(directory, case, arms[arm], arm, enc, row['fixture'])
                    require(row.setdefault('control', facts['control']) == facts['control'],
                            f'{case}/{arm}: decision, budget, gate or metrics differ')
                    require(row['events'].setdefault(arm, facts['calls']) == facts['calls'], 'unstable transcript')
                    block.append(dict(case=case, arm=arm, **timing))
            runs.append(block)
            print('completed block', n + 1, flush=True)
    summary = {}
    for arm in modes:
        events = [event for row in cases.values() for event in row['events'][arm]]
        walls = [sum(sum(item['times_ns']) for item in block if item['arm'] == arm) / 1e6 for block in runs]
        summary[arm] = dict(block_ms=walls, median_ms=median(walls), commands=len(events),
                            stdout_tokens=sum(event['stdout_tokens'] for event in events),
                            argv_tokens=sum(event['argv_tokens'] for event in events))
    return dict(cases=cases, runs=runs, summary=summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('baseline', 'previous', 'candidate', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--trials', type=int, default=5)
    args = parser.parse_args()
    require(not args.output.exists() and args.trials >= 1, 'use fresh output and positive trials')
    repos = dict(baseline=args.baseline.resolve(), previous=args.previous.resolve(), split=args.candidate.resolve())
    versions = {arm: pin(repo) for arm, repo in repos.items()}
    enc = tiktoken.get_encoding('o200k_base')
    result = run(repos, args.trials, enc)
    require(versions == {arm: pin(repo) for arm, repo in repos.items()}, 'checkouts changed')
    result.update(commits=versions, trials=args.trials, seed=SEED, script_sha256=sha(Path(__file__).read_bytes()),
                  python=platform.python_version(), system=platform.system(), machine=platform.machine(),
                  numpy=np.__version__, encoding=enc.name, tiktoken=tiktoken.__version__)
    with args.output.open('x') as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write('\n')
    print(json.dumps(result['summary'], indent=2))


if __name__ == '__main__':
    main()
