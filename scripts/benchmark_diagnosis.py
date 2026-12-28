"""Measure diagnosis CLI decisions on fixed offline cases across clean checkouts.

Use one copy of this script for every checkout. This runs no model and no
accelerator. Count CLI stdout, including record IDs. Do not count a redundant
next after init, which already returns an action. Keep synthetic transcripts
for independent scoring. Never write case paths or real community data.
"""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import platform
import statistics
import subprocess
import sys
from tempfile import TemporaryDirectory
import time

import tiktoken


def digest(data):
    return hashlib.sha256(data).hexdigest()


def dump(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)


def scalar(**metrics):
    return dict(kind='scalar-metrics', metrics=metrics)


def cases(evaluate):
    scale = scalar(gradient_norm_ratio=2, gradient_cosine=1)
    good = scalar(gradient_norm_ratio=1, gradient_cosine=1)
    noisy = scalar(gradient_norm_ratio=3, gradient_cosine=1)
    scores = scalar(target_logprob_mae=.001, target_logprob_p99=.003)
    losses = dict(kind='scalar-metrics', objective_pairs={'policy': [1, 2], 'aux': [1, 1]})
    exact = dict(kind='exact-checks', checks={'token-ids': False}, missing=[])
    issue = dict(id='example', issues=[dict(id='i', title='layout')], differences=['hardware'])
    defect = dict(case_id='example', issue_id='i', upstream_prs=[dict(url='https://github.com/example/model/pull/1')])
    search = dict(kind='community-search', matches=[], related=[issue, issue], known_defects=[defect])
    examples = {
        'ratio': [('pre', scale), ('post', good)],
        'loss': [('loss', losses), ('scores', scores)],
        'mixed': [('pre', scale), ('post', noisy)],
        'direction': [('pre', scalar(gradient_norm_ratio=2)), ('post', scalar(gradient_cosine=1))],
        'tokens': [('exact', exact)],
        'community': [('dist', scalar(js_mean=.02))],
        'sparse': [('a', scalar(target_logprob_mae=.001, target_logprob_p99=.6)), ('b', scores)],
        'noise': [('pre', noisy)],
        'missing': [('exact', dict(exact, checks={'token-ids': True}, missing=['mask']))],
    }
    for name, rows in examples.items():
        repeat = [(rows[-1][0], 'repeat', noisy)] if name in ('mixed', 'noise') else []
        doc = evaluate(rows, noise=repeat)
        if doc['passed']:
            raise ValueError(f'{name} did not trigger diagnosis')
        files = {'result.json': doc, **dict(rows)}
        if name == 'community':
            files['search.json'] = search
        yield name, files
    fault = dict(failure_class='index_out_of_bounds', evidence='index 24 at capacity 24')
    trigger = dict(kind='native_failure', evidence='original', reproduction='reproduction')
    yield 'native', {'trigger.json': trigger, 'original': fault, 'reproduction': fault}


def score(name, first, after):
    """Fixed evidence and next-action checks, not a general diagnosis accuracy metric."""
    h = first['hypothesis']
    data, cause = h['evidence'], h['statement']
    if name in ('ratio', 'mixed'):
        correct = data.get('norm_ratio') == 2 and 'scaling' in cause
    elif name == 'loss':
        correct = data.get('objective_rel') == .5 and 'loss reduction' in cause
    elif name == 'direction':
        correct = 'gradient_cosine' in h['check'] and 'scaling' not in cause
    elif name == 'tokens':
        correct = 'tokenizer' in h['check'] and data.get('name') == 'token-ids'
    elif name == 'community':
        correct = ('https://github.com/example/model/pull/1' in data.get('upstream_prs', [])
                   and 'existing_upstream_pr' in h['check'])
    elif name == 'sparse':
        correct = 'localized error' in cause and data[0]['p99_over_mae'] == 600
    else:
        correct = cause == {'noise': 'run-to-run nondeterminism', 'missing': 'missing or unavailable comparison',
                            'native': 'index or capacity overflow'}[name]
    expected = {'tokens': 'recompare', 'missing': 'recompare', 'noise': 'recompare', 'native': 'repair'}
    if name in expected:
        routed = after['action'] == expected[name]
    else:
        expected_next = 'run-to-run nondeterminism' if name == 'mixed' else 'broad numerical difference'
        routed = after['action'] == 'check' and after['hypothesis']['statement'] == expected_next
    return dict(first_ok=correct, next_ok=routed)


def measure(root, scripts, name, files, mode, enc):
    root.mkdir()
    for file, doc in files.items():
        (root / file).write_text(dump(doc))
    options = ['--community', 'search.json'] if 'search.json' in files else []
    reports = [k for k in files if k not in ('search.json', 'result.json', 'trigger.json', 'reproduction')]
    for label in reports:
        options.extend(['--report', label])
    native = name == 'native'
    trigger = ['--native-failure', 'trigger.json'] if native else ['--acceptance', 'result.json']
    events, times = [], []

    def invoke(command, *args):
        tool = 'triage.py' if command == 'triage' else 'diagnosis_state.py'
        prefix = [] if command == 'triage' else [command, '--state', 'state.json']
        start = time.perf_counter_ns()
        out = subprocess.check_output([sys.executable, '-IB', str(scripts / tool), *prefix, *args], cwd=root)
        times.append(time.perf_counter_ns() - start)
        events.append(out.decode())
        return events[-1]

    if mode == 'compact':
        first = json.loads(invoke('start', *trigger, *options))
    else:
        invoke('triage', *([] if native else trigger), *options, '--output', 'triage.json')
        first = json.loads(invoke('init', *trigger, '--triage', 'triage.json'))
    if first['action'] != 'check' or first['hypothesis']['id'] != 'H1':
        raise ValueError(f'unexpected initial action for {name}')
    label = ('primary_cause_confirmed' if native else 'config_mismatch'
             if name in ('tokens', 'noise', 'missing') else 'ruled_out')
    args = ['--hypothesis', 'H1', '--label', label, '--finding', 'synthetic control', '--evidence', reports[0]]
    if mode == 'compact':
        after = json.loads(invoke('record', '--next', *args))
    else:
        invoke('record', *args)
        after = json.loads(invoke('next'))
    state = json.loads((root / 'state.json').read_bytes())
    if len(state['checks']) != 1 or state['checks'][0]['label'] != label:
        raise ValueError('lost check history')
    if not native and state['trigger']['verdict'] != files['result.json']['verdict']:
        raise ValueError('changed verdict')
    return dict(**score(name, first, after), input_sha256=digest(dump(files).encode()),
                verdict=state['trigger'].get('verdict'), commands=len(events),
                stdout_tokens=sum(len(enc.encode_ordinary(e)) for e in events),
                ms=round(sum(times) / 1e6, 3), events=events)


def git(repo, *args):
    return subprocess.check_output(['git', *args], cwd=repo, text=True).strip()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline', type=Path, required=True)
    parser.add_argument('--candidate', type=Path, required=True)
    parser.add_argument('--trials', type=int, default=6)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or args.trials < 1:
        parser.error('use a fresh output file and a positive trial count')
    enc = tiktoken.get_encoding('o200k_base')
    variants = {'baseline': (args.baseline, 'legacy'), 'split': (args.candidate, 'legacy'),
                'compact': (args.candidate, 'compact')}
    data = dict(script_sha256=digest(Path(__file__).read_bytes()), python=platform.python_version(),
                machine=platform.machine(), system=platform.system(), tiktoken=tiktoken.__version__,
                encoding=enc.name, variants={})
    fixtures = {}
    for key, (repo, mode) in variants.items():
        if git(repo, 'status', '--porcelain'):
            parser.error('need clean worktrees')
        source = repo.resolve() / 'skills/precision-compare/scripts/acceptance.py'
        spec = importlib.util.spec_from_file_location('acceptance', source)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        fixtures[key] = dict(cases(module.evaluate))
        if fixtures[key] != fixtures['baseline']:
            raise ValueError('acceptance inputs or outputs changed')
        data['variants'][key] = dict(commit=git(repo, 'rev-parse', 'HEAD'), mode=mode, trials=[], events={})
    order = list(variants)
    for i in range(args.trials):
        for position, key in enumerate(order, start=1):
            repo, mode = variants[key]
            group = data['variants'][key]
            rows = {}
            with TemporaryDirectory() as folder:
                for name, files in fixtures[key].items():
                    row = measure(Path(folder) / name, repo.resolve() / 'skills/precision-repair/scripts',
                                  name, files, mode, enc)
                    events = row.pop('events')
                    if group['events'].setdefault(name, events) != events:
                        raise ValueError('unstable CLI transcript')
                    rows[name] = row
            totals = {k: round(sum(row[k] for row in rows.values()), 3)
                      for k in ('ms', 'commands', 'stdout_tokens', 'first_ok', 'next_ok')}
            group['trials'].append(dict(position=position, cases=rows, totals=totals))
        order = order[1:] + order[:1]
        print('completed block', i + 1, flush=True)
    for key, group in data['variants'].items():
        group['median'] = {k: statistics.median(t['totals'][k] for t in group['trials']) for k in totals}
        print(key, group['median'])
    with args.output.open('x') as stream:
        json.dump(data, stream, indent=2, allow_nan=False)
        stream.write('\n')


if __name__ == '__main__':
    main()
