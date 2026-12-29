#!/usr/bin/env python3
"""Advance a trusted diagnostic ledger over saved cross-replay arrays (POSIX).

Call: python scripts/replay_round.py --auto --input round.json --state progress.json
Batch: python scripts/replay_round.py --batch cases.json [--compact]
Input: v1 ledger. For failed numerical acceptance, an offline row with
cross_replay="spec.json" tests whether this boundary is a local-source candidate.
Output: next action and budget. Auto returns summary, single or chain. Omit
--auto for the original numerical-failure interface with all new IDs.
Batch uses auto for independent plans and reports errors by case (exit 2).
Evidence is relative to its ledger, arrays to the spec. Only computations
need NumPy. No subprocesses or native jobs.
"""
import argparse
import fcntl
from functools import cache, partial
import importlib.util
import json
import os
from pathlib import Path
import sys


@cache
def _sibling(name):
    path = Path(__file__).resolve().with_name(name + '.py')
    spec = importlib.util.spec_from_file_location('nb_repair_' + name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


rounds = _sibling('diagnostic_round')


def _digest(doc):
    import hashlib
    payload = json.dumps(doc, sort_keys=True, separators=(',', ':'), allow_nan=False)
    return hashlib.sha256(payload.encode()).hexdigest()


def _hash_stream(stream):
    import hashlib
    h = hashlib.sha256()
    for chunk in iter(lambda: stream.read(1024 * 1024), b''):
        h.update(chunk)
    return h.hexdigest()


def _save(path, ledger, *, create=False):
    session = ledger['replay_session']
    session.pop('checksum', None)
    session['checksum'] = _digest(ledger)
    _sibling('state_io').write(path, ledger, create=create, compact=True)


def _binding(plan, raw):
    import hashlib
    return dict(plan=str(plan), sha256=hashlib.sha256(raw).hexdigest())


def _resume(plan, raw, state):
    ledger = json.loads(state.read_bytes())
    session = ledger['replay_session']
    if session.pop('checksum') != _digest(ledger) or session['binding'] != _binding(plan, raw):
        raise ValueError('ledger or replay progress changed')
    for name, saved in session['files'].items():
        with (plan.parent / name).open('rb') as stream:
            if _hash_stream(stream) != saved:
                raise ValueError('replay evidence changed: ' + name)
    # Older progress could mistake two spellings of one archive member
    # for independent controls. Recheck only consumed, decisive specs.
    if 'member_check' not in session:
        for row in ledger['checks']:
            name = row.get('cross_replay')
            if (name not in session['files'] or 'replay_report' not in row
                    or row.get('outcome') not in ('match', 'mismatch')):
                continue
            path = (plan.parent / name).resolve()
            controls = json.loads(path.read_bytes())['self']
            if any(_sibling('replay')._aliased(controls[side], path.parent) for side in ('T', 'I')):
                raise ValueError('aliased legacy replay control, reconcile check ' + row['id'])
    return ledger


def _start(plan, raw, ledger):
    import hashlib
    trigger = ledger['trigger']
    if trigger.get('verdict') != 'fail':
        raise ValueError('use a fresh plan with failed numerical acceptance')
    path = plan.parent / trigger['evidence']
    data = path.read_bytes()
    gate = json.loads(data)
    if (gate.get('kind') != 'acceptance' or type(gate.get('schema_version')) is not int
            or gate['schema_version'] != 1 or gate.get('verdict') != 'fail' or gate.get('passed') is not False
            or gate.get('route') != 'diagnose' or gate.get('unavailable')
            or any(r.get('result') != 'pass' for r in gate.get('exact', []))
            or not any(r.get('result') == 'fail' for r in gate.get('checks', []))):
        raise ValueError('need numerical failure with comparable captures and no exact mismatch')
    ledger['replay_session'] = dict(binding=_binding(plan, raw), member_check=1,
                                    files={trigger['evidence']: hashlib.sha256(data).hexdigest()})


def _validate_plan(ledger):
    if 'replay_session' in ledger:
        raise ValueError('use the original plan and a separate progress file')
    specs = {}
    for row in ledger['checks']:
        name = row.get('cross_replay')
        if 'cross_replay' in row and (not isinstance(name, str) or not name.strip() or row['kind'] != 'offline'):
            raise ValueError('cross_replay requires an offline check and a spec path')
        if name != specs.setdefault(row['fingerprint'], name):
            raise ValueError('same fingerprint must use the same cross_replay spec')


def _cross(root, name, files):
    """Hash and load from the same open file. Release all arrays between checks."""
    import hashlib

    replay = _sibling('replay')
    spec_path = root / name
    data = spec_path.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    if files.setdefault(name, digest) != digest:
        raise ValueError('replay spec changed')
    base = spec_path.resolve().parent

    def verify(path, stream):
        digest = _hash_stream(stream)
        if files.setdefault(os.path.relpath(path, root), digest) != digest:
            raise ValueError('replay arrays changed')

    return replay.cross_replay(json.loads(data), base, verify=verify)


def _classify(report):
    label = report['label']
    if label == 'local_source_candidate':
        return 'match', label, report['next']
    if label != 'propagation_candidate':
        return 'inconclusive', label, report['next']
    metrics = report['metrics']
    if max(metrics['S_T'], metrics['S_I']) > report['k'] * report['noise_floor']:
        return 'inconclusive', 'mixed_effect', 'separate residual local and propagated effects'
    if 'amplification_supported' in report['labels']:
        return 'mismatch', 'amplification_supported', 'check gain along the measured input difference'
    return 'mismatch', None, None


def _eligible(checks, result):
    if result['action'] == 'run_check' and result['original_verdict'] == 'fail':
        row = checks[result['check_id']]
        if row['kind'] == 'offline' and 'cross_replay' in row and not row.get('after'):
            return row
    return None


def _brief(result, recorded):
    """Keep every actionable exception. Repeated upstream labels stay in the ledger."""
    report = rounds.summary(result)
    count = len(recorded)
    report['mode'] = 'summary' if not count else 'single' if count == 1 else 'chain'
    if count > 1:
        report['added'] = count
    if count and result['action'] != 'review':
        report['last_propagation'] = recorded[-1]['id']
    if not report['reused']:
        del report['reused']
    waiting, blockers = {}, []
    for row in report.pop('deferred'):
        reason = row['reason']
        if reason in ('pending_dependency', 'budget'):
            waiting[reason] = waiting.get(reason, 0) + 1
        else:
            blockers.append(row)
    if waiting:
        report['waiting'] = waiting
    if blockers:
        report['deferred'] = blockers
    return report


def _advance(plan, state, ledger, checks, row, *, resume):
    import numpy  # Check the optional dependency before reserving a check.

    session = ledger['replay_session']
    receipt = os.path.relpath(state, plan.parent)
    recorded = []
    while row is not None:
        # Publish the previous result and next reservation together, before
        # touching any new arrays. A crash leaves at most one in-flight check.
        row.update(phase='running', job_receipt=receipt)
        _save(state, ledger, create=not resume)
        resume = True
        spec = row['cross_replay']
        try:
            report = _cross(plan.parent, spec, session['files'])
            evidence = [spec]
        except (OSError, ValueError, KeyError, TypeError, AttributeError, IndexError, OverflowError) as exc:
            report = dict(kind='replay_error', label='input_error', next='check saved replay inputs', detail=str(exc))
            evidence = [receipt]
        outcome, reason, followup = _classify(report)
        row.pop('job_receipt')
        row.update(phase='finished', outcome=outcome, actual_accelerator_seconds=0, evidence=evidence,
                   replay_report=report)
        recorded.append(dict(id=row['id'], label=report['label']))
        if reason:
            session['review'] = dict(check_id=row['id'], reason=reason, next=followup)
        # Ask again only after new evidence. Promote a single check to a
        # chain only if its result actually unlocks another approved replay.
        try:
            result = rounds.next_action(ledger)
            row = _eligible(checks, result)
        except Exception:
            _save(state, ledger)
            raise
    _save(state, ledger)
    return result, recorded


def run(plan, state, *, auto=False):
    plan, state = Path(plan).resolve(), Path(state).absolute()
    if state.is_symlink() or (state.exists() and state.samefile(plan)):
        raise ValueError('progress must be separate from the input ledger')
    with plan.open('rb') as stream:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        raw = stream.read()
        resume = state.exists()
        ledger = _resume(plan, raw, state) if resume else json.loads(raw)
        result = rounds.next_action(ledger)
        checks = {row['id']: row for row in ledger['checks']}
        row = _eligible(checks, result)
        if not resume:
            _validate_plan(ledger)
            if not auto or row is not None:
                _start(plan, raw, ledger)
        recorded = []
        if row is not None:
            result, recorded = _advance(plan, state, ledger, checks, row, resume=resume)
        return _brief(result, recorded) if auto else dict(rounds.summary(result), recorded=recorded)


_INPUT_ERRORS = (OSError, ValueError, TypeError, KeyError, AttributeError, ImportError)


def _cases(path):
    """Reject shared ledgers, state files and aliases before any case can run."""
    path = Path(path).resolve()
    manifest = json.loads(path.read_bytes())
    rounds._schema(manifest)
    items = manifest.get('cases')
    if 'directories' in manifest:
        directories = manifest['directories']
        if 'cases' in manifest or not isinstance(directories, list):
            raise ValueError('supply either cases or a list of directories')
        files = {k: rounds._text(manifest.get(k), k) for k in ('input', 'state')}
        if any(Path(name).name != name or name == '..' for name in files.values()):
            raise ValueError('use plain input and state filenames with directories')
        items = []
        for name in directories:
            directory = Path(rounds._text(name, 'directory'))
            items.append(dict(id=name, **{k: str(directory / v) for k, v in files.items()}))
    if not isinstance(items, list) or not items:
        raise ValueError('cases must be a nonempty list')
    seen, cases = set(), {}

    def unique(file):
        try:
            info = file.stat()
        except FileNotFoundError:
            identity = file.resolve()
        else:
            identity = (info.st_dev, info.st_ino)
        if identity in seen:
            raise ValueError('every input and state must be distinct: ' + str(file))
        seen.add(identity)

    unique(path)
    for item in items:
        rounds._object(item, 'case')
        name = rounds._text(item.get('id'), 'case.id')
        if name in cases:
            raise ValueError('duplicate case ID: ' + name)
        plan = path.parent / rounds._text(item.get('input'), 'case.input')
        state = path.parent / rounds._text(item.get('state'), 'case.state')
        if state.is_symlink():
            raise ValueError('case.state cannot be a symlink')
        unique(plan)
        unique(state)
        cases[name] = (plan, state)
    return cases


def compact_batch(cases):
    """Factor identical fields only. Preserve exceptions and the budget of every case."""
    result = dict(cases=cases)
    rows = list(cases.values())
    if len(rows) < 2 or any('budget' not in row for row in rows):
        return result
    common = {k: v for k, v in rows[0]['budget'].items() if all(r['budget'].get(k) == v for r in rows)}
    if common:
        result['budget_per_case'] = common
        for row in rows:
            row['budget'] = {k: v for k, v in row['budget'].items() if k not in common}
    reviews = {}
    for row in rows:
        if row['action'] == 'review':
            reviews.setdefault(row['reason'], []).append(row)
    for reason, group in reviews.items():
        if len(group) > 1 and len({r['next'] for r in group}) == 1:
            result.setdefault('next_by_reason', {})[reason] = group[0]['next']
            for row in group:
                del row['next']
    return result


def batch(path, *, compact=False):
    # Independent cases share imported code only. Keep locks, evidence and
    # budgets local to each ledger, even when another input is invalid.
    results = {}
    for name, (plan, state) in _cases(path).items():
        try:
            results[name] = run(plan, state, auto=True)
        except _INPUT_ERRORS as exc:
            results[name] = dict(status='invalid', reason=str(exc))
    return compact_batch(results) if compact else dict(cases=results)


def main(argv=None):
    # A non-interactive runner has no terminal width to discover.
    formatter = partial(argparse.RawDescriptionHelpFormatter, width=None if sys.stdout.isatty() else 78)
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=formatter)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument('--input', type=Path)
    inputs.add_argument('--batch', type=Path, help='v1 manifest with independent cases or directories')
    parser.add_argument('--compact', action='store_true', help='batch only: share identical budget fields and advice')
    parser.add_argument('--state', type=Path)
    parser.add_argument('--auto', action='store_true', help='route from the ledger with a compact decision')
    args = parser.parse_args(argv)
    if bool(args.input) != bool(args.state):
        parser.error('--state is required with --input and forbidden with --batch')
    if args.compact and not args.batch:
        parser.error('--compact requires --batch')
    try:
        if args.batch:
            report = batch(args.batch, compact=args.compact)
            failed = any(item.get('status') == 'invalid' for item in report['cases'].values())
        else:
            report = run(args.input, args.state, auto=args.auto)
            failed = False
    except _INPUT_ERRORS as exc:
        report = dict(status='invalid', reason=str(exc))
        failed = True
    print(json.dumps(report, ensure_ascii=False, separators=(',', ':'), allow_nan=False))
    return 2 if failed else 0


if __name__ == '__main__':
    sys.exit(main())
