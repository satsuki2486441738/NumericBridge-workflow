#!/usr/bin/env python3
"""Advance a trusted diagnostic ledger over saved cross-replay arrays (POSIX).

Call: python scripts/replay_round.py --input round.json --state progress.json
Input: v1 ledger for a failed numerical comparison. An offline row with
cross_replay="spec.json" tests whether this boundary is a local-source candidate.
Output: compact next action and newly recorded IDs. The separate, resumable
v1 ledger holds full replay reports. No subprocesses or native jobs.
Requires: NumPy. Reference files relative to the input ledger, arrays to their spec.
"""
import argparse
import fcntl
from functools import cache
import hashlib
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
    payload = json.dumps(doc, sort_keys=True, separators=(',', ':'), allow_nan=False)
    return hashlib.sha256(payload.encode()).hexdigest()


def _hash_stream(stream):
    h = hashlib.sha256()
    for chunk in iter(lambda: stream.read(1024 * 1024), b''):
        h.update(chunk)
    return h.hexdigest()


def _save(path, ledger, *, create=False):
    session = ledger['replay_session']
    session.pop('checksum', None)
    session['checksum'] = _digest(ledger)
    _sibling('diagnosis_state')._write(path, ledger, create=create, compact=True)


def _open(plan, raw, state, *, resume):
    binding = dict(plan=str(plan), sha256=hashlib.sha256(raw).hexdigest())
    if resume:
        ledger = json.loads(state.read_bytes())
        session = ledger['replay_session']
        if session.pop('checksum') != _digest(ledger) or session['binding'] != binding:
            raise ValueError('ledger or replay progress changed')
        for name, saved in session['files'].items():
            with (plan.parent / name).open('rb') as stream:
                if _hash_stream(stream) != saved:
                    raise ValueError('replay evidence changed: ' + name)
        return ledger

    ledger = json.loads(raw)
    rounds.next_action(ledger)
    trigger = ledger['trigger']
    if 'replay_session' in ledger or trigger.get('verdict') != 'fail':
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
    specs = {}
    for row in ledger['checks']:
        name = row.get('cross_replay')
        if 'cross_replay' in row and (not isinstance(name, str) or not name.strip() or row['kind'] != 'offline'):
            raise ValueError('cross_replay requires an offline check and a spec path')
        if name != specs.setdefault(row['fingerprint'], name):
            raise ValueError('same fingerprint must use the same cross_replay spec')
    ledger['replay_session'] = dict(binding=binding, files={trigger['evidence']: hashlib.sha256(data).hexdigest()})
    return ledger


def _cross(root, name, files):
    """Hash and load from the same open file. Release all arrays between checks."""
    from contextlib import ExitStack
    import numpy as np

    replay = _sibling('replay')
    spec_path = root / name
    data = spec_path.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    if files.setdefault(name, digest) != digest:
        raise ValueError('replay spec changed')
    base = spec_path.resolve().parent
    sources, arrays = {}, {}

    def read(ref):
        path, key = replay._source(ref, base)
        if path not in sources:
            stream = stack.enter_context(path.open('rb'))
            digest = _hash_stream(stream)
            if files.setdefault(os.path.relpath(path, root), digest) != digest:
                raise ValueError('replay arrays changed')
            stream.seek(0)
            loaded = np.load(stream, allow_pickle=False)
            sources[path] = stack.enter_context(loaded) if hasattr(loaded, 'files') else loaded
        data = sources[path]
        if ref not in arrays:
            arrays[ref] = data[key or data.files[0]] if hasattr(data, 'files') else data
        return arrays[ref]

    with ExitStack() as stack:
        return replay.cross_replay(json.loads(data), base, reader=read)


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


def _advance(plan, state, ledger, *, resume):
    session = ledger['replay_session']
    checks = {row['id']: row for row in ledger['checks']}
    recorded = []
    while True:
        result = rounds.next_action(ledger)
        if result['action'] != 'run_check':
            break
        row = checks[result['check_id']]
        if row['kind'] != 'offline' or 'cross_replay' not in row or row.get('after'):
            break

        from zipfile import BadZipFile

        # Reserve before computing. An interrupted calculation is reconciled
        # as running, never silently charged again or used for attribution.
        receipt = os.path.relpath(state, plan.parent)
        row.update(phase='running', job_receipt=receipt)
        _save(state, ledger, create=not resume)
        resume = True
        spec = row['cross_replay']
        try:
            report = _cross(plan.parent, spec, session['files'])
            evidence = [spec]
        except (OSError, ValueError, KeyError, TypeError, AttributeError, IndexError, EOFError, BadZipFile) as exc:
            report = dict(kind='replay_error', label='input_error', next='check saved replay inputs', detail=str(exc))
            evidence = [receipt]
        outcome, reason, followup = _classify(report)
        row.pop('job_receipt')
        row.update(phase='finished', outcome=outcome, actual_accelerator_seconds=0, evidence=evidence,
                   replay_report=report)
        recorded.append(dict(id=row['id'], label=report['label']))
        if reason:
            session['review'] = dict(check_id=row['id'], reason=reason, next=followup)
        _save(state, ledger)
    return dict(rounds.summary(result), recorded=recorded)


def run(plan, state):
    plan, state = Path(plan).resolve(), Path(state).absolute()
    if state.is_symlink() or (state.exists() and state.samefile(plan)):
        raise ValueError('progress must be separate from the input ledger')
    with plan.open('rb') as stream:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        resume = state.exists()
        ledger = _open(plan, stream.read(), state, resume=resume)
        return _advance(plan, state, ledger, resume=resume)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--state', type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        report = run(args.input, args.state)
    except (OSError, ValueError, TypeError, KeyError, AttributeError) as exc:
        print(json.dumps(dict(status='invalid', reason=str(exc))))
        return 2
    print(json.dumps(report, ensure_ascii=False, separators=(',', ':'), allow_nan=False))
    return 0


if __name__ == '__main__':
    sys.exit(main())
