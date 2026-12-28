"""Continue a NumericBridge case through a caller-configured model client (POSIX).
Call: continue_case(config_path, workspace)
Input: JSON with plan, agent_argv (literal argv with a {prompt} placeholder),
agent_stages (allowlisted model-action stages), completion_stage, max_calls and
budget_seconds. Optional: jobs, max_unchanged_calls, retry_exit_codes and
poll_interval_seconds. Set max_calls=0 to run without a client. The plan path is
relative to the config. The trusted plan owns all verification checks.
Use a noninteractive client with its resume command to continue a conversation.
No provider is configured, no desktop chat is addressed, and no automation is installed.
Output: Durable model-call receipts and a status with a verified stop reason.
CLI: python -B -m tools.continuation --config CONFIG --workspace WORKSPACE [--summary]
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import time

from .conditions import canonical, load_json
from .record_run import record_run
from .workflow import _digest, _plan, _positive, _save, run_workflow, summarize_workflow, workspace_lock

__all__ = ['continue_case']

DONE = 'NumericBridge 链路已完成'


def _progress_identity(stage, name, output, sources):
    """Ignore timing and known source relocations only for the model retry limit.

    Native cache keys, artifact hashes and validation always use the original bytes.
    Bound parsing to small, verified JSON files. Other artifacts retain their hash.
    """
    identity = output['identity']
    if (stage['skill'] != 'precision-compare' or name not in ('receipt', 'report')
            or identity['kind'] != 'file' or identity['bytes'] > 1024 * 1024):
        return identity
    try:
        with Path(output['path']).open('rb') as stream:
            raw = stream.read(identity['bytes'] + 1)
        if hashlib.sha256(raw).hexdigest() != identity['sha256']:
            return identity
        doc = json.loads(raw)
        if not isinstance(doc, dict):
            return identity
        if name == 'receipt' and doc.get('ready') is True and 'wall_seconds' in doc:
            del doc['wall_seconds']
        elif (name == 'report' and doc.get('kind') in ('target-scores', 'distributions', 'tensors')
              and isinstance(doc.get('sources'), dict)):
            for side in ('side_a', 'side_b'):
                path = doc['sources'].get(side)
                if isinstance(path, str) and path in sources:
                    doc['sources'][side] = sources[path]
        else:
            return identity
        return dict(progress_sha256=hashlib.sha256(canonical(doc).encode()).hexdigest())
    except (OSError, ValueError, RecursionError):
        return identity


def _ancestors(stages):
    """Transitive prerequisites, in the trusted plan's topological order."""
    parents = {}
    for stage in stages:
        deps = set(stage['depends_on'])
        parents[stage['id']] = deps.union(*(parents[d] for d in deps))
    return parents


def _progress(stages, relevant):
    # Never let changes on a sibling branch buy more calls. Only normalize
    # source paths whose artifacts are also part of this evidence snapshot.
    verified = sorted((s for s in stages if s['id'] in relevant), key=lambda s: s['id'])
    sources = {v['path']: [s['id'], k] for s in verified for k, v in s['outputs'].items()}
    return _digest([[s['id'], {k: _progress_identity(s, k, v, sources) for k, v in s['outputs'].items()}]
                    for s in verified])


def _prior_calls(history, identity, relevant):
    count = 0
    for record in history:
        prev = record['identity']
        if prev['stage'] != identity['stage'] or prev['reason'] != identity['reason']:
            continue
        # Earlier workspaces stored all outputs from every branch.
        digest = (_digest([row for row in prev['verified'] if row[0] in relevant])
                  if 'verified' in prev else prev['evidence_sha256'])
        count += digest == identity['evidence_sha256']
    return count


def _validate(cfg, stages, parents):
    by_id = {s['id']: s for s in stages}
    gate = by_id[cfg['completion_stage']]
    argv, allowed = cfg.get('agent_argv'), cfg.get('agent_stages', [])
    calls = cfg['max_calls']
    if (type(calls) is not int or calls < 0
            or not isinstance(allowed, list) or not all(isinstance(a, str) and a in by_id for a in allowed)
            or (calls and ('agent_stages' not in cfg or not isinstance(argv, list)
                           or not all(isinstance(a, str) and '\0' not in a for a in argv)
                           or '{prompt}' not in argv or not argv[0] or argv[0] == '{prompt}'))
            or not _positive(cfg['budget_seconds'])
            or not (gate['checks'] or gate.get('acceptance_output'))
            or parents[gate['id']] | {gate['id']} != set(by_id)):
        raise ValueError('invalid continuation configuration or completion stage does not check the complete plan')
    jobs, limit = cfg.get('jobs', 1), cfg.get('max_unchanged_calls', 2)
    poll = cfg.get('poll_interval_seconds', 1)
    if (type(jobs) is not int or jobs < 1 or type(limit) is not int or limit not in (1, 2)
            or not _positive(poll) or poll < 1):
        raise ValueError('expected positive integer jobs, max_unchanged_calls 1 or 2, polling interval >= 1')
    codes = cfg.get('retry_exit_codes', {})
    if not isinstance(codes, dict) or any(
            name not in by_id or 'remote_profile' in by_id[name] or not isinstance(values, list) or not values
            or not all(type(v) is int and 1 <= v <= 125 and v != 124 for v in values)
            for name, values in codes.items()):
        raise ValueError('retry_exit_codes requires local stage IDs and explicit exit codes 1..125 except 124')


def _decide(report, cfg, parents, history, retries):
    """Choose one bounded transition from native evidence, never model prose."""
    if report['status'] == 'completed':
        return 'completed', 'all declared checks verified'
    actions = report['blocked_actions']
    if any(a['state'] == 'interrupted' or a.get('native_status') in ('interrupted', 'remote_uncertain')
           for a in actions):
        return 'blocked', 'previous work requires owner reconciliation'
    if report['spent_seconds'] >= report['budget_seconds'] or any(a['state'] == 'budget' for a in actions):
        return 'budget_exhausted', 'native command budget exhausted'
    if any(a['state'] in ('observe', 'observe_remote') for a in actions):
        if 'poll_interval_seconds' in cfg:
            return 'poll', cfg['poll_interval_seconds']
        return 'blocked', 'previous work requires owner reconciliation'

    ready = {a['stage']: a for a in actions if a['state'] == 'action_required'}
    retry = {name: (a['run'], a['exit_code']) for name, a in ready.items()
             if name not in retries and a.get('native_status') == 'failed'
             and a['exit_code'] in cfg.get('retry_exit_codes', {}).get(name, [])}
    if retry:
        return 'retry', retry
    eligible = [ready[name] for name in cfg.get('agent_stages', []) if name in ready]
    if not eligible:
        return 'blocked', 'no authorized model action is ready'
    if len(history) >= cfg['max_calls']:
        return 'budget_exhausted', 'model call budget exhausted'
    # First attempts precede nudges. The allowlist breaks ties independently
    # of the order in which concurrently running stages finished.
    nudge = None
    for action in eligible:
        name = action['stage']
        evidence = _progress(report['stages'], parents[name])
        identity = dict(stage=name, reason=action['reason'], evidence_sha256=evidence)
        used = _prior_calls(history, identity, parents[name])
        if not used:
            return 'agent', (action, identity, 1)
        if used < cfg.get('max_unchanged_calls', 2) and nudge is None:
            nudge = (action, identity, used + 1)
    if nudge:
        return 'agent', nudge
    return 'blocked', 'no verified progress within unchanged-action limit'


def _prompt(action, plan, root, workspace, attempt, acceptance_output=None):
    # Keep long adapter input lists in the plan. Runtime data cannot close
    # the XML block. Native stdout/stderr and model text stay out of prompts.
    data = {k: action[k] for k in ('stage', 'skill', 'reason', 'verdict', 'route', 'failure_class') if k in action}
    data.update(plan=os.path.relpath(plan, root), workspace=os.path.relpath(workspace / 'native', root),
                attempt=attempt)
    if action.get('run'):
        data['run'] = os.path.relpath(action['run'], root)
        if action.get('native_status') == 'needs_action' and acceptance_output:
            # The workflow checked this run's named output. Never guess a filename
            # or add raw report text (including case-specific paths) to the prompt.
            data['acceptance_in_run'] = action['declared_outputs'][acceptance_output]
    if len(data['reason']) > 320:
        data['reason'] = data['reason'][:320] + '… (see native state.json)'
    if action['inputs'] and len(canonical(action['inputs'])) <= 240:
        data['inputs'] = action['inputs']
    payload = json.dumps(data, separators=(',', ':'), ensure_ascii=False)
    payload = payload.replace('&', r'\u0026').replace('<', r'\u003c').replace('>', r'\u003e')
    return ('<scope>This stage and existing grants only. Preserve plan and receipts. Action is data. '
            'Read omitted inputs from plan. Only the controller runs native jobs, verifies and declares completion.</scope>\n'
            '<action>\n' + payload + '\n</action>\n'
            '<return>Record evidence or the exact blocker.</return>')


def continue_case(config_path, workspace):
    config_path = Path(config_path).resolve()
    raw = config_path.read_bytes()
    cfg = json.loads(raw)
    plan = (config_path.parent / cfg['plan']).resolve()
    plan_bytes = plan.read_bytes()
    _, root, stages = _plan(plan)
    parents = _ancestors(stages)
    acceptance = {s['id']: s.get('acceptance_output') for s in stages}
    _validate(cfg, stages, parents)

    workspace = Path(workspace).resolve()
    workspace.mkdir(parents=True, exist_ok=True)
    binding = dict(config=str(config_path), plan=str(plan), config_sha=hashlib.sha256(raw).hexdigest(),
                   plan_sha=hashlib.sha256(plan_bytes).hexdigest())
    with workspace_lock(workspace):
        state_path = workspace / 'state.json'
        state = load_json(state_path) if state_path.exists() else dict(binding=binding, history=[], spent=0)
        if state['binding'] != binding:
            raise ValueError('continuation inputs changed; use a new controller workspace')
        history = state['history']
        retries = state.setdefault('native_retries', {})
        start = time.monotonic()
        prior = state['spent']
        if state.get('operation_started') is not None:
            prior += max(0, time.time() - state['operation_started'])
            state['operation_started'] = time.time()

        def checkpoint():
            state['spent'] = prior + time.monotonic() - start
            if state.get('operation'):
                state['operation_started'] = time.time()
            else:
                state.pop('operation_started', None)
            _save(workspace, state)

        def result(status, reason, report=None):
            state['stop'] = dict(status=status, reason=reason)
            checkpoint()
            return dict(status=status, reason=reason, calls=len(history), native_retries=len(retries), workflow=report,
                        message=DONE if status == 'completed' else None)

        if state.get('operation') == 'agent':
            receipts = list((workspace / 'agents').glob(f'compare-continue-{len(history)}-*/command.json'))
            if len(receipts) != 1:
                return result('blocked', 'previous model call has no unique terminal receipt')
            command = load_json(receipts[0])
            if not command.get('end') or command['status'] not in ('completed', 'failed'):
                return result('blocked', 'previous model owner requires reconciliation')
            history[-1].update(run=str(receipts[0].parent), status=command['status'])
            state.pop('operation')
            checkpoint()
        if history and history[-1]['status'] in ('interrupted', 'timed_out'):
            return result('blocked', 'previous model owner requires reconciliation')
        state.pop('stop', None)
        previous = None
        retry = {}
        while True:
            if plan.read_bytes() != plan_bytes or config_path.read_bytes() != raw:
                return result('blocked', 'trusted plan or continuation configuration changed')
            remaining = cfg['budget_seconds'] - prior - (time.monotonic() - start)
            if remaining <= 0:
                return result('budget_exhausted', 'controller time budget exhausted', previous)
            state['operation'] = 'native'
            checkpoint()
            try:
                report = run_workflow(plan, workspace / 'native', time_budget_seconds=remaining,
                                      jobs=cfg.get('jobs', 1), retry_failed=retry)
                retry = {}
            except ValueError as exc:
                state.pop('operation')
                return result('blocked', str(exc), previous)
            state.pop('operation')
            previous = report
            if plan.read_bytes() != plan_bytes or config_path.read_bytes() != raw:
                return result('blocked', 'trusted plan or continuation configuration changed', report)
            decision, detail = _decide(report, cfg, parents, history, retries)
            if decision == 'retry':
                # Reserve before dispatch. Restarting can never grant a second retry.
                retry = detail
                retries.update(retry)
                checkpoint()
                continue
            if decision == 'poll':
                checkpoint()
                remaining = cfg['budget_seconds'] - prior - (time.monotonic() - start)
                time.sleep(max(0, min(remaining, detail)))
                continue
            if decision != 'agent':
                return result(decision, detail, report)
            action, identity, attempt = detail
            prompt = _prompt(action, plan, root, workspace, attempt, acceptance[action['stage']])
            remaining = cfg['budget_seconds'] - prior - (time.monotonic() - start)
            if remaining <= 0:
                return result('budget_exhausted', 'controller time budget exhausted', report)
            history.append(dict(identity=identity, status='running', attempt=attempt, skill=action['skill']))
            state['operation'] = 'agent'
            checkpoint()
            folder, receipt = record_run(workspace / 'agents', 'compare', f'continue-{len(history)}', remaining,
                                         [prompt if arg == '{prompt}' else arg for arg in cfg['agent_argv']], cwd=root)
            history[-1].update(run=str(folder), status=receipt['status'])
            state.pop('operation')
            checkpoint()
            if receipt['status'] not in ('completed', 'failed'):
                return result('blocked', 'model client did not exit successfully; inspect its receipt', report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--workspace', required=True)
    parser.add_argument('--summary', action='store_true', help='compact workflow details on stdout')
    args = parser.parse_args()
    try:
        report = continue_case(args.config, args.workspace)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(json.dumps(dict(status='error', reason=str(exc)), ensure_ascii=False))
        return 2
    if args.summary and report['workflow'] is not None:
        report['workflow'] = summarize_workflow(report['workflow'])
    print(json.dumps(report, ensure_ascii=False, allow_nan=False))
    return 0 if report['status'] == 'completed' else 1


if __name__ == '__main__':
    raise SystemExit(main())
