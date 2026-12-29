"""Try preauthorized single-setting repairs after diagnosis (POSIX, standard library).
Call: repair(config_path, workspace, *, prefer=None, steps=None, handoff=False)
Input: Trusted case config, existing failed workflow, request and diagnosis.
Output: Compact status and a durable ledger of focused and original-workload evidence.
Requires: Local plan, pinned input identities, task-owned focused check and acceptance.
CLI: python -B -m tools.repair_loop --config repair.json --workspace SEARCH [--handoff] [--prefer PRIOR] [--steps N]
"""
import argparse
from copy import deepcopy
import json
from pathlib import Path
import time

from . import repair_policy
from .conditions import canonical, load_json
from .continuation import _ancestors
from .contribution_contract import DIGEST, SLUG
from .focused_verify import from_runs, validate_focused
from .record_run import record_run
from .workflow import (_digest, _number, _plan, _positive, _require, _save, _signature,
                       fingerprint, inspect_workflow, run_workflow, workspace_lock)

__all__ = ['repair', 'rank_prompt']


def _hash(path):
    return fingerprint(path, symlinks=False)['sha256']


def _publish(path, data):
    with path.open('x', encoding='utf-8') as stream:
        stream.write(canonical(data) + '\n')


def _check_files(files):
    for path, digest in files.items():
        _require(_hash(path) == digest, f'repair evidence changed: {path}')


def _gate(report, stage, contract, change):
    """Require the actual terminal gate, including any extra plan checks."""
    if report['status'] == 'completed':
        row = next(s for s in report['stages'] if s['id'] == stage['id'])
    else:
        row = report['next_action']
        _require(row['stage'] == stage['id'] and row.get('native_status') == 'needs_action',
                 f"workflow requires attention at {row['stage']}: {row['reason']}")
    output = row['outputs'][stage['acceptance_output']]
    path = Path(output['path'])
    _require(_hash(path) == output['identity']['sha256'], 'gate evidence changed')
    doc = load_json(path)
    identity = dict(workload_sha256=contract['workload_sha256'], base_sha256=contract['base_sha256'],
                    change_sha256=change)
    _require(doc.get('kind') == 'acceptance' and type(doc.get('schema_version')) is int
             and doc['schema_version'] == 1 and doc.get('passed') is (report['status'] == 'completed')
             and doc.get('route') == row['route'], 'invalid acceptance receipt')
    arg = stage['argv'][stage['argv'].index('--tested-identity') + 1]
    _, capture, key = arg[1:-1].split(':')
    observed = next(s for s in report['stages'] if s['id'] == capture)['outputs'][key]
    _require(_hash(observed['path']) == observed['identity']['sha256'] and load_json(observed['path']) == identity,
             'captured workload, base or change mismatch')
    _require(doc.get('tested_identity') == identity and doc.get('criterion_sha256') == contract['criterion_sha256'],
             'measured workload, base, change or criterion mismatch')
    _require(doc.get('verdict') == row['verdict'] and doc['verdict'] in ('pass', 'gap', 'fail')
             and (doc['verdict'] == 'fail') == (report['status'] != 'completed')
             and not doc.get('unavailable'), 'recover coverage or stabilize before repair')
    results = [r['result'] for group in ('checks', 'exact') for r in doc[group]]
    _require(all(v in ('pass', 'fail', 'gap', 'not_applicable', 'noise_limited') for v in results)
             and ('noise_limited' not in results or 'fail' in results)
             and any(v != 'not_applicable' for v in results)
             and doc['verdict'] == ('fail' if 'fail' in results else 'gap' if 'gap' in results else 'pass'),
             'inconsistent checks or noise-limited measurement')
    return path, doc


def _coverage(doc):
    # Keep report boundaries and duplicate checks, ignoring run-specific paths.
    groups = {}
    for group in ('checks', 'exact'):
        for row in doc[group]:
            if row['result'] != 'not_applicable':
                fields = [group, row['name'], row.get('kind'), row.get('accept'), row.get('optimize')]
                groups.setdefault(row.get('report'), []).append(canonical(fields))
    return [sorted(items) for items in groups.values()]


def _choices(cfg, stock, failures, order):
    field = cfg['field']
    scalar = (str, int, float, bool)
    _require(isinstance(stock, dict) and type(stock.get(field)) in scalar, 'expected an existing scalar setting')
    allowed = {}
    _require(isinstance(cfg['choices'], list), 'choices must be a list')
    for row in cfg['choices']:
        name = row['id']
        _require(isinstance(name, str) and SLUG.fullmatch(name) and len(name) <= 120 and name not in allowed
                 and type(row['value']) in scalar and isinstance(row['when'], str)
                 and set(row) == {'id', 'value', 'when'}, 'invalid repair choice')
        allowed[name] = row
    _require(isinstance(order, list) and all(isinstance(x, str) for x in order), 'rank only choice IDs')
    seen = {canonical(stock[field])}
    result = {}
    for name in [*order, *allowed]:
        row = allowed.get(name)
        if row and row['when'] in failures and canonical(row['value']) not in seen:
            result[name] = dict(stock, **{field: row['value']})
            seen.add(canonical(row['value']))
    return result


def _rank_replay(binding, path, original, choices):
    _require(binding['sha256'] == _hash(path) and binding['acceptance_sha256'] == _hash(original),
             'replay binding mismatch')
    return _controlled_order(load_json(path), binding['metric'], choices)


def _controlled_order(report, metric, choices):
    """Only individually measured improvements with successful revert controls."""
    _require(isinstance(report, dict) and report.get('kind') == 'interventions' and report.get('schema_version') == 2
             and isinstance(metric, str) and metric and report.get('metric') == metric,
             'replay binding mismatch')
    base, noise, lower = report['baseline'], report['noise'], report['lower_is_better']
    _require(_number(base) and _number(noise) and noise >= 0 and type(lower) is bool
             and report['repeat_band'] == 3 * noise and isinstance(report['factors'], dict),
             'invalid replay measurements')
    scores = {}
    for name in choices:
        row = report['factors'].get(name)
        if not isinstance(row, dict) or row.get('revert_status') != 'matches_baseline':
            continue
        value, revert = row['value'], row['revert_value']
        _require(_number(value) and _number(revert), 'invalid replay control')
        effect = (base - value) if lower else (value - base)
        if (row['direction'] == 'improved' and _positive(effect) and effect == row['effect']
                and effect > 3 * noise and abs(revert - base) <= 3 * noise):
            scores[name] = effect
    return {name: choices[name] for name in sorted(choices, key=lambda k: -scores.get(k, 0))}


def _prior(directory, context, choices):
    """An old receipt only breaks ties between choices allowed for this failure."""
    if directory is not None:
        try:
            prior = load_json(Path(directory) / 'state.json')
            if prior['context'] == context and prior['stop']['status'] == 'verified':
                _check_files(prior['files'])
                last = prior['attempts'][-1]
                if (last['id'] in choices and last['outcome'] in ('pass', 'gap')
                        and prior['stop']['candidate'] == last['id']
                        and last['change_sha256'] == _hash(last['settings'])
                        and canonical(load_json(last['settings'])) == canonical(choices[last['id']])
                        and load_json(last['acceptance'])['verdict'] == last['outcome']
                        and validate_focused(load_json(last['focused_report']))['change_sha256'] == last['change_sha256']):
                    return last['id']
        except (KeyError, IndexError, TypeError, ValueError, OSError):
            pass
    return None


class _Case:
    def __init__(self, path, cfg, baseline, *, proposing=False, handoff=False):
        self.cfg = cfg
        _require(type(cfg['schema_version']) is int and cfg['schema_version'] == 1, 'expected repair schema v1')
        _require(handoff or 'config_mismatch' not in cfg, 'config_mismatch requires --handoff')
        self.plan = path.parent / cfg['plan']
        self.spec, self.root, stages = _plan(self.plan)
        self.gate = stages[-1]
        parents = _ancestors(stages)
        _require('acceptance_output' in self.gate and len(parents[self.gate['id']]) == len(stages) - 1
                 and all('remote_profile' not in s for s in stages), 'expected one final local acceptance gate')
        self.settings = self.root / cfg['settings']
        self.stock = load_json(self.settings)
        self.capture = cfg['capture']
        self.affected = {s['id'] for s in stages if self.capture in parents[s['id']] or not s['cache']}
        self.affected.add(self.capture)
        capture = next((s for s in stages[:-1] if s['id'] == self.capture), None)
        _require(capture and cfg['settings'] in capture['inputs'] and cfg['settings'] in capture['argv'][1:]
                 and capture['argv'].count(cfg['settings']) == 1
                 and all(cfg['settings'] not in s['inputs'] for s in stages if s != capture),
                 'settings must be a dedicated input and literal argument of the capture')
        argv = self.gate['argv']
        if '--execution-mode' in argv:
            _require(argv[argv.index('--execution-mode') + 1] == 'stock', 'expected stock baseline')
        _require(argv.count('--tested-identity') == 1 and argv[-1] != '--tested-identity'
                 and argv[argv.index('--tested-identity') + 1] in
                 {f'{{artifact:{self.capture}:{key}}}' for key in capture['outputs']},
                 'gate must read the tested identity from this capture')
        req = self.root / cfg['request']
        request = load_json(req)
        self.contract = request['original_contract']
        self.defect = request['defect_id']
        _require(isinstance(self.defect, str) and self.defect.strip() and
                 all(DIGEST.fullmatch(self.contract[k]) for k in ('base_sha256', 'workload_sha256', 'criterion_sha256'))
                 and request.get('failure_policy', 'diagnose') == 'diagnose', 'need authorized repair and original contract')
        self.baseline = baseline
        self.original_path, original = self.inspect_base()
        self.coverage = _coverage(original)
        self.failed = [{k: r[k] for k in ('name', 'value', 'accept') if k in r}
                       for group in ('checks', 'exact') for r in original[group] if r['result'] == 'fail']
        diagnosis = self.root / cfg['diagnosis']
        diag = load_json(diagnosis)
        hypothesis = cfg['hypothesis']
        _require(diag.get('kind') == 'diagnosis' and type(diag.get('schema_version')) is int
                 and diag['schema_version'] == 1
                 and any(i == dict(role='acceptance', path=str(self.original_path), sha256=_hash(self.original_path))
                         for i in diag['inputs']), 'need a supported diagnosis for this exact failed run')
        self.handoff = None
        if handoff:
            from .repair_handoff import Handoff
            self.handoff = Handoff(diag, cfg, request, original, self.root, self.original_path)
        else:
            _require(any(h['id'] == hypothesis and
                         ((h['label'] == 'config_mismatch' and h['status'] in ('supported', 'confirmed'))
                          or (h['label'] == 'primary_cause_confirmed' and h['status'] == 'confirmed'))
                         for h in diag['hypotheses']), 'need a supported diagnosis for this exact failed run')
        failures = sorted({r['name'] for r in self.failed})
        _require(failures, 'no decisive failed check')
        self.files = [path, self.plan, req, self.settings, diagnosis, self.original_path, baseline / 'state.json']
        if self.handoff:
            self.files = list(dict.fromkeys(self.files + self.handoff.files))
        self.policy = cfg.get('adaptive', {})
        if 'adaptive' in cfg:
            _require('order' not in cfg and 'replay' not in cfg, 'choose adaptive or static ordering')
            repair_policy.validate(self.policy)
        order = []
        if not proposing and 'order' in cfg:
            self.files.append(self.root / cfg['order'])
            order = load_json(self.files[-1])
        self.choices = _choices(cfg, self.stock, failures, order)
        self.hint = None
        if 'gradient_scale' in self.policy:
            field = cfg['field']
            values = {name: obj[field] for name, obj in self.choices.items()}
            self.hint = repair_policy.gradient_hint(self.policy['gradient_scale'], original, self.stock[field], values)
        if 'replay' in cfg:
            replay = cfg['replay']
            self.files.append(self.root / replay['path'])
            self.choices = _rank_replay(replay, self.files[-1], self.original_path, self.choices)
        focus = cfg['focused']
        _require(set(focus) <= {'argv', 'inputs', 'timeout', 'env_keys'}
                 and isinstance(focus['argv'], list) and all(isinstance(x, str) and '\0' not in x for x in focus['argv'])
                 and focus['argv'].count('{settings}') == 1 and focus['argv'][0] not in ('', '{settings}')
                 and isinstance(focus.get('env_keys', []), list)
                 and all(isinstance(k, str) and k for k in focus.get('env_keys', []))
                 and isinstance(focus['inputs'], list) and all(isinstance(x, str) for x in focus['inputs'])
                 and _positive(focus['timeout']) and _positive(cfg['budget_seconds'])
                 and type(cfg['max_candidates']) is int and cfg['max_candidates'] > 0
                 and type(cfg.get('jobs', 1)) is int and cfg.get('jobs', 1) > 0, 'invalid focused check or limits')
        self.binding = self.identities()
        # Exclude run paths, proposal order, time limits and transient diagnosis IDs.
        # Include measured runtime and declared inputs even for relocated cases.
        self.conditions = self.measured(baseline, cfg['settings'])
        self.context = _digest([self.binding['engine'], self.contract, self.defect, self.failed,
                                self.coverage, self.spec, self.conditions, self.stock,
                                self.binding['focus'], cfg['capture'], cfg['field'], cfg['choices']])

    def measured(self, workspace, settings):
        # Workflow already hashed every declared input before and after running.
        # Compare its receipts directly, excluding only the selected settings file.
        history = load_json(workspace / 'state.json')['history']
        latest = {r['stage']: r['identity'] for r in history}
        actual = latest[self.capture]['inputs'].pop(str(settings))
        _require(actual == fingerprint(self.root / settings), 'capture settings changed')
        return {name: {k: item[k] for k in ('inputs', 'environment', 'executables', 'execution_tools')}
                for name, item in latest.items()}

    def inspect_base(self):
        report = inspect_workflow(self.plan, self.baseline)
        path, doc = _gate(report, self.gate, self.contract, None)
        _require(doc['verdict'] == 'fail', 'a failed stock comparison is required')
        return path, doc

    def identities(self):
        focus = dict(self.cfg['focused'], depends_on=[], env_keys=self.cfg['focused'].get('env_keys', []))
        identity = _signature(focus, self.root, {}, {})
        identity.pop('root')
        adapters = {}
        for kind, adapter in self.policy.items():
            if kind == 'gradient_scale':
                continue
            # Identical executable and environment are already bound by focus.
            if adapter['argv'][0] == focus['argv'][0] and adapter.get('env_keys', []) == focus['env_keys']:
                signature = {p: fingerprint(self.root / p) for p in adapter['inputs']}
            else:
                command = dict(adapter, depends_on=[], env_keys=adapter.get('env_keys', []))
                signature = _signature(command, self.root, {}, {})
            adapters[kind] = _digest(signature)
        return dict(files={str(p): _hash(p) for p in self.files}, focus=_digest(identity), adapters=adapters,
                    engine=_digest([_hash(__file__), _hash(repair_policy.__file__)]))

    def check(self):
        _require(self.identities() == self.binding, 'repair inputs changed')

    def evidence(self, names, attempts=()):
        field = self.cfg['field']
        options = {k: self.choices[k][field] for k in names}
        relevant = {row['when'] for row in self.cfg['choices'] if row['id'] in options}
        failed = [r for r in self.failed if r['name'] in relevant]
        data = dict(field=field, stock=self.stock[field], failed=failed[:8], choices=options)
        if len(failed) > 8:
            data['omitted'] = len(failed) - 8
        if attempts:
            data['rejected'] = {row['id']: row['outcome'] for row in attempts}
        return data

    def candidate_plan(self, settings):
        plan = deepcopy(self.spec)
        plan['root'] = str(self.root)
        stage = next(s for s in plan['stages'] if s['id'] == self.capture)
        for key in ('inputs', 'argv'):
            stage[key][stage[key].index(self.cfg['settings'])] = str(settings)
        gate = next(s for s in plan['stages'] if s['id'] == self.gate['id'])
        args = gate['argv']
        if '--execution-mode' in args:
            args[args.index('--execution-mode') + 1] = 'patched'
        return plan


def _focused(case, workspace, task, settings, remaining, files):
    focus = case.cfg['focused']
    argv = [str(settings) if x == '{settings}' else x for x in focus['argv']]
    folder, cmd = record_run(workspace / 'runs', 'compare', task, min(focus['timeout'], remaining),
                             argv, cwd=case.root)
    stdout = folder / 'stdout.bin'
    files.update({str(p): _hash(p) for p in (folder / 'command.json', stdout)})
    _require((cmd['status'], cmd['child_returncode']) in (('completed', 0), ('failed', 1))
             and 0 < stdout.stat().st_size <= 4096, 'focused execution error or missing result')
    verdict = 'pass' if cmd['returncode'] == 0 else 'fail'
    _require(load_json(stdout) == dict(defect_id=case.defect, settings_sha256=_hash(settings), verdict=verdict),
             'focused check did not identify the expected regression and settings')
    return str(folder), verdict


def _decision(case, state, native, remaining):
    history = load_json(native / 'state.json')['history']
    latest = {r['stage']: r['wall_seconds'] for r in history}
    native_cost = sum(v for k, v in latest.items() if k in case.affected)
    native_left = case.spec['budget_seconds'] - sum(r['wall_seconds'] for r in history)
    last = state['attempts'][-1]['after'] if state['attempts'] else state['before']
    focus = load_json(Path(last) / 'command.json')['wall_seconds']
    return repair_policy.decide(case.policy, state, trials=case.cfg['max_candidates'] - len(state['attempts']),
                                seconds=remaining(), focus=focus, native=native_cost, native_left=native_left,
                                hint=case.hint)


def _dispatch(case, workspace, state, remaining, checkpoint):
    """Rank only the untried suffix. Commit the reservation before invoking an adapter."""
    tried = len(state['attempts'])
    if tried < state['ranked_until']:
        return
    order = state['order']
    row = _decision(case, state, workspace / 'native', remaining)
    state['decisions'].append(row)
    # An unhelpful or malformed response spends its reservation. Continue in
    # local order without repeated calls or automatic escalation to a model.
    state['ranked_until'] = len(order)
    if row.get('reconsider'):
        state['ranked_until'] = tried + 1
    if row['strategy'] == 'gradient_scale':
        order.insert(tried, order.pop(order.index(row['candidate'], tried)))
    if 'adapter' not in row:
        return
    kind = row['adapter']
    adapter = case.policy[kind]
    choices = {name: case.choices[name] for name in order[tried:]}
    data = case.evidence(choices, state['attempts'])
    if kind == 'model':
        body = repair_policy.prompt(data, row['take'])
        size = len(body.encode('utf-8'))
        if size + row['prompt_bytes_used'] > adapter['max_prompt_bytes']:
            row.pop('adapter')
            row.update(strategy='direct', reason='prompt byte limit', take=1)
            return
        row['prompt_bytes'] = size
    else:
        data['acceptance_sha256'] = case.binding['files'][str(case.original_path)]
        body = canonical(data)
    index = len(state['decisions'])
    request = workspace / f'request-{index}'
    with request.open('x', encoding='utf-8') as stream:
        stream.write(body)
    files = state['files']
    row['request_sha256'] = files[str(request)] = _hash(request)
    argv = [str(request) if a == '{request}' else a for a in adapter['argv']]
    checkpoint('ranking ' + kind)
    available = remaining() - row['focus_seconds'] - row['native_seconds']
    if available <= row['estimate_seconds']:
        row.pop('adapter')
        row.pop('prompt_bytes', None)
        row.update(strategy='direct', reason='reserve verification time', take=1)
        return
    timeout = min(adapter['timeout'], available)
    folder, cmd = record_run(workspace / 'decisions', 'compare', f'{kind}-{index}', timeout, argv, cwd=case.root)
    stdout = folder / 'stdout.bin'
    files.update({str(p): _hash(p) for p in (folder / 'command.json', stdout)})
    row.update(run=str(folder), wall_seconds=cmd['wall_seconds'], status=cmd['status'])
    case.check()
    _check_files(files)
    _require(cmd['status'] not in ('interrupted', 'timed_out'), 'reconcile interrupted ranking adapter')
    if cmd['status'] != 'completed' or not 0 < stdout.stat().st_size <= 1024 * 1024:
        row['result'] = 'unavailable'
        return
    try:
        reply = load_json(stdout)
        if kind == 'replay':
            _require(isinstance(reply, dict) and reply.get('request_sha256') == row['request_sha256'],
                     'replay request mismatch')
            ranked = list(_controlled_order(reply, adapter['metric'], choices))
        else:
            ranked = repair_policy.ordered_ids(reply, choices, row['take'])
    except (ValueError, TypeError, KeyError, IndexError, OverflowError, RecursionError):
        row['result'] = 'invalid'
        return
    order[tried:] = ranked
    row['result'] = 'ranked'
    if kind == 'model':
        state['ranked_until'] = tried + row['take']


def _search(case, workspace, prefer, steps, started):
    cfg = case.cfg
    ledger = workspace / 'state.json'
    native = workspace / 'native'
    if ledger.exists():
        state = load_json(ledger)
        _require(state['binding'] == case.binding and state['context'] == case.context,
                 'repair inputs changed; reconcile the original search')
        _check_files(state['files'])
        _require(_hash(native / 'state.json') == state['native_sha256'] or state.get('pending'),
                 'repair workflow ledger changed')
        if state.get('pending'):
            return dict(status='blocked', reason='reconcile interrupted ' + state['pending'],
                        attempts=len(state['attempts']))
        if case.handoff:
            case.handoff.prepare(workspace, state['files'], fresh=False)
        if state.get('stop', {}).get('status') != 'paused':
            if state['stop']['status'] == 'verified':
                last = state['attempts'][-1]
                report = inspect_workflow(last['plan'], native)
                path, doc = _gate(report, case.gate, case.contract, last['change_sha256'])
                stop = state['stop']
                proof = validate_focused(load_json(last['focused_report']))
                _require(doc['passed'] and stop['verdict'] == doc['verdict'] == last['outcome']
                         and _coverage(doc) == case.coverage and stop['candidate'] == last['id']
                         and canonical(load_json(last['settings'])) == canonical(case.choices[last['id']])
                         and _hash(last['settings']) == last['change_sha256'] == proof['change_sha256']
                         and proof['defect_id'] == case.defect and proof['base_sha256'] == case.contract['base_sha256']
                         and str(path) == last['acceptance']
                         and all(last[k] == stop[k] for k in ('acceptance', 'focused_report', 'settings', 'change_sha256')),
                         'final verification changed')
            return state['stop']
    else:
        hit = _prior(prefer, case.context, case.choices)
        order = sorted(case.choices, key=lambda k: k != hit)
        state = dict(schema_version=1, binding=case.binding, context=case.context, order=order,
                     preferred=hit, attempts=[], files={}, spent=0, baseline=str(case.original_path))
        if 'adaptive' in cfg:
            state.update(decisions=[], ranked_until=0)
        if case.handoff:
            case.handoff.prepare(workspace, state['files'], fresh=True)
        # Preserve cumulative native spend and reuse intact, unaffected branches.
        # All new runs go to a private workspace. No writes to the original ledger.
        native.mkdir()
        _save(native, load_json(case.baseline / 'state.json'))
    start = started if 'adaptive' in cfg else time.monotonic()
    previous = state['spent']
    attempts, files = state['attempts'], state['files']
    initial = len(attempts)

    def checkpoint(pending=None):
        state.update(native_sha256=_hash(native / 'state.json'), pending=pending,
                     spent=previous + (time.monotonic() - start))
        _save(workspace, state)

    def remaining():
        return cfg['budget_seconds'] - previous - (time.monotonic() - start)

    def stop(status, reason, **result):
        if status == 'verified' and case.handoff:
            result['handoff'] = case.handoff.publish(workspace, case.original_path, result, files)
        state['stop'] = dict(status=status, reason=reason, attempts=len(attempts),
                             preferred=state['preferred'], **result)
        checkpoint()
        return state['stop']

    try:
        if not state['order']:
            return stop('exhausted', 'no distinct authorized choice matches a failed check')
        if 'adaptive' in cfg:
            history = load_json(native / 'state.json')['history']
            if sum(r['wall_seconds'] for r in history) >= case.spec['budget_seconds']:
                return stop('budget_exhausted', 'native time limit')
        if 'before' not in state:
            checkpoint('baseline focus')
            if remaining() <= 0:
                return stop('budget_exhausted', 'time limit')
            state['before'], red = _focused(case, workspace, 'focused-before', case.settings, remaining(), files)
            case.check()
            _check_files(files)
            if red != 'fail':
                return stop('blocked', 'defect did not reproduce')
        while len(attempts) < len(state['order']):
            if len(attempts) >= cfg['max_candidates'] or remaining() <= 0:
                return stop('budget_exhausted', 'candidate or time limit')
            if steps and len(attempts) - initial >= steps:
                return stop('paused', 'step limit')
            if 'adaptive' in cfg:
                _dispatch(case, workspace, state, remaining, checkpoint)
                if remaining() <= 0:
                    return stop('budget_exhausted', 'time limit')
            name = state['order'][len(attempts)]
            folder = workspace / f'choice-{name}'
            folder.mkdir()
            settings = folder / 'settings.json'
            _publish(settings, case.choices[name])
            change = files[str(settings)] = _hash(settings)
            row = dict(id=name, settings=str(settings), change_sha256=change, outcome='pending')
            attempts.append(row)
            checkpoint('candidate focus')
            if remaining() <= 0:
                return stop('budget_exhausted', 'time limit')
            row['after'], verdict = _focused(case, workspace, f'focused-after-{len(attempts)}',
                                              settings, remaining(), files)
            case.check()
            _check_files(files)
            if verdict == 'fail':
                row['outcome'] = 'focused_fail'
                continue
            focus = from_runs(case.defect, case.contract['base_sha256'], change, state['before'], row['after'],
                              case_dir=case.root)
            focused = folder / 'focused.json'
            _publish(focused, validate_focused(focus))
            plan = folder / 'plan.json'
            _publish(plan, case.candidate_plan(settings))
            files.update({str(p): _hash(p) for p in (focused, plan)})
            row.update(focused_report=str(focused), plan=str(plan))
            checkpoint('original workload')
            if remaining() <= 0:
                return stop('budget_exhausted', 'time limit')
            report = run_workflow(plan, native, time_budget_seconds=remaining(), jobs=cfg.get('jobs', 1))
            case.check()
            _check_files(files)
            if any(a['state'] == 'budget' for a in report['blocked_actions']):
                return stop('budget_exhausted', 'native time limit')
            path, doc = _gate(report, case.gate, case.contract, change)
            _require(case.measured(native, settings) == case.conditions, 'runtime or declared inputs changed')
            _require(_coverage(doc) == case.coverage, 'original acceptance coverage changed')
            files[str(path)] = _hash(path)
            row.update(outcome=doc['verdict'], acceptance=str(path))
            if doc['verdict'] in ('pass', 'gap'):
                case.inspect_base()
                _check_files(files)
                return stop('verified', 'focused regression and original gate passed',
                            candidate=name, verdict=doc['verdict'], settings=str(settings),
                            focused_report=str(focused), acceptance=str(path), change_sha256=change)
            if ('adaptive' in cfg and report['spent_seconds'] >= report['budget_seconds']
                    and len(attempts) < len(state['order'])):
                return stop('budget_exhausted', 'native time limit')
        return stop('exhausted', 'all applicable choices rejected')
    except (OSError, ValueError, KeyError, TypeError, IndexError) as exc:
        return stop('blocked', str(exc))


def rank_prompt(config_path):
    """Optional one-turn ranking. Only the selected field and failed checks leave the ledger."""
    path = Path(config_path).resolve()
    cfg = load_json(path)
    baseline = (path.parent / cfg['baseline_workspace']).resolve()
    with workspace_lock(baseline):
        case = _Case(path, cfg, baseline, proposing=True)
        return repair_policy.prompt(case.evidence(case.choices), len(case.choices))


def repair(config_path, workspace, *, prefer=None, steps=None, handoff=False):
    """Run or resume an authorized search. A step limit only pauses between trials."""
    started = time.monotonic()
    path = Path(config_path).resolve()
    cfg = load_json(path)
    workspace = Path(workspace).resolve()
    baseline = (path.parent / cfg['baseline_workspace']).resolve()
    _require(baseline.is_dir() and baseline != workspace, 'separate existing baseline workspace required')
    _require(steps is None or (type(steps) is int and steps > 0), 'steps must be a positive integer')
    workspace.mkdir(parents=True, exist_ok=True)
    with workspace_lock(baseline), workspace_lock(workspace):
        case = _Case(path, cfg, baseline, handoff=handoff)
        if handoff:
            from .repair_handoff import compact
            if case.handoff.review:
                _require(not (workspace / 'state.json').exists(), 'repair inputs changed; reconcile existing search')
                return case.handoff.review
        result = _search(case, workspace, prefer, steps, started)
        return compact(result) if handoff else result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--workspace')
    mode.add_argument('--prompt', action='store_true', help='print optional ranking prompt without executing')
    parser.add_argument('--prefer', help='earlier verified search workspace, for ordering only')
    parser.add_argument('--steps', type=int)
    parser.add_argument('--handoff', action='store_true',
                        help='follow diagnosis and prepare verified evidence for review')
    args = parser.parse_args(argv)
    try:
        if args.prompt:
            _require(not args.handoff, '--handoff requires a workspace')
            print(rank_prompt(args.config))
            return 0
        result = repair(args.config, args.workspace, prefer=args.prefer, steps=args.steps, handoff=args.handoff)
    except (OSError, ValueError, KeyError, TypeError, IndexError) as exc:
        print(json.dumps(dict(status='error', reason=str(exc))))
        return 2
    print(json.dumps(result, separators=(',', ':')))
    return 0 if result['status'] == 'verified' else 1


if __name__ == '__main__':
    raise SystemExit(main())
