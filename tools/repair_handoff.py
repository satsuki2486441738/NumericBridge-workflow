"""Route an explicitly selected diagnosis and prepare local evidence after verification.

Called by repair_loop --handoff. The case request, diagnosis and checkpoint stay immutable.
"""
import importlib.util
from pathlib import Path

from . import case_state
from .conditions import load_json
from .focused_verify import _rel_path
from .workflow import _require, fingerprint


def _diagnosis():
    """Use Repair's own decision rule in a checkout or an exported suite."""
    base = Path(__file__).resolve().parents[1]
    skills = base.parent.parent if base.name == 'scripts' and base.parent.name == 'precision-compare' else base / 'skills'
    path = skills / 'precision-repair/scripts/diagnosis_state.py'
    spec = importlib.util.spec_from_file_location('nb_diagnosis', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _route(module, state, target):
    """Only the matching, actionable finding in the trusted config can unlock a search."""
    action = module.next_action(state)
    review = dict(status='needs_review', action='review')
    if state.get('conclusion') is not None:
        return dict(review, reason='diagnosis already concluded')
    if action['action'] == 'check':
        return dict(review, action='check', hypothesis=action['hypothesis']['id'])
    if action['action'] == 'refine':
        return dict(review, action='refine', hypotheses=[h['id'] for h in action['supported']])
    if action['action'] == 'stop':
        return dict(review, action='stop', reason=action['reason'])
    if action['action'] not in ('recompare', 'repair') or action.get('hypotheses') != [target]:
        return dict(review, reason='resolve the active hypotheses first', hypotheses=action.get('hypotheses', []))
    expected = 'config_mismatch' if action['action'] == 'recompare' else 'primary_cause_confirmed'
    last = next((r for r in reversed(state['checks']) if r['hypothesis'] == target), None)
    if (not last or last['label'] != expected or not isinstance(last.get('finding'), str)
            or not last['finding'].strip() or not isinstance(last.get('evidence'), list)
            or not last['evidence'] or not all(isinstance(p, str) and p.strip() for p in last['evidence'])):
        return dict(review, reason='record a finding with local evidence', hypothesis=target)
    return None


def _mismatch(module, state, target, finding, root, gate):
    """Record the caller's checked finding only for the current diagnostic step."""
    action = module.next_action(state)
    if (state.get('conclusion') is not None or action['action'] != 'check' or
            action['hypothesis']['id'] != target):
        return False
    _require(isinstance(finding, dict) and set(finding) == {'finding', 'evidence'}
             and isinstance(finding['finding'], str) and finding['finding'].strip()
             and isinstance(finding['evidence'], list) and finding['evidence']
             and all(isinstance(p, str) and p.strip() and (root / p).is_file() for p in finding['evidence'])
             and any(not (root / p).samefile(gate) for p in finding['evidence']),
             'config_mismatch needs a finding and local evidence beyond the failed gate')
    module.record(state, target, 'config_mismatch', finding['finding'], finding['evidence'])
    return True


def _save(module, path, data, files):
    module._write(path, data, create=True)
    files[str(path)] = fingerprint(path, symlinks=False)['sha256']


class Handoff:
    def __init__(self, state, cfg, request, original, root, gate):
        self.diagnosis = _diagnosis()
        target = cfg['hypothesis']
        self.state, self.target, self.request, self.root = state, target, request, root
        trigger = dict(verdict=original['verdict'], profile=original.get('profile'),
                       failing=original.get('failing', []), route=original['route'])
        _require(state['trigger'] == trigger and original.get('execution_mode') == 'stock',
                 'expected the failed stock trigger')
        _require(len({h['id'] for h in state['hypotheses']}) == len(state['hypotheses']),
                 'duplicate diagnosis hypothesis')
        self.inline = 'config_mismatch' in cfg
        added = self.inline and _mismatch(self.diagnosis, state, target, cfg['config_mismatch'], root, gate)
        self.review = _route(self.diagnosis, state, target)
        if self.inline and not added and not self.review:
            self.review = dict(status='needs_review', action='review', reason='check already recorded')
        code = Path(self.diagnosis.__file__)
        self.files = [Path(__file__), code, code.with_name('state_io.py'), Path(case_state.__file__)]
        if self.review:
            return
        for entry in state['inputs']:
            path = root / entry['path']
            _require(path.is_file() and fingerprint(path, symlinks=False)['sha256'] == entry['sha256'],
                     'diagnosis input changed')
            self.files.append(path)
        finding = next(r for r in reversed(state['checks']) if r['hypothesis'] == target)
        self.corrected = finding['label'] == 'config_mismatch'
        for ref in finding['evidence']:
            path = root / ref
            _require(path.is_file() and path.stat().st_size, 'missing diagnosis evidence')
            self.files.append(path)

    def prepare(self, workspace, files, *, fresh):
        if fresh:
            for name in ('diagnosis.json', 'delivery-summary.json', 'finding.json'):
                output = workspace / name
                _require(not output.exists() and not output.is_symlink(), f'{name} already exists')
        if self.inline:
            path = workspace / 'finding.json'
            if fresh:
                _save(self.diagnosis, path, self.state, files)
            else:
                _require(str(path) in files, 'missing saved finding')
                saved = load_json(path)
                self.state['checks'][-1]['at'] = saved['checks'][-1]['at']
                _require(saved == self.state, 'different saved finding')

    def publish(self, workspace, stock, result, files):
        """Generate a checkpoint fragment only after both independent checks succeeded."""
        def ref(path):
            return _rel_path(Path(path), self.root)

        def workload(path, verdict):
            return dict(verdict=verdict, verification='supported_native', evidence=[ref(path)])

        accepted = result['acceptance']
        _require(load_json(accepted).get('execution_mode') == 'patched', 'expected a patched original workload')
        verified = workload(accepted, result['verdict'])
        focused = ref(result['focused_report'])
        settings = ref(result['settings'])
        candidate = dict(id=result['candidate'], base_sha256=self.request['original_contract']['base_sha256'],
                         change_sha256=result['change_sha256'], focused='pass', focused_report=focused,
                         evidence=[focused], original_relation='verified_fix', original_workload=verified)
        delivery = dict(outcome='acceptance_restored', execution_mode='patched', candidate_id=candidate['id'],
                        evidence=[settings, focused, ref(accepted)])
        summary = dict(schema_version=1, original=dict(verified, baseline=workload(stock, 'fail')),
                       candidates=[candidate], delivery=delivery)
        problems = []
        goal = self.request.get('completion_goal', case_state._REPAIR_DEFECT)
        _require(goal in case_state._COMPLETION_GOALS, 'unexpected repair completion goal')
        case_state._delivery_summary(summary, problems, done=True, goal=goal,
                                     failure_policy='diagnose', request=self.request, case_dir=self.root)
        _require(not problems, 'invalid repair evidence: ' + ', '.join(problems))

        limit = self.state.get('max_checks')
        if limit is not None and len(self.state['checks']) >= limit:
            next_step = dict(action='review', reason='diagnostic check limit reached')
        else:
            finding = (f"{candidate['id']} passed the focused regression. "
                       f"Original workload verdict: {result['verdict']}.")
            label = 'config_corrected' if self.corrected else 'primary_cause_confirmed'
            recorded = self.diagnosis.record(self.state, self.target, label, finding, delivery['evidence'])
            _save(self.diagnosis, workspace / 'diagnosis.json', self.state, files)
            next_step = dict(action='audit', recorded=recorded)
            others = [h['id'] for h in self.state['hypotheses']
                      if h['id'] != self.target and h['status'] in ('open', 'supported', 'blocked')]
            if others:
                next_step.update(action='review', remaining=len(others))
        _save(self.diagnosis, workspace / 'delivery-summary.json', summary, files)
        return next_step


def compact(result):
    """Return the next decision. Full paths and identity digests stay in the ledger."""
    if result['status'] == 'verified':
        return {**{k: result[k] for k in ('status', 'attempts', 'candidate', 'verdict')}, **result['handoff']}
    actions = {'paused': 'resume', 'blocked': 'reconcile', 'exhausted': 'diagnose', 'budget_exhausted': 'stop'}
    out = dict(result, action=actions[result['status']])
    if out.get('preferred') is None:
        out.pop('preferred', None)
    return out
