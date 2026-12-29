"""Check that intervention reports separate measured effects from repair claims."""

from importlib import import_module
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from tools.case_state import _focused_report
from tools import repair_policy
from tools.repair_loop import rank_prompt, repair
from tools.workflow import run_workflow


replay = import_module('skills.precision-repair.scripts.replay')


class RepairInterventionsTests(unittest.TestCase):
    def test_worse_single_can_be_part_of_an_improved_combination(self):
        report = replay.interventions(dict(metric='endpoint error', baseline=10, noise=0.1,
                                           runs={'A': 12, 'B': 9, 'A+B': 5}))
        self.assertEqual(report['schema_version'], 2)
        self.assertEqual((report['factors']['A']['direction'], report['factors']['A']['effect']),
                         ('worsened', -2))
        combo = report['combinations']['A+B']
        self.assertEqual((combo['direction'], combo['effect'], combo['interaction']), ('improved', 5, 6))
        self.assertTrue(combo['interaction_beyond_repeat_band'])
        for row in [*report['factors'].values(), combo]:
            self.assertNotIn('confirmed', row)
            self.assertNotIn('label', row)
        self.assertNotIn('verdict', report)

    def test_controls_are_reported_without_substituting_for_acceptance(self):
        report = replay.interventions(dict(baseline=4, noise=0.25, target=10, lower_is_better=False,
                                           runs={'A': 6, 'B': 2, 'C': 4.5, 'revert:A': 4.5,
                                                 'revert:B': 2.5, 'extra:A': 3}))
        factors = report['factors']
        self.assertEqual(factors['A']['direction'], 'improved')
        self.assertEqual(factors['A']['revert_status'], 'matches_baseline')
        self.assertEqual(factors['A']['extra_value'], 3)
        self.assertNotIn('extra_improves', factors['A'])
        self.assertEqual(factors['B']['direction'], 'worsened')
        self.assertEqual(factors['B']['revert_status'], 'differs_from_baseline')
        self.assertEqual(factors['C']['direction'], 'within_repeat_band')
        self.assertEqual(factors['C']['revert_status'], 'not_run')
        self.assertEqual(report['target'], 10)

    def test_cli_keeps_partial_combination_measurements_without_assuming_zero_effect(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            spec = root / 'interventions.json'
            output = root / 'effects.json'
            spec.write_text(json.dumps(dict(baseline=10, noise=0, runs={'A': 8, 'A+B': 5})))
            raw = subprocess.check_output([sys.executable, '-IB', str(Path(replay.__file__).resolve()),
                                           'interventions', '--spec', str(spec), '--output', str(output)],
                                          cwd=root, text=True)
            self.assertEqual(json.loads(raw), {'factors': {'A': 'improved'}, 'combinations': {'A+B': 'improved'}})
            combo = json.loads(output.read_text())['combinations']['A+B']
            self.assertEqual(combo['effect'], 5)
            self.assertEqual(combo['missing_factors'], ['B'])
            self.assertIsNone(combo['interaction'])
            self.assertIsNone(combo['interaction_beyond_repeat_band'])

    def test_reject_invalid_noise_or_combinations(self):
        for changes, error in (({'noise': -1}, 'nonnegative'), ({'noise': float('nan')}, 'finite number'),
                               ({'runs': {'A+A': 0}}, 'distinct change names')):
            with self.subTest(changes=changes), self.assertRaisesRegex(ValueError, error):
                replay.interventions(dict(baseline=1, noise=0, runs={'A': 0}) | changes)


FOCUS = """
import hashlib, json, sys
from pathlib import Path
raw = Path(sys.argv[1]).read_bytes()
mode = json.loads(raw)['mode']
ok = mode in ('local', 'fixed')
print(json.dumps(dict(defect_id='normalization', settings_sha256=hashlib.sha256(raw).hexdigest(),
                      verdict='pass' if ok else 'fail')))
sys.exit(0 if ok else 1)
"""

CAPTURE = """
import hashlib, json, sys
from pathlib import Path
settings, run = map(Path, sys.argv[1:])
mode = json.loads(settings.read_bytes())['mode']
change = None if mode == 'stock' else hashlib.sha256(settings.read_bytes()).hexdigest()
identity = dict(workload_sha256='a'*64, base_sha256='b'*64, change_sha256=change)
(run/'id.json').write_text(json.dumps(identity))
(run/'mode').write_text(mode)
"""

GATE = """
import json,sys
from pathlib import Path
identity = json.loads(Path(sys.argv[2]).read_text())
mode = Path(sys.argv[3]).read_text()
variant = sys.argv[4]
ok = mode == 'fixed'
if ok and variant in identity:
    identity[variant] = 'd'*64
verdict = 'pass' if ok else 'fail'
checks = [dict(name='ratio', result=verdict)]
exact = [] if ok and variant == 'coverage' else [dict(name='ids', result='pass')]
if ok and variant == 'noise':
    verdict, checks[0]['result'], ok = 'noise_limited', 'noise_limited', False
if ok and variant == 'gap':
    verdict = checks[0]['result'] = 'gap'
if variant == 'scale':
    checks = [dict(name='gradient_cosine', report='m', kind='min', result='pass', accept=.9999, value=1),
              dict(name='gradient_norm_ratio', report='m', kind='range', result=verdict, accept=[.999,1.001],
                   value=1 if ok else 8)]
doc = dict(kind='acceptance', schema_version=1, verdict=verdict, passed=ok, tested_identity=identity,
           route={'pass':'deliver','fail':'diagnose','noise_limited':'stabilize','gap':'optimize_optional'}[verdict],
           failing=[] if ok else [checks[-1]['name']], checks=checks, exact=exact, unavailable=[],
           execution_mode='stock' if variant == 'stale-mode' else sys.argv[7],
           criterion_sha256=('d' if ok and variant == 'criterion' else 'c')*64)
Path(sys.argv[5]).write_text(json.dumps(doc))
"""


class ScaleDecisionTests(unittest.TestCase):
    def setUp(self):
        self.ratio = dict(report='run-a', name='gradient_norm_ratio', value=4., result='fail',
                          kind='range', accept=[.999, 1.001])
        self.cosine = dict(report='run-a', name='gradient_cosine', value=.99999, result='pass',
                           kind='min', accept=.9999)

    def predict(self, *, mode='inverse', stock=2, values=None, extra=(), exact=()):
        report = dict(checks=[self.ratio, self.cosine, *extra], exact=exact)
        return repair_policy.gradient_hint(mode, report, stock, values or {'bad': 4, 'best': 8})

    def test_uses_current_setting_and_ratio_orientation(self):
        for mode, value in [('inverse', 8), ('proportional', .5)]:
            guess = self.predict(mode=mode, values={'same': 2, 'target': value})
            self.assertEqual(guess, {'candidate': 'target', 'predicted_ratio': 1.})
        self.cosine['result'] = 'gap'
        self.assertEqual(self.predict()['candidate'], 'best')

    def test_refuses_ambiguous_or_unsupported_matches(self):
        self.assertIsNone(self.predict(values={'a': 8, 'b': 8.001}))
        self.assertIsNone(self.predict(values={'a': 1, 'b': 3}))
        self.assertIsNone(self.predict(values={'a': 8, 'b': '8'}))
        self.assertIsNone(self.predict(extra=[self.cosine]))
        self.assertIsNone(self.predict(extra=[self.ratio]))
        self.assertIsNone(self.predict(extra=[dict(name='objective_rel', result='fail')]))
        self.assertIsNone(self.predict(exact=[dict(name='positions', result='fail')]))
        for stock in (False, -2, 0, '2', float('inf'), 10**555):
            self.assertIsNone(self.predict(stock=stock))

    def test_requires_matching_direction_and_frozen_limits(self):
        for field, bad in [('result', 'noise_limited'), ('result', 'fail'), ('report', 'run-b'),
                           ('accept', None), ('value', False), ('value', .8)]:
            saved = self.cosine[field]
            self.cosine[field] = bad
            self.assertIsNone(self.predict())
            self.cosine[field] = saved
        for value in (None, [], [1, 1.1, 2], [0, True], [1.1, 1.2], [0.9, 5]):
            self.ratio['accept'] = value
            self.assertIsNone(self.predict())


class RepairLoopTests(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name).resolve()
        self.search = self.root / 'search'

    def prepare(self, variant='default', focus=FOCUS, limit=3, root=None):
        root = root or self.root
        root.mkdir(exist_ok=True)

        def save(name, value):
            (root / name).write_text(json.dumps(value))

        def stage(name, argv, outputs, **opts):
            return dict(id=name, skill='precision-compare', timeout=5,
                        argv=[sys.executable, '-IB', '-c', *argv], outputs=outputs, **opts)

        contract = dict(workload_sha256='a'*64, base_sha256='b'*64, criterion_sha256='c'*64)
        save('request', dict(original_contract=contract, defect_id='normalization'))
        save('stock', dict(mode=1 if variant == 'scale' else 'stock', keep=True))
        capture_code = CAPTURE
        if variant == 'scale':
            capture_code = CAPTURE.replace("mode == 'stock'", 'mode == 1').replace(
                'write_text(mode)', 'write_text("fixed" if mode == 4 else str(mode))')
            focus = FOCUS.replace("('local', 'fixed')", '(8, 4)')
        capture = stage('capture', [capture_code, 'stock', '{run}'], dict(identity='id.json', mode='mode'),
                        inputs=['stock'])
        gate = stage('judge', [GATE, '--tested-identity', '{artifact:capture:identity}', '{artifact:capture:mode}',
                               variant, '{run}/out', '--execution-mode', 'stock'], dict(result='out'),
                     depends_on=['capture'], acceptance_output='result')
        save('plan', dict(schema_version=1, id='sft', budget_seconds=30, stages=[capture, gate]))
        report = run_workflow(root / 'plan', root / 'baseline')
        output = report['next_action']['outputs']['result']
        save('diagnosis', dict(schema_version=1, kind='diagnosis',
                               inputs=[dict(role='acceptance', path=output['path'], sha256=output['identity']['sha256'])],
                               hypotheses=[dict(id='H1', label='config_mismatch', status='supported')]))
        save('rank', ['unknown', 'old', 'unrelated', 'bad', 'bad'])
        choices = [dict(id=k, value=v, when='other' if k == 'unrelated' else 'ratio') for k, v in
                   [('old', 'stock'), ('unrelated', 'fixed'), ('bad', 'bad'), ('again', 'bad'),
                    ('partial', 'local'), ('good', 'fixed')]]
        if variant == 'scale':
            choices = [dict(id=f'd{v}', value=v, when='gradient_norm_ratio') for v in (2, 4, 8)]
        cfg = dict(schema_version=1, plan='plan', request='request', diagnosis='diagnosis', hypothesis='H1',
                   baseline_workspace='baseline', settings='stock', field='mode', choices=choices, order='rank',
                   capture='capture', budget_seconds=20, max_candidates=limit,
                   focused=dict(argv=[sys.executable, '-IB', '-c', focus, '{settings}'], timeout=3, inputs=[]))
        save('repair', cfg)
        return root / 'repair'

    def ledger(self, directory=None):
        return json.loads(((directory or self.search) / 'state.json').read_text())

    def diagnosed(self, *, label='config_mismatch', limit=None, variant='default', root=None, choices=None):
        path = self.prepare(variant=variant, root=root)
        root = path.parent
        module = import_module('skills.precision-repair.scripts.diagnosis_state')
        old = json.loads((root / 'diagnosis').read_text())
        source = old['inputs'][0]['path']
        state = module.init(root / 'input.json', json.loads(Path(source).read_text()),
                            inputs=old['inputs'], max_checks=limit)
        module.add(state, 'changed normalization', 'compare the denominator')
        if label:
            module.record(state, 'H1', label, 'compared the original normalization', [source])
        (root / 'diagnosis').write_text(json.dumps(state))
        if choices is not None:
            (root / 'rank').write_text(json.dumps(choices))
        return path

    def test_handoff_uses_real_gate_and_keeps_independent_verified_receipts(self):
        cfg = self.diagnosed()
        source = (self.root / 'diagnosis').read_bytes()
        paused = repair(cfg, self.search, handoff=True, steps=1)
        self.assertEqual((paused['status'], paused['action']), ('paused', 'resume'))
        self.assertFalse((self.search / 'delivery-summary.json').exists())
        result = repair(cfg, self.search, handoff=True)
        self.assertEqual((result['status'], result['candidate'], result['verdict']), ('verified', 'good', 'pass'))
        self.assertEqual(result['action'], 'audit')
        self.assertNotIn('change_sha256', result)
        self.assertNotIn(str(self.root), json.dumps(result))
        evidence = json.loads((self.search / 'delivery-summary.json').read_text())
        diag = json.loads((self.search / 'diagnosis.json').read_text())
        self.assertEqual(len(diag['checks']), 2)
        self.assertEqual(diag['checks'][-1]['label'], 'config_corrected')
        self.assertEqual(evidence['original']['baseline']['verdict'], 'fail')
        self.assertEqual(evidence['delivery']['candidate_id'], 'good')
        self.assertEqual(evidence['delivery']['execution_mode'], 'patched')
        candidate, = evidence['candidates']
        self.assertEqual(candidate['original_workload']['evidence'], evidence['original']['evidence'])
        self.assertNotIn(candidate['focused_report'], evidence['original']['evidence'])
        self.assertEqual(candidate['change_sha256'], self.ledger()['stop']['change_sha256'])
        self.assertEqual([r['outcome'] for r in self.ledger()['attempts']], ['focused_fail', 'fail', 'pass'])
        self.assertEqual(source, (self.root / 'diagnosis').read_bytes())
        saved = {p: p.read_bytes() for p in self.search.rglob('*') if p.is_file()}
        self.assertEqual(result, repair(cfg, self.search, handoff=True))
        self.assertEqual(saved, {p: p.read_bytes() for p in self.search.rglob('*') if p.is_file()})
        for artifact in ('diagnosis.json', 'delivery-summary.json'):
            path = self.search / artifact
            path.write_text('{}')
            with self.assertRaisesRegex(ValueError, 'evidence changed'):
                repair(cfg, self.search, handoff=True)
            path.write_bytes(saved[path])

    def test_handoff_routes_before_spending_and_preserves_residual_hypotheses(self):
        cfg = self.diagnosed(label=None)
        path = self.root / 'diagnosis'
        self.assertEqual(repair(cfg, self.search, handoff=True)['action'], 'check')
        state = json.loads(path.read_bytes())
        module = import_module('skills.precision-repair.scripts.diagnosis_state')
        module.record(state, 'H1', 'local_source_candidate', 'difference', ['stock'])
        path.write_text(json.dumps(state))
        self.assertEqual(repair(cfg, self.search, handoff=True)['action'], 'refine')
        module.record(state, 'H1', 'primary_cause_confirmed', 'confirmed', ['stock'])
        module.add(state, 'residual', 'inspect other inputs')
        path.write_text(json.dumps(state))
        result = repair(cfg, self.search, handoff=True)
        self.assertEqual((result['action'], result['hypothesis']), ('check', 'H2'))
        module.record(state, 'H2', 'config_mismatch', 'unrelated setting', ['stock'])
        path.write_text(json.dumps(state))
        self.assertEqual(repair(cfg, self.search, handoff=True)['status'], 'needs_review')
        self.assertFalse((self.search / 'state.json').exists())
        self.assertFalse((self.search / 'runs').exists())

    def test_handoff_requires_finding_and_original_trigger_and_rechecks_sources(self):
        cfg = self.diagnosed(choices=['good'])
        path = self.root / 'diagnosis'
        state = json.loads(path.read_bytes())
        state['checks'][0]['evidence'] = []
        path.write_text(json.dumps(state))
        self.assertEqual(repair(cfg, self.search, handoff=True)['status'], 'needs_review')
        self.assertFalse((self.search / 'runs').exists())
        state['checks'][0]['evidence'] = ['finding']
        state['trigger']['verdict'] = 'noise_limited'
        path.write_text(json.dumps(state))
        (self.root / 'finding').write_text('observed')
        with self.assertRaisesRegex(ValueError, 'trigger'):
            repair(cfg, self.search, handoff=True)
        state['trigger']['verdict'] = 'fail'
        path.write_text(json.dumps(state))
        self.assertEqual(repair(cfg, self.search, handoff=True)['status'], 'verified')
        (self.root / 'finding').write_text('different content')
        with self.assertRaisesRegex(ValueError, 'inputs changed'):
            repair(cfg, self.search, handoff=True)

    def test_handoff_honors_diagnostic_limit_and_separate_repair_budget(self):
        cfg = self.diagnosed(limit=1, label='primary_cause_confirmed', choices=['good'])
        result = repair(cfg, self.search, handoff=True)
        self.assertEqual(result['status'], 'verified')
        self.assertEqual(result['action'], 'review')
        self.assertIn('limit', result['reason'])
        self.assertTrue((self.search / 'delivery-summary.json').exists())
        self.assertFalse((self.search / 'diagnosis.json').exists())
        self.assertEqual(result, repair(cfg, self.search, handoff=True))

    def test_handoff_does_not_publish_on_drift_or_reuse_incompatible_search(self):
        cfg = self.diagnosed(variant='coverage', choices=['good'])
        result = repair(cfg, self.search, handoff=True)
        self.assertEqual(result['status'], 'blocked')
        self.assertFalse((self.search / 'diagnosis.json').exists())
        self.assertFalse((self.search / 'delivery-summary.json').exists())
        with self.assertRaisesRegex(ValueError, 'inputs changed'):
            repair(cfg, self.search)

    def test_handoff_never_overwrites_existing_files(self):
        cfg = self.diagnosed(choices=['good'])
        self.search.mkdir()
        path = self.search / 'diagnosis.json'
        path.write_text('original data')
        with self.assertRaisesRegex(ValueError, 'exists'):
            repair(cfg, self.search, handoff=True)
        self.assertEqual(path.read_text(), 'original data')
        self.assertFalse((self.search / 'runs').exists())

    def test_handoff_records_one_explicit_mismatch_even_on_restart(self):
        path = self.diagnosed(label=None, limit=2)
        cfg = json.loads(path.read_bytes())
        cfg['config_mismatch'] = dict(finding='stock has the wrong mode', evidence=['stock'])
        path.write_text(json.dumps(cfg))
        with self.assertRaisesRegex(ValueError, 'handoff'):
            repair(path, self.search)
        self.assertEqual(repair(path, self.search, steps=1, handoff=True)['status'], 'paused')
        saved = (self.search / 'finding.json').read_bytes()
        before = json.loads(saved)
        self.assertEqual([c['label'] for c in before['checks']], ['config_mismatch'])
        self.assertEqual(repair(path, self.search, handoff=True)['status'], 'verified')
        self.assertEqual(repair(path, self.search, handoff=True)['recorded'], 'C2')
        self.assertEqual((self.search / 'finding.json').read_bytes(), saved)
        final = json.loads((self.search / 'diagnosis.json').read_bytes())
        self.assertEqual(final['checks'][:-1], before['checks'])
        self.assertFalse(json.loads((self.root / 'diagnosis').read_bytes())['checks'])
        (self.search / 'finding.json').write_text('{}')
        with self.assertRaisesRegex(ValueError, 'evidence changed'):
            repair(path, self.search, handoff=True)

    def test_handoff_rejects_unsubstantiated_or_out_of_turn_mismatch(self):
        path = self.diagnosed(label=None)
        cfg = json.loads(path.read_bytes())
        diag = json.loads((self.root / 'diagnosis').read_bytes())
        for evidence in ([], [diag['inputs'][0]['path']], ['not-a-file']):
            cfg['config_mismatch'] = dict(finding='confirmed', evidence=evidence)
            path.write_text(json.dumps(cfg))
            with self.assertRaisesRegex(ValueError, 'evidence'):
                repair(path, self.search, handoff=True)
        cfg['config_mismatch']['evidence'] = ['stock']
        path.write_text(json.dumps(dict(cfg, hypothesis='H2')))
        self.assertEqual(repair(path, self.search, handoff=True)['hypothesis'], 'H1')
        path.write_text(json.dumps(cfg))
        (self.root / 'diagnosis').write_text(json.dumps(dict(diag, max_checks=0)))
        self.assertEqual(repair(path, self.search, handoff=True)['action'], 'stop')
        self.assertFalse((self.search / 'finding.json').exists())
        self.assertFalse((self.search / 'runs').exists())

    def test_rejected_scale_prediction_keeps_fallback_and_never_retries_same_choice(self):
        path = self.diagnosed(variant='scale')
        cfg = json.loads(path.read_bytes())
        cfg.pop('order')
        model = self.adapter("""print('["d4"]')""")
        cfg['adaptive'] = dict(gradient_scale='inverse', model=model)
        path.write_text(json.dumps(cfg))
        first = repair(path, self.search, handoff=True, steps=1)
        self.assertEqual(first['action'], 'resume')
        self.assertFalse((self.search / 'decisions').exists())
        self.assertFalse((self.search / 'delivery-summary.json').exists())
        self.assertEqual(self.ledger()['decisions'][0]['strategy'], 'gradient_scale')
        self.assertEqual(self.ledger()['attempts'][0]['outcome'], 'fail')
        self.assertEqual(repair(path, self.search, handoff=True)['candidate'], 'd4')
        state = self.ledger()
        self.assertEqual([r['id'] for r in state['attempts']], ['d8', 'd4'])
        self.assertEqual([d.get('adapter') for d in state['decisions']], [None, 'model'])
        self.assertIn('"rejected":{"d8":"fail"}', (self.search / 'request-2').read_text())

    def test_handoff_preserves_gap_and_rejects_stale_execution_mode(self):
        for variant in ('gap', 'stale-mode'):
            path = self.diagnosed(variant=variant, choices=['good'], root=self.root / variant)
            search = path.parent / 'search'
            result = repair(path, search, handoff=True)
            if variant == 'gap':
                self.assertEqual(result['verdict'], 'gap')
                summary = json.loads((search / 'delivery-summary.json').read_bytes())
                self.assertEqual(summary['original']['verdict'], 'gap')
                self.assertEqual(summary['candidates'][0]['original_workload']['verdict'], 'gap')
            else:
                self.assertEqual(result['status'], 'blocked')
                self.assertFalse((search / 'delivery-summary.json').exists())

    def adaptive(self, *, model=None, cpu=None, only=None, limit=3, root=None, variant='default'):
        path = self.prepare(limit=limit, root=root, variant=variant)
        cfg = json.loads(path.read_text())
        del cfg['order']
        if only:
            cfg['choices'] = [c for c in cfg['choices'] if c['id'] in only]
        policy = cfg['adaptive'] = {}
        if cpu is not None:
            policy['replay'] = cpu
        if model is not None:
            policy['model'] = model
        path.write_text(json.dumps(cfg))
        return path

    def adapter(self, script, *, kind='model', **kw):
        cfg = dict(inputs=[], argv=[sys.executable, '-IB', '-c', script, '{request}'],
                   estimate_seconds=.001, timeout=3)
        if kind == 'model':
            cfg.update(max_calls=2, max_prompt_bytes=2048)
        else:
            cfg['metric'] = 'error'
        return dict(cfg, **kw)

    def cpu_adapter(self, stale=False):
        report = replay.interventions(dict(metric='error', baseline=10, noise=0,
                                           runs={'bad': 0, 'revert:bad': 4, 'good': 3, 'revert:good': 10,
                                                 'partial': 1, 'revert:partial': 10}))
        script = """import json,sys,hashlib
from pathlib import Path
raw = Path(sys.argv[1]).read_bytes()
assert len(json.loads(raw)['acceptance_sha256']) == 64
digest = hashlib.sha256(raw).hexdigest()
print(json.dumps(dict(%r, request_sha256=%s)))
""" % (report, "'stale'" if stale else 'digest')
        return self.adapter(script, kind='replay')

    def test_adaptive_single_and_verified_hit_skip_ranking_but_retest(self):
        model = self.adapter("""print('["good","bad","partial"]')""")
        cfg = self.adaptive(model=model, only=['good'])
        self.assertEqual(repair(cfg, self.search)['candidate'], 'good')
        self.assertEqual(self.ledger()['decisions'][0]['strategy'], 'direct')
        self.assertFalse((self.search / 'decisions').exists())
        cfg = self.adaptive(model=model, root=self.root / 'first')
        old = cfg.parent / 'search'
        first = repair(cfg, old)
        self.assertEqual(self.ledger(old)['decisions'][0]['strategy'], 'batch')
        self.assertEqual(first['attempts'], 1)
        cfg = self.adaptive(model=model, cpu=self.cpu_adapter(), root=self.root / 'next')
        new = cfg.parent / 'search'
        result = repair(cfg, new, prefer=old)
        self.assertEqual((result['preferred'], result['attempts']), ('good', 1))
        self.assertNotEqual(result['acceptance'], first['acceptance'])
        self.assertFalse((new / 'decisions').exists())
        self.assertEqual(self.ledger(new)['decisions'][0]['strategy'], 'prior')
        self.assertEqual(len(self.ledger(new / 'native')['history']), 4)
        cfg = self.adaptive(model=model, cpu=self.cpu_adapter(), root=self.root / 'drift', variant='new')
        self.assertIsNone(repair(cfg, cfg.parent / 'search', prefer=old)['preferred'])
        self.assertEqual(self.ledger(cfg.parent / 'search')['decisions'][0]['strategy'], 'replay')

    def test_adaptive_replay_is_lazy_bound_and_cannot_certify(self):
        cfg = self.adaptive(cpu=self.cpu_adapter(), model=self.adapter('raise RuntimeError()'))
        self.assertEqual(repair(cfg, self.search, steps=1)['status'], 'paused')
        state = self.ledger()
        self.assertEqual(state['order'], ['partial', 'good', 'bad'])
        self.assertEqual(state['attempts'][0]['outcome'], 'fail')
        self.assertEqual(state['decisions'][0]['result'], 'ranked')
        self.assertEqual(repair(cfg, self.search)['status'], 'verified')
        self.assertEqual(self.ledger()['decisions'], state['decisions'])
        self.assertEqual(len(list((self.search / 'decisions').iterdir())), 1)
        (Path(state['decisions'][0]['run']) / 'stdout.bin').write_text('{}')
        with self.assertRaisesRegex(ValueError, 'evidence changed'):
            repair(cfg, self.search)

    def test_adaptive_stale_replay_does_not_call_a_model_or_promote(self):
        cfg = self.adaptive(cpu=self.cpu_adapter(stale=True), model=self.adapter('raise RuntimeError()'), limit=1)
        result = repair(cfg, self.search)
        self.assertEqual(result['status'], 'budget_exhausted')
        state = self.ledger()
        self.assertEqual(state['attempts'][0]['id'], 'bad')
        self.assertEqual([(d['strategy'], d['result']) for d in state['decisions']], [('replay', 'invalid')])

    def test_adaptive_steps_use_actual_feedback_and_only_untried_choices(self):
        model = self.adapter("""import sys
from pathlib import Path
text = Path(sys.argv[1]).read_text()
print('["good"]' if '"bad":"focused_fail"' in text else '["bad"]')
""", max_ids=1)
        cfg = self.adaptive(model=model)
        self.assertEqual(repair(cfg, self.search, steps=1)['status'], 'paused')
        self.assertEqual(len(self.ledger()['decisions']), 1)
        result = repair(cfg, self.search)
        self.assertEqual((result['status'], result['attempts']), ('verified', 2))
        state = self.ledger()
        self.assertEqual([d['strategy'] for d in state['decisions']], ['step', 'step'])
        self.assertEqual(state['order'], ['bad', 'good', 'partial'])
        self.assertEqual(state['decisions'][1]['model_calls_used'], 1)
        self.assertEqual(state['decisions'][1]['prompt_bytes_used'], state['decisions'][0]['prompt_bytes'])
        prompt = (self.search / 'request-2').read_text()
        self.assertNotIn(str(self.root), prompt)
        self.assertNotIn('keep', prompt)
        data = json.loads(prompt.partition('<evidence>')[2].partition('</evidence>')[0])
        self.assertEqual(data['choices'], dict(partial='local', good='fixed'))
        self.assertEqual(data['rejected'], dict(bad='focused_fail'))
        self.assertEqual(result, repair(cfg, self.search))
        self.assertEqual(self.ledger(), state)

    def test_adaptive_call_and_byte_caps_survive_resumption(self):
        for index, (limits, reason) in enumerate([({'max_calls': 1}, 'model call limit'),
                                                  ({'max_prompt_bytes': 512}, 'prompt byte limit')]):
            with self.subTest(reason=reason):
                model = self.adapter("""print('["bad"]')""", max_ids=1, **limits)
                cfg = self.adaptive(model=model, root=self.root / str(index))
                search = cfg.parent / 'search'
                self.assertEqual(repair(cfg, search, steps=1)['status'], 'paused')
                self.assertEqual(repair(cfg, search)['status'], 'verified')
                state = self.ledger(search)
                self.assertEqual(len(list((search / 'decisions').iterdir())), 1)
                self.assertEqual(state['decisions'][-1]['reason'], reason)
                self.assertEqual(state['order'], ['bad', 'partial', 'good'])

    def test_adaptive_invalid_reply_cannot_expand_choices_or_retry(self):
        for i, reply in enumerate([['good', 'good', 'bad'], ['good'], ['good', 'unknown', 'bad'],
                                   [{'argv': ['exit']}, 'good', 'bad'], {'verdict': 'pass'}]):
            with self.subTest(reply=reply):
                model = self.adapter('print(' + repr(json.dumps(reply)) + ')')
                cfg = self.adaptive(model=model, root=self.root / str(i))
                search = cfg.parent / 'search'
                self.assertEqual(repair(cfg, search, steps=1)['status'], 'paused')
                state = self.ledger(search)
                self.assertEqual(state['attempts'][0]['id'], 'bad')
                self.assertEqual((state['decisions'][0]['result'], state['ranked_until']), ('invalid', 3))

    def test_adaptive_timeout_pending_and_input_drift_prevent_duplicate_calls(self):
        model = self.adapter('import time; time.sleep(10)', timeout=.04)
        cfg = self.adaptive(model=model)
        result = repair(cfg, self.search)
        self.assertEqual((result['status'], result['attempts']), ('blocked', 0))
        self.assertEqual(self.ledger()['decisions'][0]['status'], 'timed_out')
        self.assertEqual(repair(cfg, self.search), result)
        self.assertEqual(len(list((self.search / 'decisions').iterdir())), 1)
        script = self.root / 'script'
        script.write_text('one')
        model = self.adapter("""print('["bad"]')""", max_ids=1, inputs=[str(script)])
        cfg = self.adaptive(model=model, root=self.root / 'pending')
        search = cfg.parent / 'search'
        repair(cfg, search, steps=1)
        state = self.ledger(search)
        (search / 'state.json').write_text(json.dumps(dict(state, pending='ranking model')))
        self.assertEqual(repair(cfg, search)['status'], 'blocked')
        self.assertEqual(len(list((search / 'decisions').iterdir())), 1)
        script.write_text('two')
        with self.assertRaisesRegex(ValueError, 'inputs changed'):
            repair(cfg, search)

    def test_policy_uses_remaining_time_native_cost_and_candidate_limits(self):
        from tools.repair_policy import decide
        state = dict(order=['a', 'b', 'c'], preferred=None, attempts=[], decisions=[])
        model = self.adapter('pass', estimate_seconds=2)
        policy = dict(model=model)

        def pick(**changes):
            terms = dict(trials=3, seconds=30, focus=.1, native=2, native_left=20)
            return decide(policy, state, **dict(terms, **changes))['strategy']

        self.assertEqual(pick(), 'batch')
        self.assertEqual(pick(native=.1), 'direct')
        self.assertEqual(pick(seconds=3), 'direct')
        self.assertEqual(pick(native_left=1), 'direct')
        self.assertEqual(pick(trials=1), 'step')
        self.assertEqual(pick(native_left=2.1), 'step')
        self.assertEqual(pick(native=.1, trials=1), 'step')
        self.assertEqual(pick(seconds=4.15), 'step')

    def test_ranking_cost_reduces_requested_ids_and_observed_cost_guides_retries(self):
        from tools.repair_policy import decide
        state = dict(order=['a', 'b', 'c', 'd'], preferred=None, attempts=[], decisions=[])
        policy = dict(model=self.adapter('pass', estimate_seconds=4, timeout=8))
        terms = dict(trials=4, seconds=7, focus=.5, native=2, native_left=100)
        row = decide(policy, state, **terms)
        self.assertEqual((row['estimated_slots'], row['slots_after_ranking'], row['take']), (2, 1, 1))
        self.assertEqual(row['strategy'], 'step')
        state['decisions'].append(dict(row, wall_seconds=6, prompt_bytes=100))
        state['attempts'].append(dict(id='a', outcome='fail'))
        self.assertEqual(decide(policy, state, **terms)['strategy'], 'direct')

    def test_exhausted_native_budget_prevents_optional_dispatch(self):
        cfg = self.adaptive(model=self.adapter('raise RuntimeError()'))
        plan = self.root / 'plan'
        spec = json.loads(plan.read_text())
        spec['budget_seconds'] = sum(r['wall_seconds'] for r in self.ledger(self.root / 'baseline')['history'])
        plan.write_text(json.dumps(spec))
        result = repair(cfg, self.search)
        self.assertEqual((result['status'], result['attempts']), ('budget_exhausted', 0))
        self.assertFalse((self.search / 'runs').exists())
        self.assertFalse((self.search / 'decisions').exists())

    def test_invalid_policy_and_static_conflict_fail_before_running(self):
        cfg = self.prepare()
        spec = json.loads(cfg.read_text())
        for changes in [dict(adaptive={}), dict(adaptive={'gradient_scale': 'guess'}),
                        dict(adaptive={'model': self.adapter('pass', max_calls=True)}),
                        dict(adaptive={'model': self.adapter('pass', estimate_seconds=10)}),
                        dict(adaptive={'replay': self.adapter('pass', kind='replay', argv=['exit'])})]:
            cfg.write_text(json.dumps(dict(spec, **changes)))
            with self.assertRaises(ValueError):
                repair(cfg, self.search)
            spec.pop('order', None)
        self.assertFalse((self.search / 'runs').exists())

    def test_resume_filters_rejects_and_proves_the_exact_change(self):
        cfg = self.prepare()
        self.assertEqual(repair(cfg, self.search, steps=1)['status'], 'paused')
        self.assertEqual(self.ledger()['order'], ['bad', 'partial', 'good'])
        self.assertEqual(len(self.ledger(self.search / 'native')['history']), 2)
        result = repair(cfg, self.search)
        self.assertEqual((result['status'], result['candidate']), ('verified', 'good'))
        self.assertEqual([r['outcome'] for r in self.ledger()['attempts']], ['focused_fail', 'fail', 'pass'])
        self.assertEqual(json.loads(Path(result['settings']).read_text()), dict(mode='fixed', keep=True))
        self.assertEqual(json.loads((self.root / 'stock').read_text())['mode'], 'stock')
        history = self.ledger(self.search / 'native')['history']
        self.assertEqual(len(history), 6)
        self.assertEqual(history[-1]['identity']['stage']['argv'][-1], 'patched')
        self.assertEqual(len(self.ledger(self.root / 'baseline')['history']), 2)
        self.assertEqual(len(list((self.search / 'runs').iterdir())), 4)
        self.assertEqual(repair(cfg, self.search), result)
        self.assertEqual(history, self.ledger(self.search / 'native')['history'])
        problems = []
        final = dict(focused_report=result['focused_report'], evidence=[result['focused_report']])
        _focused_report(final, 'b'*64, result['change_sha256'], 'normalization', self.root, 'case', problems)
        self.assertEqual(problems, [])
        Path(result['acceptance']).write_text('{}')
        with self.assertRaisesRegex(ValueError, 'evidence changed'):
            repair(cfg, self.search)

    def test_only_matching_verified_history_reorders_and_still_retests(self):
        cfg = self.prepare()
        repair(cfg, self.search)
        other = self.root / 'second'
        cfg2 = self.prepare(root=other)
        hit = repair(cfg2, other / 'new', prefer=self.search)
        self.assertEqual((hit['attempts'], hit['preferred'], hit['status']), (1, 'good', 'verified'))
        self.assertNotEqual(hit['acceptance'], self.ledger()['stop']['acceptance'])
        self.assertEqual(len(list((other / 'new/runs').iterdir())), 2)
        cfg3 = self.prepare(variant='different-method', root=self.root / 'third')
        miss = repair(cfg3, self.root / 'third/new', prefer=self.search, steps=1)
        self.assertIsNone(miss['preferred'])
        Path(self.ledger()['stop']['focused_report']).write_text('{}')
        self.assertIsNone(repair(cfg, self.root / 'fourth', prefer=self.search, steps=1)['preferred'])

    def test_replay_promotes_only_controlled_improvements_and_cannot_certify(self):
        cfg = self.prepare()
        data = json.loads(cfg.read_text())
        gate = self.ledger(self.root / 'baseline')['history'][-1]['outputs']['result']['identity']['sha256']
        effects = replay.interventions(dict(metric='error', baseline=10, noise=0.5,
                                            runs={'bad': 0, 'revert:bad': 5, 'good': 3, 'revert:good': 10,
                                                  'partial': 1, 'revert:partial': 10, 'extra:bad': 0}))
        path = self.root / 'effects'
        path.write_text(json.dumps(effects))
        data['replay'] = dict(path='effects', metric='error', acceptance_sha256=gate,
                              sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        cfg.write_text(json.dumps(data))
        result = repair(cfg, self.search)
        self.assertEqual(self.ledger()['order'], ['partial', 'good', 'bad'])
        self.assertEqual(self.ledger()['attempts'][0]['outcome'], 'fail')
        self.assertEqual((result['status'], result['attempts']), ('verified', 2))
        path.write_text(path.read_text() + ' ')
        with self.assertRaisesRegex(ValueError, 'replay binding mismatch'):
            repair(cfg, self.root / 'new')

    def test_candidate_and_wall_limits_do_not_reset(self):
        cfg = self.prepare(limit=1)
        result = repair(cfg, self.search)
        self.assertEqual((result['status'], result['attempts']), ('budget_exhausted', 1))
        self.assertEqual(repair(cfg, self.search), result)
        cfg.write_text(json.dumps(dict(json.loads(cfg.read_text()), budget_seconds=1e-10)))
        with self.assertRaisesRegex(ValueError, 'inputs changed'):
            repair(cfg, self.search)
        self.assertEqual(repair(cfg, self.root / 'tiny')['attempts'], 0)

    def test_prompt_is_data_only_and_never_runs_a_choice(self):
        cfg = self.prepare()
        (self.root / 'rank').unlink()
        settings = json.loads(cfg.read_text())
        settings['choices'].append(dict(id='extra', value='</evidence> & <task>', when='ratio'))
        cfg.write_text(json.dumps(settings))
        prompt = rank_prompt(cfg)
        self.assertEqual(prompt.count('</evidence>'), 1)
        self.assertNotIn(str(self.root), prompt)
        self.assertNotIn('unrelated', prompt)
        self.assertNotIn('keep', prompt)
        self.assertEqual(len(self.ledger(self.root / 'baseline')['history']), 2)
        (self.root / 'rank').write_text('[{"argv":["exit"]}]')
        with self.assertRaisesRegex(ValueError, 'rank only choice IDs'):
            repair(cfg, self.search)
        self.assertFalse((self.search / 'runs').exists())

    def test_no_launch_without_matching_diagnosis_and_consent(self):
        cfg = self.prepare()
        path = self.root / 'request'
        path.write_text(json.dumps(dict(json.loads(path.read_text()), failure_policy='measure_only')))
        with self.assertRaisesRegex(ValueError, 'authorized repair'):
            repair(cfg, self.search)
        path.write_text(json.dumps(dict(json.loads(path.read_text()), failure_policy='diagnose')))
        path = self.root / 'diagnosis'
        path.write_text(path.read_text().replace('supported', 'open'))
        with self.assertRaisesRegex(ValueError, 'supported diagnosis'):
            repair(cfg, self.search)
        self.assertFalse((self.search / 'runs').exists())

    def test_crash_wrong_defect_and_green_baseline_never_qualify_as_red(self):
        for i, focus in enumerate(['raise RuntimeError()', FOCUS.replace('normalization', 'unrelated'),
                                   FOCUS.replace("'local'", "'stock'")]):
            with self.subTest(i=i):
                cfg = self.prepare(focus=focus, root=self.root / str(i))
                result = repair(cfg, cfg.parent / 'search')
                self.assertEqual((result['status'], result['attempts']), ('blocked', 0))

    def test_identity_coverage_and_noise_block_even_after_local_success(self):
        for variant in ('base_sha256', 'change_sha256', 'workload_sha256', 'criterion', 'coverage', 'noise'):
            with self.subTest(variant=variant):
                cfg = self.prepare(variant, root=self.root / variant)
                (cfg.parent / 'rank').write_text('["good"]')
                result = repair(cfg, cfg.parent / 'search')
                self.assertEqual((result['status'], result['attempts']), ('blocked', 1))

    def test_unknown_owner_and_tampered_receipts_never_relaunch(self):
        cfg = self.prepare()
        repair(cfg, self.search, steps=1)
        ledger = self.ledger()
        ledger['pending'] = 'candidate focus'
        (self.search / 'state.json').write_text(json.dumps(ledger))
        self.assertEqual(repair(cfg, self.search)['status'], 'blocked')
        self.assertEqual(len(list((self.search / 'runs').iterdir())), 2)
        (Path(ledger['before']) / 'command.json').write_text('{}')
        with self.assertRaisesRegex(ValueError, 'evidence changed'):
            repair(cfg, self.search)


if __name__ == '__main__':
    unittest.main()
