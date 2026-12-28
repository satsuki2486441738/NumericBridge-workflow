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
doc = dict(kind='acceptance', schema_version=1, verdict=verdict, passed=ok, tested_identity=identity,
           route={'pass':'deliver','fail':'diagnose','noise_limited':'stabilize'}[verdict],
           failing=[] if ok else ['ratio'], checks=checks, exact=exact, unavailable=[],
           criterion_sha256=('d' if ok and variant == 'criterion' else 'c')*64)
Path(sys.argv[5]).write_text(json.dumps(doc))
"""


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
        save('stock', dict(mode='stock', keep=True))
        capture = stage('capture', [CAPTURE, 'stock', '{run}'], dict(identity='id.json', mode='mode'),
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
        cfg = dict(schema_version=1, plan='plan', request='request', diagnosis='diagnosis', hypothesis='H1',
                   baseline_workspace='baseline', settings='stock', field='mode', choices=choices, order='rank',
                   capture='capture', budget_seconds=20, max_candidates=limit,
                   focused=dict(argv=[sys.executable, '-IB', '-c', focus, '{settings}'], timeout=3, inputs=[]))
        save('repair', cfg)
        return root / 'repair'

    def ledger(self, directory=None):
        return json.loads(((directory or self.search) / 'state.json').read_text())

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
