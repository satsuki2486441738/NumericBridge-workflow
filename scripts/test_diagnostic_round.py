"""Offline regression across synthetic serving and SFT diagnostic rounds."""

from copy import deepcopy
from hashlib import sha256
from importlib import import_module
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest


rounds = import_module('skills.precision-repair.scripts.diagnostic_round')
diagnosis = import_module('skills.precision-repair.scripts.diagnosis_state')
compare = import_module('skills.precision-compare.scripts.acceptance')
triage = import_module('skills.precision-repair.scripts.triage').triage


def scalars(**metrics):
    return dict(kind='scalar-metrics', metrics=metrics)


class TriageTests(unittest.TestCase):
    def test_repeated_measurements_keep_failing_coordinates_in_both_orders(self):
        bad = scalars(gradient_norm_ratio=2, gradient_cosine=1)
        good = scalars(gradient_norm_ratio=1, gradient_cosine=1)
        for order in ([('pre', bad), ('post', good)], [('post', good), ('pre', bad)]):
            first = triage(compare.evaluate(order))['next']
            self.assertEqual(first['evidence']['norm_ratio'], 2)
            self.assertEqual(first['evidence']['report'], 'pre')
        scores = scalars(target_logprob_mae=0, target_logprob_p99=0)
        losses = dict(kind='scalar-metrics', objective_pairs={'policy': [1, 2], 'aux': [1, 1]})
        result = triage(compare.evaluate([('losses', losses), ('scores', scores)]))['next']
        self.assertEqual(result['evidence']['objective_rel'], .5)
        self.assertEqual(result['evidence']['detail'], {'objective': 'policy'})

    def test_absent_unjudged_unrelated_or_noisy_control_is_not_a_pass(self):
        bad = scalars(gradient_norm_ratio=2)
        for rows in [[('a', bad)], [('a', bad), ('b', scalars(gradient_cosine=1))],
                     [('a', scalars(gradient_norm_ratio=2, gradient_cosine=None))]]:
            result = triage(compare.evaluate(rows))['next']
            self.assertIn('gradient_cosine', result['check'])
            self.assertNotIn('denominator', result['cause'])
        loss = scalars(objective_rel=.2)
        self.assertNotIn('loss reduction', triage(compare.evaluate([('a', loss)]))['next']['cause'])
        bad_scores = scalars(target_logprob_mae=.5, target_logprob_p99=1)
        noisy = compare.evaluate([('loss', loss), ('scores', bad_scores)], noise=[('scores', 'rep', bad_scores)])
        causes = [c['cause'] for c in triage(noisy)['candidates']]
        self.assertIn('run-to-run nondeterminism', causes)
        self.assertNotIn('loss reduction, mask or coefficient', causes)

    def test_mixed_noise_is_not_the_scaling_evidence(self):
        hard = scalars(gradient_norm_ratio=2, gradient_cosine=1)
        noisy = scalars(gradient_norm_ratio=3, gradient_cosine=1)
        report = compare.evaluate([('a', hard), ('b', noisy)], noise=[('b', 'rep', noisy)])
        self.assertEqual(triage(report)['next']['evidence']['norm_ratio'], 2)
        noise_only = compare.evaluate([('b', noisy)], noise=[('b', 'rep', noisy)])
        self.assertEqual([c['cause'] for c in triage(noise_only)['candidates']], ['run-to-run nondeterminism'])

    def test_sparse_error_never_pairs_different_reports(self):
        a = scalars(target_logprob_mae=.1, target_logprob_p99=.6)
        b = scalars(target_logprob_mae=.001, target_logprob_p99=.003)
        self.assertEqual(triage(compare.evaluate([('a', a), ('b', b)]))['next']['cause'],
                         'broad numerical difference')
        a['metrics']['target_logprob_mae'] = .001
        rows = [(key, dict(kind='target-scores', metrics={'max_coordinate': key})) for key in ('a', 'b')]
        sparse = triage(compare.evaluate([('a', a), ('b', b)]), iter(rows))['next']['evidence']
        self.assertEqual([e['max_coordinate'] for e in sparse if 'max_coordinate' in e], ['a'])

    def test_iterable_reports_and_exact_aliases(self):
        result = triage({}, iter([('r', {'kind': 'nonfinite_tensors'})]))
        self.assertIn('nonfinite', result['next']['cause'])
        for name in ('token-ids', 'token_ids'):
            exact = dict(kind='exact-checks', checks={name: False})
            first = triage(compare.evaluate([('exact', exact)]))['next']
            self.assertIn('tokenizer', first['check'])
            self.assertEqual(first['evidence']['name'], name)

    def test_community_overlap_keeps_existing_pr_and_distinct_cases(self):
        url = 'https://github.com/example/project/pull/10'
        related = dict(id='A', issues=[dict(id='x', title='setting')])
        match = dict(related, category='repair', title='setting')
        defect = dict(case_id='A', issue_id='x', upstream_prs=[{'url': url}])
        for matches in ([], [match, match]):
            doc = dict(matches=matches, related=[related, related, dict(related, id='B')],
                       known_defects=[defect, defect])
            rows = triage({}, community={'structuredContent': doc})['candidates']
            self.assertEqual(len(rows), 2)
            self.assertEqual(rows[0]['evidence']['upstream_prs'], [url])
            self.assertIn('existing_upstream_pr', rows[0]['check'])
            self.assertNotIn('upstream_prs', rows[1]['evidence'])


def digest(value):
    return sha256(value.encode()).hexdigest()


def probe(task='inference', *, untapped='same', tapped='same'):
    stock = dict(side='B', run_id=f'{task}-stock', workload_sha256=digest(task+' request'),
                 runtime_sha256=digest('synthetic environment'), schedule_sha256=digest('actual batch order'),
                 coordinates_sha256=digest(task+' coordinates'), endpoint_sha256=digest(untapped),
                 expected=24, observed=24, evidence=f'{task}-stock.json')
    return dict(schema_version=1, untapped=stock, tapped=stock | dict(
        run_id=f'{task}-tap', evidence=f'{task}-tapped.json', endpoint_sha256=digest(tapped)))


def check(id_, kind='offline', *, estimate=0, phase='planned', **extra):
    return dict(id=id_, fingerprint=digest(id_), kind=kind, phase=phase,
                question='Does the measured boundary account for the difference?',
                on_match='Narrow to this boundary', on_mismatch='Investigate its incoming state',
                estimated_accelerator_seconds=estimate) | extra


def ledger(*checks, cap=120, count=4):
    return dict(schema_version=1, trigger=dict(verdict='fail', evidence='acceptance.json'),
                accelerator_seconds_limit=cap, check_limit=count, checks=list(checks))


localizer = import_module('skills.precision-repair.scripts.localize')
replay = import_module('skills.precision-repair.scripts.replay')


class OfflineControlTests(unittest.TestCase):
    def test_distance_preserves_strided_masked_and_paired_zero_rows(self):
        import numpy as np
        rng = np.random.default_rng(153)
        a, b = rng.normal(size=(2, 8, 19))
        a[1] = b[1] = 0
        a[4] = np.nan
        for x, y in ((a, b), (np.asfortranarray(a), b), (a[:, ::-1], b[:, ::-1])):
            mask = np.arange(len(a)) != 4
            left, right = x[mask], y[mask]
            nu, nv = (np.linalg.norm(v, axis=1) for v in (left, right))
            ok = nu > 0
            cosine = (left[ok] * right[ok]).sum(axis=1) / (nu[ok] * nv[ok])
            expected = float(1 - np.clip(cosine, -1, 1).mean())
            self.assertEqual(replay.distance(x, y, mask), expected)

    def test_identical_vectors_have_zero_distance_even_with_irrational_norms(self):
        import numpy as np
        a = np.asarray([[1., 2.]])
        self.assertEqual(replay.distance(a, a.copy()), 0.0)
        self.assertEqual(localizer.from_arrays(dict(x=a), dict(x=a), ['x'])['next']['action'], 'none')

    def test_first_drop_uses_the_original_prefix_at_one_ulp(self):
        import math
        import statistics
        prior = [.999, .998, .9991, .9988]
        cutoff = statistics.fmean(prior) - 3 * statistics.stdev(prior)
        for final in (math.nextafter(cutoff, 0.), cutoff, math.nextafter(cutoff, 1.)):
            rows = [dict(name=str(i), c_out=v) for i, v in enumerate(prior + [final])]
            report = localizer.localize(rows)
            first = [c['name'] for c in report['candidates'] if 'first_drop' in c['reason']]
            self.assertEqual(first, ['4'] if final < cutoff else [])

    def test_decimal_noise_tie_and_next_representable_drop(self):
        import math
        for noise in (.001, .01, .1):
            rows = [dict(name=str(i), c_out=1.) for i in range(3)]
            rows.append(dict(name='limit', c_out=1 - noise, noise=noise))
            self.assertEqual(localizer.localize(rows)['next']['action'], 'none')
            rows[-1]['c_out'] = math.nextafter(1 - noise, 0)
            self.assertEqual(localizer.localize(rows)['next']['boundary'], 'limit')

    def test_bad_mask_values_are_not_truthy_tokens(self):
        import numpy as np
        a = np.eye(2)
        for mask in ([1., np.nan], [1, 2]):
            with self.assertRaises(ValueError):
                replay.distance(a, a, mask)
            with self.assertRaises(ValueError):
                localizer.from_arrays(dict(x=a), dict(x=a), ['x'], mask=mask)

    def test_first_drop_inside_repeat_variation_does_not_request_a_replay(self):
        rows = [dict(name=str(i), c_out=1.) for i in range(3)]
        rows.append(dict(name='noise', c_out=.999, noise=.006, children=['diagnostic']))
        self.assertEqual(localizer.localize(rows)['next']['action'], 'none')
        rows.append(dict(name='signal', c_out=.8, noise=.006))
        report = localizer.localize(rows)
        self.assertEqual(report['next']['boundary'], 'signal')
        self.assertEqual([r['reason'] for r in report['candidates']], ['largest_growth+first_drop'])
        with self.assertRaises(ValueError):
            localizer.localize(rows, noise={'noise': -1})

    def test_repeat_coverage_selection_and_mask_must_match(self):
        import numpy as np
        first = dict(block=np.eye(2), __tokens__=np.array([1, 3]))
        for repeat in [dict(__tokens__=first['__tokens__']), dict(block=first['block']),
                       first | dict(__tokens__=np.array([3, 1]))]:
            with self.subTest(repeat=repeat), self.assertRaises(ValueError):
                localizer.from_arrays(first, first, ['block'], repeats=[(first, repeat)])
        for other in [dict(block=first['block']), first | dict(block=np.ones((2, 1, 2))),
                      first | dict(block=np.array([[1., 0.], [0., float('nan')]]))]:
            with self.subTest(other=other), self.assertRaises(ValueError):
                localizer.from_arrays(first, other, ['block'])
        with self.assertRaises(ValueError):
            localizer.from_arrays(first, first, ['block'], mask=[True])

    def test_no_evidence_is_not_zero_distance(self):
        import numpy as np
        for b, mask in [(np.eye(2), [False, False]), (np.eye(2), [True]),
                        (np.array([[1., 0.], [0., np.nan]]), None),
                        (np.array([[1., 0.], [0., 0.]]), None)]:
            with self.subTest(mask=mask), self.assertRaises(ValueError):
                replay.distance(np.eye(2), b, mask)

    def test_cross_requires_both_independent_self_controls(self):
        import numpy as np
        with TemporaryDirectory() as directory:
            root = Path(directory)
            for side, x in (('t', np.eye(2)), ('i', np.eye(2)[::-1])):
                np.save(root / (side + '.npy'), x)
                np.save(root / (side + '-capture.npy'), x)
            spec = dict(outputs={'T(xT)': 't.npy', 'I(xT)': 'i.npy', 'T(xI)': 't.npy', 'I(xI)': 'i.npy'})
            controls = dict(T=['t.npy', 't-capture.npy'], I=['i.npy', 'i-capture.npy'])
            for value in ({}, dict(T=controls['T']), controls | dict(T=['t.npy', './t.npy'])):
                result = replay.cross_replay(spec | dict(self=value), root)
                self.assertEqual(result['labels'], ['replay_invalid'])
                self.assertIn('self', result['next'])
            result = replay.cross_replay(spec | dict(self=controls), root)
            self.assertEqual(result['label'], 'local_source_candidate')
            np.save(root / 'mid.npy', np.ones((2, 2)))
            tied = replay.cross_replay(spec | dict(self=controls, reference=dict(xT='mid.npy')), root)
            self.assertIsNone(tied['reference_deviation']['xT']['farther'])
            for invalid in [0, float('nan'), -1, True]:
                with self.assertRaises(ValueError):
                    replay.cross_replay(spec | dict(self=controls, k=invalid), root)

    def test_summary_keeps_budget_blockers_jobs_and_probe_failures(self):
        tap = check('pilot', 'probe', phase='finished', estimate=5, actual_accelerator_seconds=3,
                    evidence=['tap.json'], outcome='match', probe_control=probe(tapped='changed'))
        result = rounds.next_action(ledger(
            tap, check('bad', depends_on=['pilot']),
            check('job', 'native', phase='running', estimate=50, job_receipt='pid.json'),
            check('ready'), check('costly', 'native', estimate=100)))
        compact = rounds.summary(result)
        self.assertNotIn('settled', compact)
        self.assertEqual(compact['unusable'][0]['reasons'], ['endpoint_changed'])
        for field in ('action', 'budget', 'jobs', 'independent_check', 'original_verdict', 'deferred'):
            self.assertEqual(compact[field], result[field])
        self.assertEqual(result['settled'][0]['evidence'], ['tap.json'])


class ReplayRoundTests(unittest.TestCase):
    def setUp(self):
        import numpy as np
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.state = self.root / 'progress.json'
        self.acceptance = compare.evaluate([('dist', scalars(js_mean=.1))])
        self.write('acceptance.json', self.acceptance)
        np.savez(self.root / 'operands.npz', x=np.eye(2), y=np.eye(2)[::-1],
                 stock_a=np.eye(2), stock_b=np.eye(2)[::-1])
        x, y = 'operands.npz:x', 'operands.npz:y'
        self.spec = dict(outputs={'T(xT)': x, 'I(xT)': x, 'T(xI)': y, 'I(xI)': y},
                         self={'T': [x, 'operands.npz:stock_a'], 'I': [y, 'operands.npz:stock_b']})
        self.write('up.json', self.spec)
        changed = self.spec['outputs'] | {'I(xT)': y, 'T(xI)': x}
        self.write('leaf.json', self.spec | dict(outputs=changed))
        self.up = check('up', cross_replay='up.json')
        self.leaf = check('leaf', cross_replay='leaf.json', depends_on=['up'])
        self.plan = ledger(self.up, self.leaf, check('untouched', cross_replay='missing.json'))
        self.write('round.json', self.plan)

    def write(self, name, doc):
        (self.root / name).write_text(json.dumps(doc))

    def invoke(self, *, code=0):
        script = Path(rounds.__file__).with_name('replay_round.py')
        run = subprocess.run([sys.executable, '-IB', str(script), '--input', 'round.json', '--state', self.state.name],
                             cwd=self.root, capture_output=True, text=True)
        self.assertEqual(run.returncode, code, run.stderr or run.stdout)
        return json.loads(run.stdout)

    def test_two_controls_stop_on_candidate_resume_and_preserve_full_ledger(self):
        before = (self.root / 'round.json').read_bytes()
        result = self.invoke()
        self.assertEqual([r['id'] for r in result['recorded']], ['up', 'leaf'])
        self.assertEqual((result['action'], result['reason'], result['check_id']),
                         ('review', 'local_source_candidate', 'leaf'))
        self.assertEqual(result['original_verdict'], 'fail')
        saved = self.state.read_bytes()
        doc = json.loads(saved)
        self.assertEqual([c.get('outcome') for c in doc['checks']], ['mismatch', 'match', None])
        self.assertEqual(doc['checks'][1]['replay_report']['metrics']['S_I'], 1.)
        self.assertEqual(rounds.next_action(doc)['action'], 'review')
        self.assertEqual(rounds.next_action(doc)['check_id'], 'leaf')
        again = self.invoke()
        self.assertEqual(again, result | dict(recorded=[]))
        self.assertEqual(self.state.read_bytes(), saved)
        self.assertEqual((self.root / 'round.json').read_bytes(), before)

    def test_capture_inventory_keys_work_directly_in_both_replay_paths(self):
        import numpy as np
        key = 'model.layers.3:forward:output.0#0'
        np.savez(self.root / 'A-rank0.npz', **{key: np.eye(2)})
        self.spec['self']['T'][1] = 'A-rank0.npz:' + key
        self.write('up.json', self.spec)
        self.assertEqual(self.invoke()['reason'], 'local_source_candidate')
        self.assertEqual(replay.cross_replay(self.spec, self.root)['label'], 'propagation_candidate')

    def test_npz_member_alias_cannot_be_its_own_capture(self):
        # NumPy accepts a member with or without its .npy suffix.
        for pair in (['operands.npz:x', './operands.npz:x.npy'],
                     ['operands.npz:x.npy', 'operands.npz:x']):
            self.spec['self']['T'] = pair
            self.write('up.json', self.spec)
            with self.subTest(pair=pair):
                self.assertEqual(replay.cross_replay(self.spec, self.root)['label'], 'replay_invalid')
                result = self.invoke()
                self.assertEqual((result['reason'], result['budget']['checks_finished']), ('replay_invalid', 1))
                self.state.unlink()

    def test_distinct_npz_keys_with_literal_suffix_and_inventory_colons(self):
        import numpy as np
        key = 'm:forward:0.npy'
        np.savez(self.root / 'saved.npz', **{key: np.eye(2), 'other': np.eye(2)})
        self.spec['self']['T'] = ['saved.npz:' + key, 'saved.npz:other']
        self.write('up.json', self.spec)
        self.assertEqual(self.invoke()['reason'], 'local_source_candidate')
        self.assertEqual(replay.cross_replay(self.spec, self.root)['label'], 'propagation_candidate')
        self.spec['self']['T'][1] = 'saved.npz:' + key + '.npy'
        self.assertEqual(replay.cross_replay(self.spec, self.root)['label'], 'replay_invalid')
        np.savez(self.root / 'saved.npz', **{'x': np.eye(2), 'x.npy': np.eye(2)})
        self.spec['self']['T'] = ['saved.npz:x.npy', 'saved.npz:x.npy.npy']
        self.assertEqual(replay.cross_replay(self.spec, self.root)['label'], 'propagation_candidate')

    def test_direct_replay_opens_a_source_once_per_check(self):
        from unittest.mock import patch
        import numpy as np
        with patch.object(np, 'load', wraps=np.load) as load:
            before = replay.cross_replay(self.spec, self.root)
            self.assertEqual(load.call_count, 1)
            self.assertTrue(load.call_args.args[0].closed)
            with np.load(self.root / 'operands.npz') as archive:
                values = dict(archive)
            np.savez(self.root / 'operands.npz', **(values | dict(stock_a=-values['stock_a'])))
            after = replay.cross_replay(self.spec, self.root)
        self.assertEqual((before['label'], after['label']), ('propagation_candidate', 'replay_invalid'))

    def test_never_reuses_changed_inputs_or_edited_results(self):
        self.invoke()
        before = self.state.read_bytes()
        for name in ('round.json', 'acceptance.json', 'operands.npz', 'up.json', 'leaf.json'):
            path = self.root / name
            original = path.read_bytes()
            path.write_bytes(original + b' ')
            self.assertIn('changed', self.invoke(code=2)['reason'])
            self.assertEqual(self.state.read_bytes(), before)
            path.write_bytes(original)
        altered = json.loads(before)
        altered['checks'][0]['replay_report']['label'] = 'local_source_candidate'
        self.write(self.state.name, altered)
        self.invoke(code=2)
        self.assertEqual(json.loads(self.state.read_bytes()), altered)

    def test_unusable_or_missing_controls_cannot_unlock_a_child(self):
        for filename, data in [('up.json', self.spec | dict(self={})), ('missing.json', None),
                               ('up.json', self.spec | dict(outputs={}))]:
            if data is not None:
                self.write(filename, data)
            self.write('round.json', ledger(self.up | dict(cross_replay=filename), self.leaf))
            result = self.invoke()
            self.assertEqual((result['action'], result['check_id']), ('review', 'up'))
            self.assertEqual(result['budget']['checks_finished'], 1)
            self.assertEqual(result['unusable'][0]['id'], 'up')
            self.assertEqual(result['deferred'], [dict(id='leaf', reason='unusable_dependency', dependencies=['up'])])
            self.assertEqual(self.invoke()['recorded'], [])
            self.state.unlink()

    def test_no_signal_and_mixed_local_effects_stop_for_review(self):
        x, y = 'operands.npz:x', 'operands.npz:y'
        same = self.spec | dict(outputs={k: x for k in self.spec['outputs']},
                                self={s: [x, 'operands.npz:stock_a'] for s in 'TI'})
        self.write('up.json', same)
        result = self.invoke()
        self.assertEqual((result['action'], result['reason']), ('review', 'not_reproduced'))
        self.assertEqual(result['budget']['checks_finished'], 1)
        self.state.unlink()

        import numpy as np
        np.save(self.root / 'near.npy', np.eye(2) + .1 * np.eye(2)[::-1])
        mixed = self.spec | dict(outputs=self.spec['outputs'] | {'I(xT)': 'near.npy'})
        self.write('up.json', mixed)
        self.assertEqual(self.invoke()['reason'], 'mixed_effect')
        self.assertEqual(self.invoke()['budget']['checks_finished'], 1)
        self.state.unlink()
        amplified = self.spec | dict(inputs={'xT': x, 'xI': 'near.npy'})
        self.write('up.json', amplified)
        self.assertEqual(self.invoke()['reason'], 'amplification_supported')
        self.assertEqual(self.invoke()['recorded'], [])

    def test_inflight_reservation_survives_interruption(self):
        from unittest.mock import patch
        runner = import_module('skills.precision-repair.scripts.replay_round')
        with patch.object(runner, '_cross', side_effect=KeyboardInterrupt), self.assertRaises(KeyboardInterrupt):
            runner.run(self.root / 'round.json', self.state)
        before = self.state.read_bytes()
        result = self.invoke()
        self.assertEqual(result['action'], 'reconcile_running')
        self.assertEqual([j['id'] for j in result['jobs']], ['up'])
        self.assertEqual(result['recorded'], [])
        self.assertEqual(self.state.read_bytes(), before)

    def test_zero_effect_probe_failure_and_after_are_diagnostic_only(self):
        tap = check('tap', 'probe', phase='finished', estimate=2, actual_accelerator_seconds=1,
                    evidence=['pilot.json'], outcome='match', probe_control=probe(tapped='wrong'))
        self.write('round.json', ledger(tap, self.up | dict(depends_on=['tap']), self.leaf,
                                        self.up | dict(after=['tap'], id='debug', fingerprint=digest('debug'))))
        result = self.invoke()
        self.assertEqual(result['check_id'], 'debug')
        self.assertEqual(result['recorded'], [])
        self.assertEqual(result['unusable'][0]['reasons'], ['endpoint_changed'])
        self.assertFalse(self.state.exists())

    def test_existing_reservations_non_replay_checks_and_caps_are_barriers(self):
        active = check('active', 'native', estimate=4, phase='running', job_receipt='job.json')
        for doc, action in [(ledger(active, self.up), 'reconcile_running'),
                            (ledger(check('native', 'native', estimate=4), self.up), 'run_check'),
                            (ledger(check('manual'), self.up), 'run_check'),
                            (ledger(self.up, count=1) | dict(prior_checks=1), 'summarize')]:
            self.write('round.json', doc)
            result = self.invoke()
            self.assertEqual(result['action'], action)
            self.assertEqual(result['recorded'], [])
            self.assertFalse(self.state.exists())
        self.write('round.json', ledger(self.up, self.leaf, count=1))
        limited = self.invoke()
        self.assertEqual(limited['action'], 'summarize')
        self.assertEqual(limited['budget']['checks_finished'], 1)
        self.assertEqual(limited['deferred'], [dict(id='leaf', reason='budget')])

    def test_identical_fingerprints_are_charged_once_and_must_agree_on_spec(self):
        alias = self.up | dict(id='alias')
        self.write('round.json', ledger(self.up, alias | dict(cross_replay='leaf.json')))
        self.invoke(code=2)
        self.assertFalse(self.state.exists())
        self.write('round.json', ledger(self.up, alias, self.leaf | dict(depends_on=['alias'])))
        result = self.invoke()
        self.assertEqual(result['budget']['checks_finished'], 2)
        self.assertEqual(result['reused'], [dict(id='alias', source='up')])

    def test_original_exact_or_missing_evidence_blocks_offline_attribution(self):
        for update in (dict(passed=True), dict(verdict='gap'), dict(route='deliver'),
                       dict(exact=[dict(result='fail')]), dict(unavailable=['masks']), dict(checks=[])):
            self.write('acceptance.json', self.acceptance | update)
            self.invoke(code=2)
            self.assertFalse(self.state.exists())

    def auto(self, *, batch=False, compact=False, code=0, no_site=False):
        script = Path(rounds.__file__).with_name('replay_round.py')
        args = ['--batch', 'cases.json'] if batch else ['--auto', '--input', 'round.json', '--state', self.state.name]
        if compact:
            args.append('--compact')
        run = subprocess.run([sys.executable, '-IBS' if no_site else '-IB', str(script), *args],
                             cwd=self.root, capture_output=True, text=True)
        self.assertEqual(run.returncode, code, run.stderr or run.stdout)
        return json.loads(run.stdout)

    def test_auto_summary_without_arrays_or_site_packages(self):
        active = check('active', 'native', estimate=4, phase='running', job_receipt='job.json')
        for doc in [ledger(active, self.up), ledger(check('manual'), self.up), ledger(self.up, count=0),
                    ledger(check('native', 'native', estimate=2), self.up),
                    ledger(self.up) | dict(trigger=dict(verdict='noise_limited', evidence='noise.json')),
                    ledger() | dict(trigger=dict(kind='native_failure', evidence='a', reproduction='b'))]:
            self.write('round.json', doc)
            result = self.auto(no_site=True)
            expected = rounds.next_action(doc)
            self.assertEqual(result['mode'], 'summary')
            for key in ('action', 'original_verdict', 'budget', 'check_id', 'jobs', 'independent_check', 'trigger'):
                self.assertEqual(result.get(key), expected.get(key))
            self.assertFalse(self.state.exists())

    def test_auto_does_not_guess_length_or_read_unreached_inputs(self):
        (self.root / 'up.json').unlink()
        self.write('round.json', ledger(self.leaf | dict(depends_on=[]), self.up))
        result = self.auto()
        self.assertEqual((result['mode'], result['check_id'], result['reason']),
                         ('single', 'leaf', 'local_source_candidate'))
        self.assertNotIn('recorded', result)
        state = self.state.read_bytes()
        self.assertEqual(json.loads(state)['checks'][1]['phase'], 'planned')
        self.assertEqual(self.auto(no_site=True), result | dict(mode='summary'))
        self.assertEqual(self.state.read_bytes(), state)
        self.write('leaf.json', {})
        self.assertIn('changed', self.auto(code=2)['reason'])
        self.assertEqual(self.state.read_bytes(), state)

    def test_auto_single_honors_remaining_budget_and_cost_selection(self):
        native = check('native', 'native', estimate=5)
        plan = ledger(native, self.up, self.leaf, count=3) | dict(selection='least_accelerator',
                                                               prior_checks=2, prior_accelerator_seconds=4)
        self.write('round.json', plan)
        result = self.auto()
        self.assertEqual((result['mode'], result['action']), ('single', 'summarize'))
        self.assertEqual(result['waiting'], dict(budget=2))
        self.assertEqual(result['last_propagation'], 'up')
        state = json.loads(self.state.read_bytes())
        self.assertEqual(result['budget'], rounds.next_action(state)['budget'])
        self.assertEqual([r['phase'] for r in state['checks']], ['planned', 'finished', 'planned'])

    def test_auto_chain_preserves_reuse_and_detailed_blockers(self):
        tap = check('pilot', 'probe', phase='finished', estimate=1, actual_accelerator_seconds=1,
                    evidence=['tap.json'], outcome='match', probe_control=probe(tapped='different'))
        alias = self.up | dict(id='reuse')
        self.write('round.json', ledger(tap, check('bad', depends_on=['pilot']), self.up, alias,
                                        self.leaf | dict(depends_on=['reuse']), check('held', phase='blocked',
                                        blocker='access', detail='remote unavailable')))
        result = self.auto()
        self.assertEqual((result['mode'], result['added'], result['reason']), ('chain', 2, 'local_source_candidate'))
        self.assertEqual(result['unusable'][0]['reasons'], ['endpoint_changed'])
        full = rounds.summary(rounds.next_action(json.loads(self.state.read_bytes())))
        for field in ('budget', 'reused', 'deferred', 'unusable', 'original_verdict', 'action', 'check_id', 'next'):
            self.assertEqual(result[field], full[field])

    def test_auto_invalid_gate_and_ambiguous_plan_never_spend(self):
        for plan in [self.plan | dict(replay_session={}), ledger(self.up | dict(kind='native', resource='cpu')),
                     ledger(self.up, self.up | dict(id='copy', cross_replay='other.json'))]:
            self.write('round.json', plan)
            self.assertEqual(self.auto(code=2)['status'], 'invalid')
            self.assertFalse(self.state.exists())
        self.write('round.json', self.plan)
        self.write('acceptance.json', self.acceptance | dict(exact=[dict(result='fail')]))
        self.assertEqual(self.auto(code=2)['status'], 'invalid')
        self.assertFalse(self.state.exists())

    def test_auto_reconciles_legacy_controls_before_reuse(self):
        from unittest.mock import patch
        runner = import_module('skills.precision-repair.scripts.replay_round')
        for second in ('operands.npz:stock_a', 'operands.npz:x.npy'):
            self.spec['self']['T'][1] = second
            self.write('up.json', self.spec)
            with patch.object(runner._sibling('replay'), '_aliased', return_value=False):
                runner.run(self.root / 'round.json', self.state)
            old = json.loads(self.state.read_bytes())
            del old['replay_session']['member_check']
            runner._save(self.state, old)
            before = self.state.read_bytes()
            if second.endswith('.npy'):
                self.assertIn('aliased legacy', self.auto(code=2)['reason'])
            else:
                self.assertEqual(self.auto(no_site=True)['mode'], 'summary')
            self.assertEqual(self.state.read_bytes(), before)
            self.state.unlink()

    def test_auto_checks_dependencies_before_reserving_and_skips_duplicate_planning(self):
        from unittest.mock import patch
        runner = import_module('skills.precision-repair.scripts.replay_round')
        with patch.dict(sys.modules, {'numpy': None}), self.assertRaises(ImportError):
            runner.run(self.root / 'round.json', self.state, auto=True)
        self.assertFalse(self.state.exists())
        with patch.object(runner.rounds, 'next_action', wraps=runner.rounds.next_action) as decide, \
                patch.object(runner, '_save', wraps=runner._save) as save:
            result = runner.run(self.root / 'round.json', self.state, auto=True)
        self.assertEqual(result['added'], 2)
        self.assertEqual((decide.call_count, save.call_count), (3, 3))

    def test_auto_checkpoint_precedes_each_check_including_interrupted_continuation(self):
        from unittest.mock import patch
        runner = import_module('skills.precision-repair.scripts.replay_round')
        seen = []
        cross = runner._cross

        def interrupt(*args):
            snapshot = json.loads(self.state.read_bytes())
            seen.append([c['phase'] for c in snapshot['checks']])
            if len(seen) == 2:
                raise KeyboardInterrupt
            return cross(*args)

        with patch.object(runner, '_cross', side_effect=interrupt), self.assertRaises(KeyboardInterrupt):
            runner.run(self.root / 'round.json', self.state, auto=True)
        self.assertEqual(seen, [['running', 'planned', 'planned'], ['finished', 'running', 'planned']])
        before = self.state.read_bytes()
        result = self.auto(no_site=True)
        self.assertEqual((result['action'], result['jobs'][0]['id']), ('reconcile_running', 'leaf'))
        self.assertEqual(result['budget']['checks_finished'], 1)
        self.assertEqual(self.state.read_bytes(), before)

    def test_batch_validates_identity_before_any_calculation(self):
        (self.root / 'link.json').hardlink_to(self.root / 'round.json')
        self.write('other.json', ledger(self.up))
        a = dict(id='a', input='round.json', state='progress.json')
        b = dict(id='b', input='other.json', state='other-progress.json')
        for change in (dict(id='a'), dict(input='link.json'), dict(state='./progress.json'),
                       dict(state='round.json'), dict(state='cases.json'), dict(state='')):
            with self.subTest(change=change):
                self.write('cases.json', dict(schema_version=1, cases=[a, b | change]))
                self.assertEqual(self.auto(batch=True, code=2)['status'], 'invalid')
                self.assertFalse(self.state.exists())

    def test_batch_directory_form_and_compact_results_recover_independent_reports(self):
        import shutil
        names = ['first', 'second', 'waiting']
        for i, name in enumerate(names):
            directory = self.root / name
            directory.mkdir()
            for file in ('acceptance.json', 'up.json', 'leaf.json', 'operands.npz'):
                shutil.copyfile(self.root / file, directory / file)
            plan = ledger(self.up, self.leaf, count=i+2) | dict(prior_accelerator_seconds=i)
            if i == 2:
                plan['checks'].append(check('job', 'native', phase='running', estimate=4, job_receipt='job.json'))
            self.write(name + '/plan.json', plan)
        manifest = dict(schema_version=1, directories=names, input='plan.json', state='progress.json')
        self.write('cases.json', manifest)
        compact = self.auto(batch=True, compact=True)
        self.assertEqual(compact['budget_per_case'], dict(accelerator_seconds_limit=120))
        self.assertEqual(list(compact['next_by_reason']), ['local_source_candidate'])
        self.assertEqual(compact['cases']['waiting']['budget']['accelerator_seconds_reserved'], 4)
        self.assertFalse((self.root / 'waiting' / 'progress.json').exists())
        # Run the same independent plans against fresh state files for full comparison.
        self.write('cases.json', manifest | dict(state='alternate.json'))
        plain = self.auto(batch=True)['cases']
        for name, row in compact['cases'].items():
            row['budget'].update(compact['budget_per_case'])
            if row.get('reason') in compact['next_by_reason']:
                row['next'] = compact['next_by_reason'][row['reason']]
        self.assertEqual(compact['cases'], plain)

    def test_compaction_never_conflates_distinct_advice_or_invalid_cases(self):
        runner = import_module('skills.precision-repair.scripts.replay_round')
        cases = dict(a=dict(action='review', reason='replay_invalid', next='check A', budget=dict(check_limit=3)),
                     b=dict(action='review', reason='replay_invalid', next='check B', budget=dict(check_limit=3)),
                     c=dict(status='invalid', reason='replay_invalid'))
        self.assertEqual(runner.compact_batch(deepcopy(cases)), dict(cases=cases))
        both = {k:deepcopy(cases[k]) for k in ('a','b')}
        result = runner.compact_batch(both)
        self.assertNotIn('next_by_reason', result)
        self.assertEqual(result['cases']['b']['next'], 'check B')

    def test_invalid_directory_forms_do_not_initiate_replay(self):
        manifest = dict(schema_version=1, directories=['.'], input='round.json', state='progress.json')
        for change in (dict(cases=[]), dict(input=''), dict(state='../progress.json'),
                       dict(directories=['.', './']), dict(directories=[]), dict(directories=[None])):
            self.write('cases.json', manifest | change)
            self.assertEqual(self.auto(batch=True, compact=True, code=2)['status'], 'invalid')
            self.assertFalse(self.state.exists())

    def test_unreadable_or_unsupported_arrays_pause_only_the_affected_case(self):
        import shutil
        import struct
        from zipfile import ZipFile
        import numpy as np
        names = ['overflow', 'text', 'complex', 'truncated', 'damaged', 'valid']
        for name in names:
            folder = self.root / name
            folder.mkdir()
            for file in ('acceptance.json', 'round.json', 'up.json', 'leaf.json', 'operands.npz'):
                shutil.copyfile(self.root / file, folder / file)
            saved = folder / 'operands.npz'
            if name == 'overflow':
                self.write(name + '/up.json', self.spec | dict(k=10**400))
            elif name == 'text':
                with ZipFile(saved, 'w') as z:
                    z.writestr('x.npy', b'no array here')
            elif name == 'complex':
                with np.load(saved) as arrays:
                    data = dict(arrays)
                np.savez(saved, **(data | dict(x=data['x'] + 1j)))
            elif name == 'truncated':
                saved.write_bytes(saved.read_bytes()[:40])
            elif name == 'damaged':
                with np.load(saved) as arrays:
                    data = dict(arrays)
                np.savez_compressed(saved, **data)
                # Simulate damaged compressed data after a normal ZIP header.
                content = bytearray(saved.read_bytes())
                size, extra = struct.unpack_from('<HH', content, 26)
                content[30 + size + extra] = 255
                saved.write_bytes(content)
            if name != 'valid':
                run = subprocess.run([sys.executable, '-IB', replay.__file__, 'cross', '--spec', 'up.json',
                                      '--output', 'report.json'], cwd=folder, capture_output=True, text=True)
                with self.subTest(name=name):
                    self.assertEqual(run.returncode, 2, run.stderr)
                    self.assertEqual(json.loads(run.stdout)['status'], 'error')
                    self.assertFalse((folder / 'report.json').exists())
        self.write('cases.json', dict(schema_version=1, directories=names, input='round.json', state='progress.json'))
        results = self.auto(batch=True)['cases']
        for name in names[:-1]:
            self.assertEqual((results[name]['reason'], results[name]['budget']['checks_finished']), ('input_error', 1))
            self.assertEqual(results[name]['action'], 'review')
        self.assertEqual(results['valid']['reason'], 'local_source_candidate')
        self.assertTrue(all(row['mode'] == 'summary' for row in self.auto(batch=True)['cases'].values()))

    def test_batch_isolates_invalid_inputs_and_resumes_independent_ledgers(self):
        self.write('limited.json', ledger(self.up, self.leaf, count=1))
        self.write('bad.json', ledger(self.up) | dict(check_limit=-1))
        cases = [dict(id=name, input=name + '.json', state=name + '-state.json')
                 for name in ('limited', 'bad', 'round')]
        self.write('cases.json', dict(schema_version=1, cases=cases))
        results = self.auto(batch=True, code=2)['cases']
        self.assertEqual(results['bad']['status'], 'invalid')
        self.assertFalse((self.root / 'bad-state.json').exists())
        self.assertEqual((results['limited']['mode'], results['round']['mode']), ('single', 'chain'))
        self.assertEqual(results['limited']['budget']['checks_finished'], 1)
        self.assertEqual(results['round']['budget']['checks_finished'], 2)
        before = {p: p.read_bytes() for p in self.root.glob('*-state.json')}
        again = self.auto(batch=True, code=2, no_site=True)['cases']
        for name in ('limited', 'round'):
            self.assertEqual(again[name]['mode'], 'summary')
            self.assertEqual(again[name]['budget'], results[name]['budget'])
        self.assertEqual({p: p.read_bytes() for p in before}, before)


class DiagnosisCommandTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.state = self.root / 'state.json'
        self.start = ['start', '--acceptance', 'acc.json', '--report', 'metrics.json', '--max-checks', '2']
        self.metrics = scalars(gradient_norm_ratio=2, gradient_cosine=1)
        self.acceptance = compare.evaluate([('metrics.json', self.metrics)])
        (self.root / 'metrics.json').write_text(json.dumps(self.metrics))
        (self.root / 'acc.json').write_text(json.dumps(self.acceptance))

    def invoke(self, *args, code=0):
        run = subprocess.run([sys.executable, '-IB', diagnosis.__file__, *args, '--state', self.state.name],
                             cwd=self.root, text=True, capture_output=True)
        self.assertEqual(run.returncode, code, run.stderr or run.stdout)
        return json.loads(run.stdout)

    def record(self, hid, label, *more, code=0):
        return self.invoke('record', '--next', '--hypothesis', hid, '--label', label, '--finding', 'test',
                           *more, code=code)

    def test_single_step_keeps_evidence_and_resumes_with_remaining_budget(self):
        action = self.invoke(*self.start)
        self.assertEqual(action['hypothesis']['evidence']['norm_ratio'], 2)
        self.assertEqual(action['hypothesis']['id'], 'H1')
        nxt = self.record('H1', 'ruled_out')
        self.assertEqual((nxt.pop('recorded'), nxt['hypothesis']['id']), ('C1', 'H2'))
        before = self.state.read_bytes()
        self.assertEqual(self.invoke(*self.start), nxt)
        self.assertEqual(self.state.read_bytes(), before)
        self.assertEqual(self.record('H2', 'replay_invalid')['action'], 'stop')
        self.assertEqual(self.invoke(*self.start)['reason'], 'check budget spent')
        state = json.loads(self.state.read_text())
        self.assertEqual(state['hypotheses'][0]['status'], 'ruled_out')
        self.assertEqual(len(state['checks']), 2)

    def test_changed_inputs_and_budget_cannot_reset_progress(self):
        (self.root / 'search.json').write_text(json.dumps({'matches': []}))
        self.invoke(*self.start, '--community', 'search.json')
        before = self.state.read_bytes()
        for extra in ([], ['--community', 'search.json', '--case', 'x'],
                      ['--community', 'search.json', '--max-checks', '3']):
            self.assertIn('changed', self.invoke(*self.start, *extra, code=2)['reason'])
        for name in ('search.json', 'acc.json', 'metrics.json'):
            path = self.root / name
            original = path.read_bytes()
            path.write_bytes(original + b' ')
            self.assertIn('changed', self.invoke(*self.start, '--community', 'search.json', code=2)['reason'])
            path.write_bytes(original)
        self.assertEqual(self.state.read_bytes(), before)

    def test_invalid_input_and_passing_acceptance_do_not_create_state(self):
        for doc in ({}, self.acceptance | {'passed': True}, self.acceptance | {'route': 'deliver'},
                    compare.evaluate([('good', scalars(gradient_norm_ratio=1))])):
            (self.root / 'acc.json').write_text(json.dumps(doc))
            self.invoke(*self.start, code=2)
            self.assertFalse(self.state.exists())

    def test_config_control_and_repair_gate_match_full_next(self):
        self.invoke(*self.start)
        self.assertEqual(self.record('H1', 'config_mismatch')['action'], 'recompare')
        self.record('H1', 'config_corrected', code=2)
        self.assertEqual(self.invoke('next')['action'], 'recompare')
        nxt = self.record('H1', 'config_corrected', '--evidence', 'rerun.json')
        self.assertEqual(nxt['action'], self.invoke('next')['action'])
        self.assertEqual(nxt['action'], 'stop')

    def test_native_trigger_and_compact_evidence(self):
        trigger = dict(kind='native_failure', evidence='first.json', reproduction='repeat.json')
        (self.root / 'native.json').write_text(json.dumps(trigger))
        doc = dict(failure_class='index_out_of_bounds', evidence='x' * 1000)
        (self.root / 'first.json').write_text(json.dumps(doc))
        first = self.invoke('start', '--native-failure', 'native.json', '--report', 'first.json')
        self.assertTrue(first['hypothesis']['evidence_in_state'])
        self.assertNotIn('evidence', first['hypothesis'])
        self.assertEqual(self.invoke('next')['hypothesis']['evidence']['evidence'], doc['evidence'])
        self.assertEqual(self.record('H1', 'primary_cause_confirmed')['action'], 'repair')


class DiagnosticRoundTests(unittest.TestCase):
    def test_cost_ranking_is_opt_in_and_keeps_ties_in_declared_order(self):
        full = check('full', 'native', estimate=110)
        small = check('small', 'probe', estimate=5)
        plan = ledger(full, small, check('offline-z'), check('offline-a'), count=1)
        self.assertEqual(rounds.next_action(plan)['check_id'], 'full')
        plan['selection'] = 'least_accelerator'
        selected = rounds.next_action(plan)
        self.assertEqual(selected['check_id'], 'offline-z')
        self.assertEqual(selected['selection']['estimated_accelerator_seconds'], 0)
        self.assertEqual(rounds.next_action(plan | {'checks': [full, small]})['check_id'], 'small')
        with self.assertRaisesRegex(ValueError, 'selection'):
            rounds.next_action(plan | {'selection': 'invalid'})

    def test_cost_ranking_cannot_override_reconciliation_dependencies_or_limits(self):
        job = check('busy', 'native', estimate=40, phase='running', job_receipt='receipt.json')
        plan = ledger(job, check('wait', depends_on=['busy']), check('full', 'native', estimate=80),
                      check('short', 'probe', estimate=20)) | dict(selection='least_accelerator')
        result = rounds.next_action(plan)
        self.assertEqual((result['action'], result['independent_check']), ('reconcile_running', 'short'))
        self.assertEqual(result['deferred'], [dict(id='wait', reason='pending_dependency')])
        for constraint in (dict(check_limit=1), dict(accelerator_seconds_limit=50)):
            self.assertIsNone(rounds.next_action(plan | constraint)['independent_check'])

    def test_native_fault_enters_triage_state_and_round_without_acceptance(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            scripts = Path(rounds.__file__).resolve().parent

            def invoke(script, *args):
                return subprocess.check_output([sys.executable, '-IB', str(scripts / (script + '.py')),
                                                *args], cwd=root, text=True)

            trigger = dict(kind='native_failure', evidence='original.json', reproduction='repeat.json')
            for ref in (trigger['evidence'], trigger['reproduction']):
                (root / ref).write_text(json.dumps(dict(failure_class='index_out_of_bounds',
                                                      evidence='index 24 outside capacity 24')))
            (root / 'trigger.json').write_text(json.dumps(trigger))
            invoke('triage', '--report', 'original.json', '--output', 'triage.json')
            init = ['init', '--state', 'diagnosis.json', '--triage', 'triage.json']
            first = json.loads(invoke('diagnosis_state', *init, '--native-failure', 'trigger.json'))
            self.assertEqual(first['action'], 'check')
            self.assertEqual(first['hypothesis']['statement'], 'index or capacity overflow')
            state = json.loads((root / 'diagnosis.json').read_text())
            self.assertEqual(state['trigger'], trigger)
            rendered = invoke('diagnosis_state', 'render', '--state', 'diagnosis.json')
            self.assertIn('native failure (not an acceptance verdict)', rendered)
            self.assertIn('[reproduction](repeat.json)', rendered)

            plan = ledger(check('check-index', phase='finished', outcome='match',
                                actual_accelerator_seconds=0, evidence=['repeat.json']), count=1)
            plan['trigger'] = state['trigger']
            plan['bounded_delivery'] = dict(established='The same capacity fault reproduces.',
                                            not_established='A supported native pass.',
                                            reopen_when='A verified change to the capacity model.',
                                            evidence=['repeat.json'])
            (root / 'round.json').write_text(json.dumps(plan))
            result = json.loads(invoke('diagnostic_round', 'round', '--input', 'round.json'))
            self.assertEqual(result['action'], 'deliver_bounded')
            self.assertEqual(result['trigger'], trigger)
            self.assertIsNone(result['original_verdict'])

    def test_native_trigger_requires_reproduction_and_cannot_carry_a_verdict(self):
        state_tool = import_module('skills.precision-repair.scripts.diagnosis_state')
        original = dict(kind='native_failure', evidence='original.json')
        for trigger in (original, original | {'reproduction': 'original.json'},
                        original | {'reproduction': 'repeat.json', 'verdict': 'fail'}):
            with self.subTest(trigger=trigger), TemporaryDirectory() as directory:
                plan = ledger()
                plan['trigger'] = trigger
                with self.assertRaisesRegex(ValueError, 'reproduction'):
                    rounds.next_action(plan)
                with self.assertRaisesRegex(ValueError, 'reproduction'):
                    state_tool.init(Path(directory) / 'state.json', native_failure=trigger)


    def test_inference_reuses_negative_and_delivers_with_original_fail(self):
        no_op = probe()
        verified = check('opaque-tap', 'probe', estimate=50, phase='finished', actual_accelerator_seconds=48,
                         outcome='mismatch', evidence=['matched-operators.json'], probe_control=no_op)
        repeat = check('copy-of-opaque-tap', 'probe', estimate=50, fingerprint=verified['fingerprint'])
        expensive = check('another-complete-native-run', 'native', estimate=115)
        offline = check('review-known-controls', depends_on=['copy-of-opaque-tap'])
        plan = ledger(verified, repeat, expensive, offline)
        next_ = rounds.next_action(plan)
        self.assertEqual((next_['action'], next_['check_id']), ('run_check', 'review-known-controls'))
        self.assertEqual(next_['reused'], [{'id':'copy-of-opaque-tap', 'source':'opaque-tap'}])
        self.assertEqual(next_['settled'][0]['decision'], verified['on_mismatch'])
        offline.update(phase='finished', outcome='mismatch', actual_accelerator_seconds=0,
                       evidence=['local-vs-endpoint.json'])
        plan['bounded_delivery'] = dict(established='Local divergence reproduces with matched input.',
                                        not_established='No supported end-to-end native pass.',
                                        reopen_when='A production candidate changes the measured boundary.',
                                        evidence=['matched-operators.json', 'local-vs-endpoint.json'])
        report = rounds.next_action(plan)
        self.assertEqual(report['action'], 'deliver_bounded')
        self.assertEqual(report['original_verdict'], 'fail')
        self.assertEqual(report['deferred'], [{'id':'another-complete-native-run','reason':'budget'}])

    def test_sft_gradients_require_matching_batches_coordinates_and_endpoints(self):
        cpu = check('cpu-gradient-hook', 'probe', resource='cpu')
        self.assertEqual(rounds.next_action(ledger(cpu, cap=0))['check_id'], 'cpu-gradient-hook')
        self.assertTrue(rounds.probe_control(probe('sft'))['usable_for_attribution'])
        wrong = probe('sft', tapped='gradient changed under hooks')
        wrong['tapped'].update(schedule_sha256=digest('repacked microbatches'),
                               coordinates_sha256=digest('selected different gradient coordinates'), observed=23)
        self.assertEqual(rounds.probe_control(wrong)['reasons'], [
            'schedule_sha256_mismatch', 'coordinates_sha256_mismatch', 'incomplete_coverage', 'endpoint_changed'])
        reused_run = probe('sft')
        reused_run['tapped']['run_id'] = reused_run['untapped']['run_id']
        self.assertEqual(rounds.probe_control(reused_run)['reasons'], ['not_independent_runs'])
        finished = check('gradient-hook', 'probe', estimate=100, phase='finished', actual_accelerator_seconds=121,
                         outcome='match', evidence=['gradient-comparison.json'], probe_control=wrong)
        plan = ledger(finished, check('native-repeat', 'native', estimate=60))
        result = rounds.next_action(plan)
        self.assertEqual(result['action'], 'summarize')
        self.assertIsNone(result['settled'][0]['decision'])
        self.assertEqual(result['budget']['accelerator_seconds_spent'], 121)
        plan['bounded_delivery'] = dict(established='Claim unsupported by the tap.', not_established='Cause.',
                                        reopen_when='Tap is transparent.', evidence=['gradient-comparison.json'])
        with self.assertRaisesRegex(ValueError, 'unverified probe'):
            rounds.next_action(plan)

    def test_resume_reconciles_job_and_advances_only_independent_work(self):
        job = check('active-native', 'native', phase='running', estimate=100, job_receipt='native-job.json')
        follow = check('after-native', depends_on=['active-native'])
        another = check('another-native', 'native', estimate=30)
        offline = check('offline-independent')
        repeated = check('duplicate-active', 'native', estimate=100, fingerprint=job['fingerprint'])
        result = rounds.next_action(ledger(job, follow, another, offline, repeated))
        self.assertEqual(result['action'], 'reconcile_running')
        self.assertEqual(result['jobs'], [{'id':'active-native', 'job_receipt':'native-job.json'}])
        self.assertEqual(result['independent_check'], 'offline-independent')
        self.assertEqual(result['budget']['accelerator_seconds_reserved'], 100)
        self.assertEqual({row['id']:row['reason'] for row in result['deferred']},
                         {'after-native':'pending_dependency', 'another-native':'budget',
                          'duplicate-active':'pending_dependency'})

    def test_reject_same_decisions_and_recover_failed_capture(self):
        unchanged = check('undiscriminating', on_mismatch='Narrow to this boundary')
        with self.assertRaisesRegex(ValueError, 'same decision'):
            rounds.next_action(ledger(unchanged))
        crash = check('failed-capture', 'probe', estimate=10, phase='finished', actual_accelerator_seconds=9,
                      outcome='inconclusive', evidence=['native-terminal-status.json'])
        evidence = rounds.next_action(ledger(crash))['settled'][0]
        self.assertEqual(evidence['probe_control']['reasons'], ['no_probe_receipts'])
        self.assertIsNone(evidence['decision'])
        copy = deepcopy(crash) | {'id':'duplicate-execution'}
        with self.assertRaisesRegex(ValueError, 'duplicate execution'):
            rounds.next_action(ledger(crash, copy))

    def test_next_ignores_ruled_out_configuration_and_keeps_audit_history(self):
        with TemporaryDirectory() as directory:
            state = diagnosis.init(Path(directory) / 'diagnosis.json', {'verdict': 'fail'})
            config = diagnosis.add(state, 'The setup differs', 'Compare configuration')
            residual = diagnosis.add(state, 'Residual numerical difference', 'Compare matched operands')
            diagnosis.record(state, config, 'config_mismatch', 'Excluded by the matched setup', status='ruled_out')
            result = diagnosis.next_action(state)
            self.assertEqual((result['action'], result['hypothesis']['id']), ('check', residual))
            self.assertEqual(state['checks'][0]['label'], 'config_mismatch')

    def test_next_routes_active_configuration_and_resumes_after_correction(self):
        with TemporaryDirectory() as directory:
            state = diagnosis.init(Path(directory) / 'diagnosis.json', {'verdict': 'fail'})
            config = diagnosis.add(state, 'The setup differs', 'Compare configuration')
            residual = diagnosis.add(state, 'Residual numerical difference', 'Compare matched operands')
            with self.assertRaisesRegex(ValueError, 'active config_mismatch'):
                diagnosis.record(state, residual, 'config_corrected', 'Unrelated configuration change', ['other.json'])
            diagnosis.record(state, config, 'config_mismatch', 'Setup differs', ['old-settings.json'])
            result = diagnosis.next_action(state)
            self.assertEqual((result['action'], result['hypotheses']), ('recompare', [config]))
            with self.assertRaisesRegex(ValueError, 'evidence'):
                diagnosis.record(state, config, 'config_corrected', 'Matched after retry')
            diagnosis.record(state, config, 'config_corrected', 'Comparable rerun still differs', ['comparable-rerun.json'])
            result = diagnosis.next_action(state)
            self.assertEqual((result['action'], result['hypothesis']['id']), ('check', residual))
            self.assertEqual([check['label'] for check in state['checks']], ['config_mismatch', 'config_corrected'])

    def test_next_checks_or_refines_residual_before_handing_off_confirmed_primary(self):
        with TemporaryDirectory() as directory:
            state = diagnosis.init(Path(directory) / 'diagnosis.json', {'verdict': 'fail'}, max_checks=3)
            primary = diagnosis.add(state, 'Main cause', 'Test the controlled intervention')
            residual = diagnosis.add(state, 'Residual cause', 'Check remaining failing metric')
            diagnosis.record(state, primary, 'primary_cause_confirmed', 'One cause reproduced', ['intervention.json'])
            result = diagnosis.next_action(state)
            self.assertEqual((result['action'], result['hypothesis']['id']), ('check', residual))
            self.assertEqual(result['confirmed_primary'], [primary])
            diagnosis.record(state, residual, 'local_source_candidate', 'Narrow this interval', ['matched-operands.json'])
            result = diagnosis.next_action(state)
            self.assertEqual(result['action'], 'refine')
            self.assertEqual([h['id'] for h in result['supported']], [residual])
            diagnosis.record(state, residual, 'unresolved', 'No actionable control remains', blocker='budget')
            result = diagnosis.next_action(state)
            self.assertEqual((result['action'], result['hypotheses']), ('repair', [primary]))
            self.assertEqual(state['trigger']['verdict'], 'fail')
            self.assertIn('check budget spent', result['reason'])

    def test_primary_label_alone_is_not_a_repair_handoff(self):
        with TemporaryDirectory() as directory:
            state = diagnosis.init(Path(directory) / 'diagnosis.json', {'verdict': 'fail'})
            rejected = diagnosis.add(state, 'Suspected cause', 'Discriminate cause')
            diagnosis.record(state, rejected, 'primary_cause_confirmed', 'Control ruled out the cause',
                             status='ruled_out')
            self.assertEqual(diagnosis.next_action(state)['action'], 'stop')

    def test_probe_without_attribution_does_not_unlock_or_reuse_but_allows_fault_diagnosis(self):
        unusable = (
            dict(outcome='inconclusive'),
            dict(outcome='inconclusive', probe_control=probe()),
            dict(outcome='match', probe_control=probe(tapped='changed endpoint')),
        )
        for outcome in unusable:
            with self.subTest(outcome=outcome):
                tap = check('bad-tap', 'probe', phase='finished', estimate=15, actual_accelerator_seconds=12,
                            evidence=['tap-result.json'], **outcome)
                alias = check('same-method', 'probe', estimate=15, fingerprint=tap['fingerprint'])
                direct = check('attribute-direct', depends_on=['bad-tap'])
                indirect = check('attribute-alias', depends_on=['same-method'])
                fault = check('debug-tap-failure', after=['bad-tap'])
                independent = check('unrelated-control')
                result = rounds.next_action(ledger(tap, alias, direct, indirect, fault, independent))
                self.assertIsNone(result['settled'][0]['decision'])
                self.assertFalse(result['settled'][0]['usable_result'])
                self.assertEqual(result['budget']['accelerator_seconds_spent'], 12)
                self.assertEqual(result['reused'], [])
                self.assertEqual(result['check_id'], 'debug-tap-failure')
                self.assertEqual({r['id']: r['reason'] for r in result['deferred']},
                                 dict(zip(('same-method', 'attribute-direct', 'attribute-alias'),
                                          ('unusable_prior_result', 'unusable_dependency', 'unusable_dependency'))))
                running_tap = check('bad-tap', 'probe', phase='running', estimate=15, job_receipt='tap-job.json')
                report = rounds.next_action(ledger(running_tap, fault, independent))
                self.assertEqual((report['action'], report['independent_check']), ('reconcile_running', 'unrelated-control'))

    def test_probe_attribution_taint_is_transitive_and_not_reusable(self):
        tap = check('bad-tap', 'probe', phase='finished', estimate=15, actual_accelerator_seconds=12,
                    evidence=['tap-result.json'], outcome='inconclusive', probe_control=probe())
        derived = check('stale-attribution', phase='finished', outcome='match', actual_accelerator_seconds=0,
                        evidence=['derived-from-tap.json'], depends_on=['bad-tap'])
        alias = check('reuse-stale-attribution', fingerprint=derived['fingerprint'])
        downstream = check('next-attribution', depends_on=['stale-attribution'])
        plan = ledger(tap, derived, alias, downstream)
        report = rounds.next_action(plan)
        self.assertEqual(report['action'], 'summarize')
        self.assertEqual(report['reused'], [])
        self.assertIsNone(report['settled'][1]['decision'])
        self.assertFalse(report['settled'][1]['usable_result'])
        for ref in ('tap-result.json', 'derived-from-tap.json'):
            plan['bounded_delivery'] = dict(established='Unsupported attribution.', not_established='Cause.',
                                            reopen_when='Confirmed evidence.', evidence=[ref])
            with self.assertRaisesRegex(ValueError, 'unverified probe|unusable result'):
                rounds.next_action(plan)

    def test_diagnostic_only_dependency_can_explain_probe_failure_not_original(self):
        tap = check('bad-tap', 'probe', phase='finished', estimate=15, actual_accelerator_seconds=12,
                    evidence=['tap-crash.json'], outcome='inconclusive')
        debug = check('probe-crash-control', phase='finished', actual_accelerator_seconds=0,
                      outcome='match', evidence=['probe-crash-explanation.json'], after=['bad-tap'])
        report = rounds.next_action(ledger(tap, debug, check('attribution', depends_on=['probe-crash-control'])))
        self.assertEqual(report['settled'][1]['decision'], debug['on_match'])
        self.assertFalse(report['settled'][1]['usable_result'])
        self.assertEqual(report['deferred'][0]['reason'], 'unusable_dependency')
        plan = ledger(tap, debug)
        plan['bounded_delivery'] = dict(established='Original classification not inferred from the crash.',
                                        not_established='Cause of original discrepancy.', reopen_when='Transparent probe.',
                                        evidence=['probe-crash-explanation.json'])
        with self.assertRaisesRegex(ValueError, 'unusable result'):
            rounds.next_action(plan)

    def test_cli_is_standard_library_and_never_launches_run(self):
        with TemporaryDirectory() as root:
            document = Path(root) / 'round.json'
            document.write_text(json.dumps(ledger(check('requires-outside-dispatch'))))
            raw = subprocess.check_output([sys.executable, '-IB', str(Path(rounds.__file__).resolve()), 'round',
                                           '--input', str(document)], cwd=root)
            self.assertEqual(json.loads(raw)['action'], 'run_check')
            self.assertEqual(list(Path(root).iterdir()), [document])

    def test_diagnosis_state_existing_upstream_pr_gate(self):
        import importlib.util

        ds_path = Path(__file__).resolve().parents[1] / 'skills/precision-repair/scripts/diagnosis_state.py'
        spec = importlib.util.spec_from_file_location('nb_diag_state_unit', ds_path)
        ds = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(ds)
        with TemporaryDirectory() as root:
            state_path = Path(root) / 'diagnosis.json'
            ds.init(state_path, {'verdict': 'fail', 'profile': 'nb-default-v1', 'failing': ['target_logprob_mae']})
            state = json.loads(state_path.read_text())
            hid = ds.add(state, 'OpenRLHF eagerly imports vLLM', 'Import trainer without vLLM', 'cpu', 'community')
            ds.record(state, hid, 'primary_cause_confirmed', 'Reproduced on H200 vs RTX 5090')
            ds.conclude(state, 'supported_defect', 'Confirmed known OpenRLHF import bug on new hardware pair')
            ds.decide(state, hid, 'library_defect', 'record_only', 'still_present',
                      repository='OpenRLHF/OpenRLHF', upstream={'main': 'present'})
            self.assertEqual(ds.audit(state)['status'], 'incomplete')
            ds.decide(state, hid, 'library_defect', 'record_only', 'existing_upstream_pr',
                      repository='OpenRLHF/OpenRLHF', upstream={'main': 'present'})
            self.assertEqual(ds.audit(state)['status'], 'incomplete')
            ds.decide(state, hid, 'library_defect', 'record_only', 'existing_upstream_pr',
                      repository='OpenRLHF/OpenRLHF', upstream={'main': 'present'},
                      existing_pr='https://github.com/openrlhf/openrlhf/pull/1487',
                      existing_case='contribution-openrlhf-910c-h200')
            audit = ds.audit(state)
            self.assertEqual(audit['status'], 'ok', audit)
            self.assertEqual(audit['drafts'], 'none')


if __name__ == '__main__':
    unittest.main()
