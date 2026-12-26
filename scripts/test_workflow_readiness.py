"""Readiness checks share the capture launch unless a side requests preflight."""

from contextlib import redirect_stdout
import io
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from tools.continuation import continue_case
from tools.workflow import init_plan, inspect_workflow, main, run_workflow


def stages(plan):
    return {stage['id']: stage for stage in plan['stages']}


class WorkflowReadinessTests(unittest.TestCase):
    def test_default_has_no_standalone_preflight(self):
        plan = stages(init_plan('inference', ['A', 'B']))
        self.assertFalse(any(name.startswith('preflight-') for name in plan))
        for name in ('capture-A', 'capture-B', 'capture-A-repeat'):
            capture = plan[name]
            self.assertIn('--receipt', capture['argv'])
            self.assertEqual(capture['outputs']['receipt'], 'receipt.json')
            self.assertEqual(capture['checks'], [{'output': 'receipt', 'pointer': '/ready', 'equals': True}])
        self.assertEqual(plan['capture-A-repeat']['depends_on'], ['capture-A'])
        self.assertEqual(plan['compare-scores']['depends_on'], ['capture-A', 'capture-B'])
        self.assertEqual(plan['compare-scores-noise']['depends_on'], ['capture-A', 'capture-A-repeat'])

    def test_cli_can_add_only_the_side_that_needs_preflight(self):
        with TemporaryDirectory() as directory, redirect_stdout(io.StringIO()):
            path = Path(directory) / 'plan.json'
            status = main(['init', '--task', 'rl', '--sides', 'A,B', '--preflight', 'B', '--output', str(path)])
            self.assertEqual(status, 0)
            plan = stages(json.loads(path.read_text()))
        self.assertNotIn('preflight-A', plan)
        self.assertEqual(plan['capture-B']['depends_on'], ['preflight-B'])
        self.assertEqual(plan['preflight-B']['execution'], plan['capture-B']['execution'])
        self.assertNotIn('--receipt', plan['capture-B']['argv'])
        self.assertIn('--receipt', plan['capture-A']['argv'])
        for invalid in (['C'], ['A', 'A']):
            with self.subTest(invalid=invalid), self.assertRaisesRegex(ValueError, 'preflight sides'):
                init_plan('rl', ['A', 'B'], preflight_sides=invalid)

    def test_failed_readiness_blocks_comparison_not_the_other_side(self):
        for separate in (False, True):
            with self.subTest(separate=separate), TemporaryDirectory() as directory:
                root = Path(directory).resolve()
                (root / 'inputs').mkdir()
                (root / 'environments').mkdir()
                for side in ('A', 'B'):
                    (root / 'environments' / f'{side}.json').write_text('{}')
                plan = init_plan('inference', ['A', 'B'], preflight_sides=['A'] if separate else [])
                by_id = stages(plan)
                for stage in plan['stages']:
                    stage['timeout'] = 10
                    # All commands are local. A exits successfully but its receipt
                    # shows that it used the wrong path or missed required records.
                    if stage['id'] in ('capture-A', 'capture-B', 'preflight-A'):
                        command = ('from pathlib import Path; import sys\n'
                                   'for name in sys.argv[2:]:\n'
                                   '    path = Path(name)\n'
                                   '    path.parent.mkdir(parents=True, exist_ok=True)\n'
                                   '    path.write_text(sys.argv[1])\n')
                        stage['argv'] = [sys.executable, '-c', command,
                                         json.dumps({'ready': stage['side'] != 'A'}),
                                         *(f'{{run}}/{path}' for key, path in stage['outputs'].items() if key != 'packet')]
                    else:
                        stage['argv'] = [sys.executable, '-c', 'raise SystemExit("blocked stage ran")']
                plan_path = root / 'plan.json'
                plan_path.write_text(json.dumps(plan))
                result = run_workflow(plan_path, root / 'work', jobs=2)
                failed = 'preflight-A' if separate else 'capture-A'
                self.assertEqual({row['id'] for row in result['stages']}, {'capture-B'})
                blocked = {row['stage']: row for row in result['blocked_actions']}
                self.assertEqual(blocked[failed]['skill'], 'framework-adapt')
                self.assertIn('receipt/ready', blocked[failed]['reason'])
                for name in by_id.keys() - {failed, 'capture-B'}:
                    self.assertEqual(blocked[name]['state'], 'dependency')


class WorkflowEngineTests(unittest.TestCase):
    def test_uncached_capture_timing_and_report_paths_do_not_reset_model_limit(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            capture = dict(id='capture-A-repeat', skill='precision-compare', timeout=5, cache=False,
                           inputs=['data'], outputs=dict(receipt='receipt.json', scores='scores.json'),
                           checks=[dict(output='receipt', pointer='/ready', equals=True)],
                           argv=[sys.executable, '-c', """
import json, sys
from pathlib import Path
run = Path(sys.argv[1])
(run/'receipt.json').write_text(json.dumps(dict(ready=True, wall_seconds=int(run.name.rsplit("-attempt", 1)[1].split("-")[0]))))
(run/'scores.json').write_text(Path('data').read_text())
""", '{run}'])
            compare = dict(id='compare-scores-noise', skill='precision-compare', timeout=5,
                           depends_on=[capture['id']], outputs=dict(report='report.json'),
                           argv=[sys.executable, '-c', """
import json, sys
from pathlib import Path
doc = dict(kind='target-scores', sources=dict(side_b=sys.argv[1]), metrics=Path(sys.argv[1]).read_text())
Path(sys.argv[2]).write_text(json.dumps(doc))
""", '{artifact:capture-A-repeat:scores}', '{run}/report.json'])
            gate = dict(id='gate', skill='precision-compare', timeout=5, depends_on=[compare['id']],
                        outputs=dict(result='result'), checks=[dict(output='result', pointer='', equals=True)],
                        argv=[sys.executable, '-c', 'from pathlib import Path; import sys; '
                              'Path(sys.argv[1]).write_text("false")', '{run}/result'])
            (root/'data').write_text('original')
            (root/'plan.json').write_text(json.dumps(dict(schema_version=1, id='repeat', budget_seconds=60,
                                                         stages=[capture, compare, gate])))
            cfg = dict(plan='plan.json', agent_argv=[sys.executable, '-c', 'pass', '{prompt}'],
                       agent_stages=['gate'], completion_stage='gate', max_calls=6, budget_seconds=60)
            config, workspace = root/'config.json', root/'work'
            config.write_text(json.dumps(cfg))
            first = continue_case(config, workspace)
            self.assertEqual(first['calls'], 2)
            self.assertEqual(first['status'], 'blocked')
            self.assertEqual(first['workflow']['attempts'], 9)
            self.assertEqual(continue_case(config, workspace)['calls'], 2)
            (root/'data').write_text('changed')
            self.assertEqual(continue_case(config, workspace)['calls'], 4)

    def test_repeat_reuse_tracks_the_verified_primary_run(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            plan = init_plan('inference', ['A', 'B'], dtype='fp32')
            by_id = stages(plan)
            plan['stages'] = [by_id[name] for name in ('capture-A', 'capture-A-repeat', 'compare-scores-noise')]
            (root / 'input').write_text('first')
            for stage in plan['stages']:
                stage.pop('execution', None)
                stage.update(inputs=['input'], outputs={'receipt': 'receipt.json'},
                             argv=[sys.executable, '-c', 'import sys; from pathlib import Path; '
                                   'Path(sys.argv[1]).write_text(\'{"ready":true}\')', '{run}/receipt.json'])
            path, workspace = root / 'plan.json', root / 'ws'
            path.write_text(json.dumps(plan))

            def execute(*refresh):
                report = run_workflow(path, workspace, refresh=refresh)
                self.assertEqual(report['status'], 'completed', report)
                return report

            first = execute()
            self.assertEqual(first['attempts'], 3)
            self.assertNotEqual(first['stages'][0]['run'], first['stages'][1]['run'])
            self.assertEqual(execute()['attempts'], 3)
            self.assertEqual(execute('capture-A-repeat')['attempts'], 5)
            # Even a byte-identical replacement must bind to the new capture path.
            Path(first['stages'][0]['outputs']['receipt']['path']).unlink()
            self.assertEqual(execute()['attempts'], 8)
            (root / 'input').write_text('second')
            self.assertEqual(execute()['attempts'], 11)
            self.assertEqual(execute('capture-A')['attempts'], 14)
            by_id['capture-A-repeat']['cache'] = False
            path.write_text(json.dumps(plan))
            execute()
            self.assertFalse(execute()['stages'][1]['reused'])

    def test_summary_and_full_report_cli(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            path, workspace = root / 'plan.json', root / 'ws'
            stage = dict(id='probe', skill='framework-adapt', timeout=5,
                         outputs={'out': 'out'}, argv=[sys.executable, '-c',
                             'import sys; print("private log"); sys.exit(1)'])
            path.write_text(json.dumps(dict(schema_version=1, id='case', budget_seconds=20, stages=[stage])))

            def cli(expected, command, *flags):
                with redirect_stdout(io.StringIO()) as stdout:
                    code = main([command, '--plan', str(path), '--workspace', str(workspace), *flags])
                self.assertEqual(code, expected, stdout.getvalue())
                return json.loads(stdout.getvalue())

            preview = cli(1, 'status', '--summary')
            self.assertEqual(preview['next_action']['state'], 'runnable')
            self.assertFalse(workspace.exists())
            self.assertEqual(cli(2, 'run', '--output', str(path))['status'], 'error')
            self.assertFalse(workspace.exists())
            full = root / 'result.json'
            result = cli(1, 'run', '--output', str(full))
            self.assertEqual(result['output'], str(full))
            self.assertNotIn('private log', json.dumps(result))
            detail = json.loads(full.read_text())
            self.assertIn('private log', json.dumps(detail))
            self.assertEqual(result['next_action']['failure_class'], detail['next_action']['failure_class'])
            self.assertEqual(result['next_action']['stage'], 'probe')
            self.assertEqual(cli(1, 'watch', '--watch-seconds', '5', '--summary')['attempts'], 1)
            self.assertEqual(cli(1, 'status'), detail)

    def test_observe_live_child_without_blocking_independent_capture(self):
        def stage(name, side, depends_on=()):
            return dict(id=name, side=side, skill='precision-compare', depends_on=list(depends_on),
                        timeout=5, outputs={'out': 'out'}, argv=[sys.executable, '-c',
                            'from pathlib import Path; import sys; Path(sys.argv[1]).write_text("complete")',
                            '{run}/out'])

        with TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            plan_path = root / 'plan.json'
            plan = dict(schema_version=1, id='recovery', budget_seconds=30, stages=[
                stage('prepare-A', 'A'), stage('capture-A', 'A', ('prepare-A',)), stage('capture-B', 'B'),
                stage('compare', 'compare', ('capture-A', 'capture-B'))])
            plan_path.write_text(json.dumps(plan))
            workspace = root / 'work'
            prefix = 'A-recovery-capture-A-attempt1-'
            folder = workspace / 'runs' / (prefix + '20260101T000000Z')
            folder.mkdir(parents=True)
            # The current test process guarantees a live PID without spawning an orphan.
            command = folder / 'command.json'
            command.write_text(json.dumps(dict(status='running', child_pid=os.getpid(), returncode=None)))
            for name in ('stdout.bin', 'stderr.bin'):
                (folder / name).touch()
            state_path = workspace / 'state.json'
            receipt = dict(stage='capture-A', skill='precision-compare', status='running', run_prefix=prefix,
                           timeout=5, wall_seconds=0, outputs={})
            original = json.dumps(dict(schema_version=1, id='recovery', root=str(root), history=[receipt]))
            state_path.write_text(original)
            snapshot = inspect_workflow(plan_path, workspace)
            self.assertEqual({row['stage'] for row in snapshot['runnable_actions']}, {'capture-B'})
            self.assertEqual(state_path.read_text(), original)
            self.assertEqual(snapshot['blocked_actions'][0]['child_pid'], os.getpid())

            for refreshed in ('capture-A', 'prepare-A'):
                with self.subTest(refresh=refreshed), self.assertRaisesRegex(ValueError, 'cannot refresh.*capture-A'):
                    run_workflow(plan_path, workspace, refresh=[refreshed], jobs=2)
            self.assertEqual(state_path.read_text(), original)

            plan['budget_seconds'] = 5
            plan_path.write_text(json.dumps(plan))
            budgeted = run_workflow(plan_path, workspace, jobs=2)
            self.assertEqual(budgeted['attempts'], 1)
            self.assertEqual({row['state'] for row in budgeted['blocked_actions'] if row['stage'] == 'capture-B'}, {'budget'})
            plan['budget_seconds'] = 30
            plan_path.write_text(json.dumps(plan))
            result = run_workflow(plan_path, workspace, jobs=2)
            self.assertEqual({row['id'] for row in result['stages']}, {'capture-B'})
            self.assertEqual(result['attempts'], 2)
            blocked = {row['stage']: row for row in result['blocked_actions']}
            self.assertEqual(blocked['prepare-A']['state'], 'dependency')
            self.assertIn('waiting for live dependents', blocked['prepare-A']['reason'])
            self.assertEqual(blocked['capture-A']['state'], 'observe')
            self.assertEqual(Path(blocked['capture-A']['run']), folder)
            self.assertEqual(blocked['compare']['state'], 'dependency')
            self.assertEqual(json.loads(command.read_text())['child_pid'], os.getpid())
            repeated = run_workflow(plan_path, workspace)
            self.assertEqual(repeated['attempts'], 2)
            self.assertTrue(repeated['stages'][0]['reused'])

    def test_recovers_terminal_outputs_before_unblocking_dependents(self):
        def stage(name, side, deps):
            return dict(id=name, side=side, skill='precision-compare', depends_on=deps, timeout=5,
                        outputs={'out': 'out'}, argv=[sys.executable, '-c',
                            'from pathlib import Path; import json, sys; Path(sys.argv[1]).write_text(json.dumps("verified"))',
                            '{run}/out'], checks=[dict(output='out', pointer='', equals='verified')])

        with TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            plan_path, workspace = root / 'plan.json', root / 'work'
            first = stage('capture-A', 'A', [])
            plan = dict(schema_version=1, id='terminal', budget_seconds=30, stages=[first])
            plan_path.write_text(json.dumps(plan))
            completed = run_workflow(plan_path, workspace)['stages'][0]
            recorded_run = Path(completed['run'])
            state_path = workspace / 'state.json'
            state = json.loads(state_path.read_text())
            # Emulate a crash after record_run saved its verified terminal command
            # receipt, but before the workflow finished output validation.
            state['history'][0].update(status='running', outputs={}, wall_seconds=0)
            state_path.write_text(json.dumps(state))
            plan['stages'].append(stage('compare', 'compare', ['capture-A']))
            plan_path.write_text(json.dumps(plan))
            snapshot = inspect_workflow(plan_path, workspace)
            self.assertEqual(snapshot['runnable_actions'][0]['reason'], 'validate terminal outputs')
            resumed = run_workflow(plan_path, workspace)
            self.assertEqual(resumed['status'], 'completed', resumed)
            self.assertEqual(resumed['attempts'], 2)
            self.assertTrue(resumed['stages'][0]['reused'])
            self.assertEqual(Path(resumed['stages'][0]['run']), recorded_run)

    def test_default_plan_hashes_interpreted_comparison_and_acceptance_sources(self):
        for task in ('inference', 'sft', 'rl'):
            with self.subTest(task=task):
                by_id = stages(init_plan(task, ['A', 'B'], dtype='bf16'))
                for stage in by_id.values():
                    if not (stage['id'].startswith('compare-') or stage['id'] == 'acceptance'):
                        continue
                    self.assertIn(stage['argv'][1], stage['inputs'])
                    self.assertTrue(Path(stage['argv'][1]).is_file())
                argv = by_id['acceptance']['argv']
                self.assertEqual(argv[argv.index('--sides') + 1:argv.index('--sides') + 3], ['A', 'B'])
                self.assertEqual(argv[argv.index('--noise-for') + 1:argv.index('--noise-for') + 3],
                                 ['{artifact:compare-scores:report}', '{artifact:compare-scores-noise:report}'])

        with TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            script = root / 'acceptance.py'
            script.write_text('from pathlib import Path\nimport sys\nPath(sys.argv[1]).write_text("first")\n')
            with patch('tools.workflow._compare_scripts', return_value=root):
                generated = init_plan('inference', ['A', 'B'], dtype='bf16')
            # Retain the generated interpreter argv and its inputs; isolate the cache
            # behavior from the numerical acceptance fixture and upstream artifacts.
            stage = stages(generated)['acceptance']
            stage.pop('acceptance_output')
            stage.update(depends_on=[], argv=stage['argv'][:2] + ['{run}/acceptance.json'])
            generated['stages'] = [stage]
            plan_path = root / 'plan.json'
            plan_path.write_text(json.dumps(generated))
            workspace = root / 'work'
            initial = run_workflow(plan_path, workspace)
            self.assertEqual(initial['attempts'], 1)
            self.assertTrue(run_workflow(plan_path, workspace)['stages'][0]['reused'])
            script.write_text(script.read_text().replace('first', 'second'))
            rerun = run_workflow(plan_path, workspace)
            self.assertEqual(rerun['attempts'], 2)
            self.assertFalse(rerun['stages'][0]['reused'])
            self.assertEqual(Path(rerun['stages'][0]['outputs']['acceptance']['path']).read_text(), 'second')
            self.assertEqual(Path(initial['stages'][0]['outputs']['acceptance']['path']).read_text(), 'first')


if __name__ == '__main__':
    unittest.main()
