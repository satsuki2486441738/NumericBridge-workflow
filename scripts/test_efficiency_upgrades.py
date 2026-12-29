from copy import deepcopy
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
from xml.etree import ElementTree

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'skills' / 'precision-compare' / 'scripts' / 'adapters'))

from scripts.install import install_skills  # noqa: E402
from tools.recipe_lookup import lookup_recipe  # noqa: E402
from tools.bootstrap_case import bootstrap_case  # noqa: E402
from tools.case_state import summarize_telemetry, validate as validate_state  # noqa: E402
from tools.check_env_parity import check_parity  # noqa: E402
from tools.record_run import extract_error_excerpt, record_run  # noqa: E402
import diffusion_capture  # noqa: E402
import vllm_capture  # noqa: E402


class EfficiencyUpgradesTests(unittest.TestCase):
    def test_exit_notifications_preserve_codes_and_timeout_receipts(self):
        with tempfile.TemporaryDirectory() as directory:
            for name, code, timeout, expected in [
                    ('quick', 'pass', 5, ('completed', 0)),
                    ('reject', 'raise SystemExit(3)', 5, ('failed', 3)),
                    ('slow', 'import time; time.sleep(10)', .1, ('timed_out', 124))]:
                folder, cmd = record_run(directory, 'compare', name, timeout, [sys.executable, '-IB', '-c', code])
                self.assertEqual((cmd['status'], cmd['returncode']), expected)
                self.assertIsNotNone(cmd['child_returncode'])
                self.assertEqual(json.loads((folder / 'command.json').read_text()), cmd)

    def test_exit_notification_fallback_on_unavailable_kernel(self):
        with tempfile.TemporaryDirectory() as directory, patch(
                'tools.record_run.os.pidfd_open', create=True, side_effect=PermissionError) as denied:
            _, cmd = record_run(directory, 'compare', 'fallback', 5, [sys.executable, '-IB', '-c', 'print(10)'])
            denied.assert_called_once_with(cmd['child_pid'])
            self.assertEqual((cmd['status'], cmd['child_returncode']), ('completed', 0))

    def test_installed_bootstrap_points_to_real_recipes_and_unbound_stages(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            install_skills(ROOT / 'skills', root / 'skills')
            scripts = root / 'skills' / 'precision-compare' / 'scripts'
            case = root / 'case'
            result = subprocess.run([
                sys.executable, '-B', '-m', 'tools.bootstrap_case', '--case-dir', str(case),
                '--model', 'fixture', '--framework', 'vLLM', '--sides', 'A,B',
                '--hardware-a', 'Ascend 910C', '--hardware-b', 'NVIDIA H200',
            ], cwd=scripts, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            summary = json.loads(result.stdout)
            self.assertFalse(summary['runnable'])
            self.assertEqual(summary['todo'], ['capture-A', 'capture-B', 'capture-A-repeat', 'check-exact'])
            self.assertIn('bind', json.loads((case / 'case-state.json').read_text())['next_action'])
            recipes = json.loads((case / 'recipe-lookup.json').read_text())
            for side in ('side_a', 'side_b'):
                self.assertTrue(Path(recipes[side]['recipes'][0]['doc_path']).is_file())
                self.assertTrue(Path(summary['adapters'][side]).is_file())

    def test_extract_error_excerpt_strips_tqdm_and_keeps_traceback(self):
        noisy = '\n'.join([
            'Loading checkpoint shards:   0%|          | 0/4 [00:00<?, ?it/s]\rLoading checkpoint shards: 100%|██████████| 4/4 [00:02<00:00,  2.00it/s]',
            'WARNING: repeated warning',
            'WARNING: repeated warning',
            'WARNING: repeated warning',
            'Traceback (most recent call last):',
            '  File "run.py", line 42, in <module>',
            '    out = model(x)',
            'RuntimeError: ACL_ERROR_RT_MEMORY_ALLOCATION',
        ])
        excerpt = extract_error_excerpt(noisy, max_lines=10)
        self.assertFalse(any('Loading checkpoint shards' in line for line in excerpt))
        self.assertEqual(excerpt.count('WARNING: repeated warning'), 1)
        self.assertIn('RuntimeError: ACL_ERROR_RT_MEMORY_ALLOCATION', excerpt)

    def test_check_env_parity_catches_skew_and_allows_cpu_reference(self):
        env_a = dict(
            backend='cann',
            framework=dict(status='observed', name='vllm', value='0.18.0+empty'),
            torch=dict(status='observed', name='torch', value='2.9.0'),
            libraries=dict(transformers='5.3.0', peft='0.20.0'),
        )
        env_b = dict(
            backend='cuda',
            framework=dict(status='observed', name='vllm', value='0.18.0+cu128'),
            torch=dict(status='observed', name='torch', value='2.9.0+cu128'),
            libraries=dict(transformers='4.57.0', peft='0.20.0'),
        )
        skew = check_parity(env_a, env_b)
        self.assertEqual(skew['status'], 'mismatch')
        self.assertEqual([m['library'] for m in skew['mismatches']], ['transformers'])

        env_cpu = dict(
            backend='cpu',
            framework=dict(status='observed', name='transformers', value='5.3.0'),
            torch=dict(status='observed', name='torch', value='2.9.0+cpu'),
            libraries=dict(transformers='5.3.0', peft='0.20.0'),
        )
        cpu_ok = check_parity(env_a, env_cpu)
        self.assertEqual(cpu_ok['status'], 'ok')
        self.assertEqual(len(cpu_ok['intentional_diffs']), 1)

    def test_bootstrap_case_paired_and_diffusion_cpu_ref(self):
        with tempfile.TemporaryDirectory() as tmp:
            paired_dir = Path(tmp) / 'paired'
            res = bootstrap_case(
                paired_dir,
                model='Qwen/Qwen3-0.6B',
                framework='vLLM',
                task='inference',
                sides=['ascend-910c', 'nvidia-h200'],
                dtype='bf16',
            )
            self.assertEqual(res['status'], 'bootstrapped')
            self.assertTrue((paired_dir / 'plan.json').is_file())
            self.assertTrue((paired_dir / 'case-state.json').is_file())
            self.assertTrue((paired_dir / 'recipe-lookup.json').is_file())
            self.assertIn('vllm-inference-ascend', res['recipes']['side_a'])
            self.assertIn('vllm-inference-nvidia', res['recipes']['side_b'])

            diff_dir = Path(tmp) / 'h3'
            res2 = bootstrap_case(
                diff_dir,
                model='MiniMax-H3',
                framework='Diffusers',
                task='inference',
                sides=['ascend-910c'],
                dtype='bf16',
                mode='cpu-ref',
                profile='nb-diffusion-v1',
                cpu_dtype='fp32',
                param_count=8_000_000_000,
                host_ram_bytes=96 * (1024 ** 3),
            )
            self.assertEqual(res2['profile'], 'nb-diffusion-v1')
            self.assertEqual(res2['cpu_dtype'], 'fp32')
            self.assertTrue((diff_dir / 'cpu-reference-plan.json').is_file())
            self.assertTrue((diff_dir / 'contracts' / 'diffusion-step.json').is_file())

    def test_adapters_helpers_and_case_telemetry(self):
        with tempfile.TemporaryDirectory() as tmp:
            noise_path = Path(tmp) / 'noise.npy'
            info = diffusion_capture.init_noise([1, 4, 2, 8, 8], 42, noise_path)
            self.assertEqual(len(info['sha256']), 64)
            self.assertTrue(noise_path.is_file())

        aligned = vllm_capture.extract_prompt_target_logprobs(
            [101, 202, 303],
            [None, {202: -0.5}, {303: -1.25}],
        )
        self.assertEqual(aligned, [-0.5, -1.25])

        state = dict(
            status='in_progress', stage='comparison', next_action='Run acceptance',
            running_jobs=[], sessions=1,
            delivery_summary=dict(schema_version=1,
                                  original=dict(verdict='not_run', verification='not_run', evidence=[]),
                                  delivery=dict(outcome='partial', evidence=[]), candidates=[]),
            stage_telemetry=dict(stages=[
                dict(stage='environment', entered_at='2026-12-11T00:00:00Z', exited_at='2026-12-11T00:02:00Z',
                     attempts=2, command_wall_seconds=45.5, agent_turns=6,
                     token_usage=dict(input_tokens=12000, output_tokens=1500, cached_tokens=8000)),
            ]),
        )
        self.assertEqual(validate_state(state)['status'], 'ok')
        tel = summarize_telemetry(state)
        self.assertEqual(tel['total_retries'], 1)
        self.assertEqual(tel['total_agent_turns'], 6)
        self.assertEqual(tel['token_usage']['input_tokens'], 12000)

    def test_workflow_md_stays_lean_and_preserves_all_nine_stages(self):
        wf = (ROOT / 'skills' / 'numericbridge' / 'references' / 'workflow.md').read_text(encoding='utf-8')
        self.assertLess(len(wf), 8000, 'workflow.md router should stay lean (<8 KB)')
        snippets = wf.split('```xml\n')[1:]
        stage_ids = [
            stage.attrib['id'] for snippet in snippets
            for stage in ElementTree.fromstring('<workflow>' + snippet.split('```', 1)[0] + '</workflow>').findall('stage')
        ]
        self.assertEqual(stage_ids, [
            'request', 'community_lookup', 'environment', 'comparison',
            'diagnosis', 'repair', 'operator_optimization', 'delivery', 'community_contribution',
        ])

    def test_precision_repair_router_is_lean_and_summarize_log_condenses_pytest(self):
        from tools.summarize_log import summarize_log_text

        skill = (ROOT / 'skills' / 'precision-repair' / 'SKILL.md').read_text(encoding='utf-8')
        self.assertLess(len(skill), 6000, 'precision-repair SKILL.md router should stay lean (<6 KB)')
        for heading in ('## Diagnose', '## Hand off to optimization', '## Patch and verify', '## Declare contribution decisions'):
            self.assertIn(heading, skill)
        for stage_doc in ('stage-localize.md', 'stage-patch-verify.md', 'stage-decisions.md'):
            self.assertTrue((ROOT / 'skills' / 'precision-repair' / 'references' / stage_doc).is_file())

        verbose_log = '\n'.join(
            ['=== test session starts ===']
            + [f'DEBUG step {i} tensor norm=1.000' for i in range(400)]
            + [
                'Traceback (most recent call last):',
                'AssertionError: max abs diff 0.125 > 0.001',
                'FAILED tests/test_rms.py::test_bf16 - AssertionError: max abs diff 0.125 > 0.001',
                '========================= 1 failed, 12 passed in 3.21s =========================',
            ]
        )
        digest = summarize_log_text(verbose_log, tail=5, max_errors=5)
        self.assertEqual(digest['kind'], 'pytest')
        self.assertEqual(digest['total_lines'], 405)
        self.assertTrue(any('1 failed, 12 passed' in s for s in digest['test_summary']))
        self.assertTrue(any('AssertionError' in e for e in digest['error_highlights']))
        self.assertEqual(len(digest['tail_lines']), 5)

    def test_environment_receipt_parity_output_and_runtime_probe_distributions(self):
        from tools.environment_receipt import collect_environment, collect_parity_bundle, main as env_main

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rec_a = root / 'env-a.json'
            par_a = root / 'parity-a.json'
            sha = 'a' * 64
            env_main([
                '--backend', 'cpu', '--framework', 'pip', '--no-plugin', '--bare-metal',
                '--include-source-state', '--parity-output', str(par_a),
                '--checkpoint-sha256', sha, '--output', str(rec_a),
            ])
            strict_doc = json.loads(rec_a.read_text(encoding='utf-8'))
            parity_doc = json.loads(par_a.read_text(encoding='utf-8'))
            self.assertNotIn('libraries', strict_doc)
            self.assertEqual(parity_doc['kind'], 'environment-parity-input')
            self.assertEqual(parity_doc['checkpoint_sha256'], sha)
            self.assertIn('libraries', parity_doc)

            # check_parity also reads runtime_probe.py `distributions` format
            probe_a = dict(backend='cuda', framework=dict(status='observed', name='vllm', value='0.18.0'),
                           distributions=dict(transformers=dict(version='5.3.0')))
            probe_b = dict(backend='cann', framework=dict(status='observed', name='vllm', value='0.18.0'),
                           distributions=dict(transformers=dict(version='4.57.0')))
            res = check_parity(probe_a, probe_b)
            self.assertEqual(res['status'], 'mismatch')
            self.assertEqual([m['library'] for m in res['mismatches']], ['transformers'])
            # Helper API also validates receipt and builds bundle
            b = collect_parity_bundle(collect_environment('cpu', 'pip', no_plugin=True, bare_metal=True))
            self.assertEqual(b['kind'], 'environment-parity-input')


def bundle(backend, name, version='1.0', torch='2.8.0'):
    return dict(kind='environment-parity-input', schema_version=1, backend=backend,
                framework=dict(status='observed', name=name, value=version, source='installed-distribution'),
                libraries={name: version, 'torch': torch},
                source_state=dict(framework=dict(status='installed_wheel')))


class BootstrapRoutingTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.case = self.root / 'case'

    def read(self, name):
        return json.loads((self.case / name).read_text(encoding='utf-8'))

    def create(self, **kwargs):
        params = dict(model='toy', task='rl', framework='VeRL', mode='cpu-ref',
                      sides=['ascend-a'], param_count=10**9, host_ram_bytes=12 * 1024**3)
        return bootstrap_case(self.case, **{**params, **kwargs})

    def write(self, name, doc):
        path = self.root / name
        path.write_text(json.dumps(doc), encoding='utf-8')
        return path

    def test_cpu_selection_propagates_to_all_artifacts_and_keeps_acceptance_dtype(self):
        result = self.create()
        self.assertEqual(result['cpu_dtype'], 'fp32')
        sides = ['ascend-a', 'cpu-fp32']
        self.assertEqual(result['sides'], sides)
        plan = self.read('plan.json')
        self.assertEqual(plan['workload']['sides'], sides)
        self.assertEqual(plan['workload']['cpu_dtype'], 'fp32')
        self.assertEqual(self.read('request.json')['sides'], sides)
        self.assertEqual(self.read('cpu-reference-plan.json')['side_id'], sides[1])
        self.assertTrue((self.case / 'environments/cpu-fp32.json').exists())
        self.assertFalse((self.case / 'environments/cpu-fp64.json').exists())
        for path in (self.case / 'contracts').glob('*.json'):
            self.assertEqual(self.read(path)['sides'], dict(side_a=sides[0], side_b=sides[1]))
        argv = plan['stages'][-1]['argv']
        self.assertEqual(argv[argv.index('--dtype') + 1], 'bf16')
        self.assertEqual(argv[argv.index('--sides') + 1:argv.index('--sides') + 3], sides)
        self.assertEqual(result['todo'], ['capture-ascend-a', 'capture-cpu-fp32', 'capture-ascend-a-repeat', 'check-exact'])
        self.assertFalse(result['runnable'])

    def test_cpu_explicit_precision_and_limit(self):
        result = self.create(cpu_dtype='fp64')
        self.assertEqual(result['cpu_dtype'], 'fp64')
        self.assertEqual(result['cpu_scope'], 'bounded-layer-or-window')
        self.assertIn('bound_cpu_scope', result['next'])
        self.case = self.root / 'pinned'
        result = self.create(sides=['ascend-a', 'cpu-fp32'], host_ram_bytes=128 * 1024**3)
        self.assertEqual(result['cpu_dtype'], 'fp32')
        self.assertEqual(result['cpu_scope'], 'full-model')

    def test_invalid_cpu_constraints_leave_no_case(self):
        for changes in [dict(cpu_dtype='fp32', mode='cpu-fp64'),
                        dict(cpu_dtype='fp64', sides=['ascend-a', 'cpu-fp32']),
                        dict(hardware_b='NVIDIA H100'), dict(host_ram_bytes=-1),
                        dict(checkpoint_bytes=10), dict(param_count=0)]:
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                self.create(**changes)
            self.assertFalse(self.case.exists())

    def test_training_routes_are_separate_from_inference_and_sft(self):
        result = self.create()
        self.assertEqual(result['recipes'], dict(side_a=['rl-update-accelerator'], side_b=['rl-replay-cpu']))
        self.assertEqual(result['adapters'], dict(side_a=None, side_b=None))
        self.assertIn('eager', result['cpu_backend'])
        exact = self.read('contracts/exact-checks.json')['required_checks']
        self.assertTrue({'action-mask', 'action-positions', 'valid-action-count', 'rewards'} <= set(exact))
        self.assertIn('fixed', ' '.join(self.read('cpu-reference-plan.json')['alignment_checklist']).lower())
        self.case = self.root / 'sft'
        sft = self.create(task='sft', framework='PyTorch')
        self.assertEqual(sft['recipes']['side_a'], ['transformers-inference-sft-all'])
        self.assertFalse(any(sft['adapters'].values()))
        self.assertNotIn('rewards', self.read('contracts/exact-checks.json')['required_checks'])

    def test_mixed_stack_routes_record_requested_names_and_lookup_once(self):
        from tools import recipe_lookup
        with patch.object(recipe_lookup, '_load_index', wraps=recipe_lookup._load_index) as load:
            result = self.create(mode='paired', sides=['npu-a', 'cuda-b'], framework='MindSpeed_RL',
                                 framework_b='NeMo RL')
            self.assertEqual(load.call_count, 1)
        self.assertTrue(all(result['recipes'].values()))
        self.assertEqual(self.read('request.json')['frameworks'], dict(side_a='MindSpeed_RL', side_b='NeMo RL'))
        self.assertEqual(self.read('recipe-lookup.json')['side_b']['query']['framework'], 'NeMo RL')
        self.assertEqual(self.read('request.json')['framework'], 'MindSpeed_RL')

    def test_no_guessed_stack_or_wrong_profile(self):
        unknown = self.create(framework='custom-X')
        self.assertFalse(any(unknown['recipes'].values()))
        self.assertFalse(any(unknown['adapters'].values()))
        self.assertIn('custom_recipe', unknown['next'])
        for fw in ['TRL', 'verl', 'OpenRLHF', 'slime', 'ms-swift', 'AReaL', 'ROLL']:
            with self.subTest(fw=fw):
                self.assertTrue(lookup_recipe(hardware='NVIDIA H100', task='rl', framework=fw)['matched'])
                self.assertTrue(lookup_recipe(hardware='CPU', task='rl', framework=fw)['matched'])
        for hw, fw in [('NVIDIA H100', 'vllm'), ('CPU', 'vLLM'), ('NVIDIA H100', 'verl-plus'),
                       ('unlisted-device', 'TRL')]:
            self.assertFalse(lookup_recipe(hardware=hw, task='rl', framework=fw)['matched'])
        one = lookup_recipe(hardware='CPU', task='inference', framework='PyTorch', profile='nb-default-v1')
        self.assertEqual([r['id'] for r in one['recipes']], ['transformers-inference-sft-all'])
        self.assertTrue(lookup_recipe(hardware='CPU', task='inference', framework='MiniMax-H3')['matched'])

    def test_late_collision_preserves_existing_case(self):
        self.case.mkdir()
        target = self.case / 'plan.json'
        target.write_text('already present', encoding='utf-8')
        with self.assertRaises(FileExistsError):
            self.create()
        self.assertEqual(list(self.case.iterdir()), [target])
        self.assertEqual(target.read_text(), 'already present')

    def test_reuse_bundles_preserves_standalone_parity_and_strict_receipts(self):
        a = bundle('cann', 'verl', torch='2.8.0+npu')
        b = bundle('cpu', 'torch', '2.8.0+cpu', '2.8.0+cpu')
        paths = [self.write('a.json', a), self.write('b.json', b)]
        result = self.create(parity_a=paths[0], parity_b=paths[1], framework_b='PyTorch')
        self.assertEqual(result['parity'], 'ok')
        self.assertNotIn('check_parity', result['next'])
        self.assertIn('community_lookup', result['next'])
        self.assertIn('bind', result['next'])
        self.assertFalse(result['runnable'])
        saved = self.read('parity.json')
        self.assertEqual(saved.pop('input_sha256'), {key: hashlib.sha256(p.read_bytes()).hexdigest()
                                                    for key, p in zip(('side_a', 'side_b'), paths)})
        self.assertEqual(saved, check_parity(a, b))
        self.assertEqual(result['intentional_diffs'], ['verl vs torch'])
        self.assertNotIn('environment_receipts', self.read('case-state.json'))

    def test_refuse_unusable_or_swapped_evidence_before_writing(self):
        a = bundle('cann', 'verl')
        b = bundle('cpu', 'torch', '2.8.0')
        pa, pb = self.write('a', a), self.write('b', b)
        with self.assertRaises(ValueError):
            check_parity({}, {})
        for left, right in [(pa, None), (pb, pa), (pa, pa)]:
            with self.subTest(left=left, right=right), self.assertRaises(ValueError):
                self.create(parity_a=left, parity_b=right)
            self.assertFalse(self.case.exists())
        for bad in [{}, {**a, 'libraries': {}}, {**a, 'libraries': {'verl': '2.0'}},
                    {**a, 'source_state': {}}, {**a, 'checkpoint_sha256': 'bad'}, {**a, 'checkpoint_sha256': '0' * 64},
                    {**a, 'framework': {'status': 'unknown'}}, bundle('cann', 'unrelated')]:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                self.create(parity_a=self.write('bad', bad), parity_b=pb)
            self.assertFalse(self.case.exists())

    def test_cli_mismatch_is_actionable_and_never_skips_checks(self):
        install_skills(ROOT / 'skills', self.root / 'skills')
        scripts = self.root / 'skills' / 'precision-compare' / 'scripts'
        a, b = bundle('cann', 'verl'), bundle('cuda', 'trl', torch='2.9.0')
        a['source_state']['framework'] = dict(status='git_checkout', commit='a' * 40, dirty=True)
        a['checkpoint_sha256'], b['checkpoint_sha256'] = '1' * 64, '2' * 64
        command = [sys.executable, '-B', '-m', 'tools.bootstrap_case', '--case-dir', str(self.case),
                   '--task', 'rl', '--model', 'toy', '--framework', 'verl', '--framework-b', 'trl',
                   '--sides', 'ascend-a,nvidia-b', '--summary']
        run = subprocess.run(command + ['--parity-a', str(self.write('a', a)),
                                       '--parity-b', str(self.write('b', b))],
                             cwd=scripts, text=True, capture_output=True)
        self.assertEqual(run.returncode, 1, run.stderr + run.stdout)
        summary = json.loads(run.stdout)
        self.assertEqual(summary['parity'], 'mismatch')
        self.assertIn('resolve_parity', summary['next'])
        self.assertNotIn('bind', summary['next'])
        self.assertEqual(set(summary['mismatches']), {'verl vs trl', 'torch', 'side_a:framework', 'checkpoint'})
        self.assertFalse(summary['runnable'])
        self.assertFalse(self.read('parity.json')['passed'])
        self.assertIn('parity.json', self.read('case-state.json')['next_action'])
        for side in self.read('recipe-lookup.json').values():
            self.assertTrue(Path(side['recipes'][0]['doc_path']).is_file())
        self.assertNotIn(str(self.root), run.stdout)

    def test_summary_keeps_blockers_and_skips_unused_imports(self):
        code = ('from tools.bootstrap_case import main\nimport sys\n'
                'rc=main()\n'
                'assert not {"tools.community_search","tools.environment_receipt","tools.operator_optimization"}'
                '.intersection(sys.modules)\nraise SystemExit(rc)')
        run = subprocess.run([sys.executable, '-B', '-c', code, '--case-dir', str(self.case), '--task', 'rl',
                              '--model', 'toy', '--framework', 'verl', '--sides', 'ascend-a',
                              '--mode', 'cpu-ref', '--param-count', '1000000000', '--host-ram-bytes', '1024',
                              '--summary'], cwd=ROOT, text=True, capture_output=True)
        self.assertEqual(run.returncode, 0, run.stderr + run.stdout)
        summary = json.loads(run.stdout)
        self.assertEqual(summary['cpu_scope'], 'bounded-layer-or-window')
        self.assertEqual(summary['cpu_dtype'], 'fp32')
        self.assertIn('check_parity', summary['next'])
        self.assertEqual(summary['parity'], 'pending')
        self.assertEqual(len(summary['todo']), 4)
        self.assertFalse(summary['runnable'])
        self.assertNotIn('case_dir', summary)
        self.assertNotIn(str(self.root), run.stdout)

    def test_named_cpu_backend_is_scoped_to_cpu_and_pinned_to_receipt(self):
        a = self.write('a', bundle('cann', 'verl'))
        b = self.write('b', bundle('cpu', 'transformers'))
        with self.assertRaisesRegex(ValueError, 'framework'):
            self.create(framework_b='PyTorch CPU', parity_a=a, parity_b=b)
        result = self.create(framework_b='Transformers (CPU)', parity_a=a, parity_b=b)
        self.assertEqual(result['recipes']['side_b'], ['rl-replay-cpu'])
        self.assertEqual(self.read('request.json')['frameworks']['side_b'], 'Transformers (CPU)')
        self.assertFalse(lookup_recipe(hardware='NVIDIA H100', task='inference', framework='PyTorch CPU')['matched'])

    def test_ambiguous_or_unrelated_receipts_cannot_be_reused(self):
        a, b = bundle('cann', 'verl'), bundle('cpu', 'transformers')
        pa, pb = self.write('a', a), self.write('b', b)
        pa.write_text('{"backend":"cuda",' + pa.read_text()[1:])
        with self.assertRaisesRegex(ValueError, 'duplicate'):
            self.create(parity_a=pa, parity_b=pb)
        del b['libraries']['torch']
        with self.assertRaisesRegex(ValueError, 'shared'):
            self.create(parity_a=self.write('a', a), parity_b=self.write('b', b))
        self.assertFalse(self.case.exists())

    def test_inference_adapters_follow_requested_sides(self):
        result = self.create(task='inference', framework='vLLM-Ascend', framework_b='Transformers',
                             mode='paired', sides=['ascend-a', 'nvidia-b'])
        self.assertEqual(result['recipes']['side_b'], ['transformers-inference-sft-all'])
        self.assertEqual(Path(result['adapters']['side_a']).name, 'vllm_capture.py')
        self.assertEqual(Path(result['adapters']['side_b']).name, 'transformers_capture.py')
        self.case = self.root / 'diffusion'
        training = self.create(task='diffusion-train', framework='Diffusers')
        self.assertEqual(training['recipes']['side_a'], ['diffusion-training-all'])
        self.assertFalse(any(training['adapters'].values()))

    def test_explicit_cpu_role_uses_plan_without_losing_request(self):
        result = self.create(framework_b='CPU reference (FP32)', host_ram_bytes=128 * 1024**3)
        self.assertEqual(result['cpu_dtype'], 'fp32')
        self.assertEqual(result['recipes']['side_b'], ['rl-replay-cpu'])
        lookup = self.read('recipe-lookup.json')['side_b']
        self.assertEqual(lookup['query']['framework'], 'CPU reference (FP32)')
        self.assertEqual(lookup['query']['resolved_backend'], result['cpu_backend'])
        self.assertEqual(self.read('request.json')['frameworks']['side_b'], 'CPU reference (FP32)')
        self.case = self.root / 'diffusion'
        result = self.create(task='diffusion', framework='Diffusers', framework_b='cpu-fp64')
        self.assertEqual(result['cpu_dtype'], 'fp64')
        self.assertEqual(result['recipes']['side_b'], ['diffusion-generation-all'])
        self.assertTrue(result['adapters']['side_b'].endswith('diffusion_capture.py'))

    def test_cpu_role_never_overrides_named_stack_or_precision(self):
        for fw in ['CPU FP32', 'PyTorch eager (CPU FP32)']:
            with self.subTest(fw=fw), self.assertRaisesRegex(ValueError, 'precision'):
                self.create(framework_b=fw, cpu_dtype='fp64')
        self.assertFalse(self.case.exists())
        result = self.create(framework_b='PyTorch eager (CPU)')
        self.assertEqual(result['recipes']['side_b'], ['rl-replay-cpu'])
        self.assertNotIn('resolved_backend', self.read('recipe-lookup.json')['side_b']['query'])
        self.case = self.root / 'custom'
        result = self.create(framework_b='custom torch CPU wrapper')
        self.assertFalse(result['recipes']['side_b'])
        self.assertIn('custom_recipe', result['next'])
        self.assertIsNone(result['adapters']['side_b'])
        self.case = self.root / 'mismatch'
        with self.assertRaisesRegex(ValueError, 'framework'):
            self.create(framework_b='custom torch CPU wrapper', parity_a=self.write('a', bundle('cann', 'verl')),
                        parity_b=self.write('b', bundle('cpu', 'torch', '2.8.0')))

    def test_no_auto_match_on_custom_native_stack_or_unplanned_cpu_role(self):
        result = self.create(framework='unknown-native', framework_b='CPU reference')
        self.assertFalse(result['recipes']['side_b'])
        self.assertFalse(lookup_recipe(hardware='CPU', framework='CPU reference', task='rl')['matched'])
        self.assertFalse(lookup_recipe(hardware='NVIDIA H100', framework='PyTorch eager CPU', task='inference')['matched'])


def evidence(side, source='online', rewards=(1, 0), valid=(1, 1), grad=0.5):
    group = dict(id='p', rewards=list(rewards), valid_actions=list(valid))
    if grad is not None and side == 'B':
        group['reward_grad_l2'] = grad
    return dict(schema_version=1, kind='rl-group-evidence', side=side, source=source, groups=[group],
                state_sha256='a' * 64, trajectory_sha256='b' * 64, action_mask_sha256='c' * 64)


class RLCoverageTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        root = Path(tmp.name)
        install_skills(Path(__file__).resolve().parents[1] / 'skills', root / 'skills')
        cls.script = root / 'skills' / 'precision-compare' / 'scripts' / 'rl_coverage.py'

    def assess(self, a, b, *fixed, expected, code):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            command = [sys.executable, '-B', str(self.script), '--sides', 'A', 'B', '--output', str(root / 'out')]
            for name, doc in zip(('side-a', 'side-b', 'fixed-a', 'fixed-b'), (a, b, *fixed)):
                (root / name).write_text(json.dumps(doc))
                command.extend(['--' + name, str(root / name)])
            proc = subprocess.run(command, cwd=root, capture_output=True, text=True)
            self.assertEqual(proc.returncode, code, proc.stdout + proc.stderr)
            if code == 2:
                self.assertEqual(json.loads(proc.stdout)['status'], 'error')
                self.assertFalse((root / 'out').exists())
                return
            report = json.loads((root / 'out').read_text())
            self.assertEqual(report['action'], expected)
            self.assertEqual(json.loads(proc.stdout)['action'], expected)
            self.assertEqual(report['covered'], code == 0)
            self.assertNotIn('verdict', report)
            return report

    def test_masked_out_reward_cannot_count_as_mixed(self):
        a, b = [evidence(s, valid=(1, 0)) for s in 'AB']
        report = self.assess(a, b, expected='replay_fixed', code=1)
        self.assertEqual(report['online']['side_b']['mixed_groups'], 0)
        self.assertEqual(report['online']['side_a']['valid_actions'], 1)
        fixed = [evidence(s, 'fixed') for s in 'AB']
        reused = self.assess(a, b, *fixed, expected='reuse_fixed', code=0)
        self.assertFalse(reused['online']['covered'])
        self.assertTrue(reused['fixed']['covered'])
        self.assertEqual(reused['fixed']['side_b']['mixed_groups'], 1)

    def test_nonzero_gradient_must_come_from_a_mixed_group_on_the_reference(self):
        a, b = evidence('A'), evidence('B', grad=None)
        a['groups'][0]['reward_grad_l2'] = 7
        for side in (a, b):
            side['groups'].append(dict(id='control', rewards=[1, 1], valid_actions=[1, 1], reward_grad_l2=12))
        self.assess(a, b, expected='replay_fixed', code=1)
        b['groups'][0]['reward_grad_l2'] = 0
        self.assess(a, b, expected='inspect_gradient', code=1)
        b['groups'][0]['reward_grad_l2'] = 0.25
        self.assess(a, b, expected='reuse_online', code=0)

    def test_exact_mismatches_and_different_state_are_never_hidden_by_replay(self):
        a, b = evidence('A'), evidence('B')
        fixed = [evidence(s, 'fixed') for s in 'AB']
        for field, value in [('action_mask_sha256', 'f' * 64), ('groups', evidence('B', valid=(1, 2))['groups']),
                             ('groups', evidence('B', rewards=(0, 1))['groups'])]:
            self.assess(a, {**b, field: value}, *fixed, expected='diagnose_exact', code=1)
        self.assess(a, {**b, 'state_sha256': 'd' * 64}, *fixed, expected='align_state', code=1)
        divergent = {**b, 'trajectory_sha256': 'd' * 64}
        self.assess(a, divergent, expected='replay_fixed', code=1)
        self.assess(a, divergent, *fixed, expected='reuse_fixed', code=0)
        for side in fixed:
            side['state_sha256'] = 'f' * 64
        self.assess(a, divergent, *fixed, expected='align_state', code=1)

    def test_incomplete_fixed_evidence_stops(self):
        a, b = [evidence(s, 'fixed', rewards=(1, 1)) for s in 'AB']
        self.assess(a, b, expected='incomplete', code=1)
        self.assess(a, {**b, 'trajectory_sha256': 'e' * 64}, expected='incomplete', code=1)

    def test_rejects_invalid_observations(self):
        a, b = evidence('A'), evidence('B')
        bad = deepcopy(b)
        bad['groups'].append(bad['groups'][0])
        for invalid in [a, bad, evidence('B', 'fixed'), evidence('B', grad=float('nan')),
                        evidence('B', grad=-1), evidence('B', rewards=(True, 0)),
                        evidence('B', valid=(-1, 0)), evidence('B', valid=(1,)),
                        {**b, 'state_sha256': 'wrong'}]:
            with self.subTest(invalid=invalid):
                self.assess(a, invalid, expected=None, code=2)
        self.assess(a, b, evidence('A', 'fixed'), expected=None, code=2)


if __name__ == '__main__':
    unittest.main()
