#!/usr/bin/env python3
"""One-shot case bootstrapper: creates request.json, case-state.json, plan.json, contracts, and recipe lookup (stdlib).
Call: bootstrap_case(case_dir, model=..., framework=..., task='inference', sides=..., ...)
Input: Task, sides and optional side B stack, CPU budget, or paired parity bundles.
Output: Case files and routing JSON. Use --summary for compact stdout. Capture still requires binding.
Requires: Standard library only; no workload launches or overwrites.
Exit: 0 template created, 1 template created with parity mismatches, 2 invalid input or I/O error.

CLI:
  python tools/bootstrap_case.py --case-dir ./my-case --model Qwen/Qwen3-0.6B --framework vLLM \
    --task inference --sides ascend-910c,nvidia-h200 --dtype bf16
  python tools/bootstrap_case.py --case-dir ./h3-case --model MiniMax-H3 --framework Diffusers \
    --task inference --profile nb-diffusion-v1 --mode cpu-ref --cpu-dtype fp32 --sides ascend-910c --dtype bf16
"""

__all__ = ['bootstrap_case']
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.case_state import template as state_template, validate as validate_state
from tools.cpu_reference import plan_cpu_reference
from tools.recipe_lookup import COMPARE_DIR, cpu_stack, framework_key, hardware_family, lookup_pair
from tools.workflow import init_plan, unbound_stages

_ADAPTER_DIR = COMPARE_DIR / 'scripts' / 'adapters'


def _save_case(root, documents):
    """Check the entire write set before creating new files, including in existing workspaces."""
    folders = [root / name for name in ('inputs', 'contracts', 'environments', 'result')]
    for folder in folders:
        if folder.is_symlink() or (folder.exists() and not folder.is_dir()):
            raise FileExistsError(f'expected a case directory at {folder}')
    for name in documents:
        target = root / name
        if target.is_symlink() or target.exists():
            raise FileExistsError(f'case file already exists: {target}')
    created = []
    try:
        for folder in folders:
            folder.mkdir(parents=True, exist_ok=True)
        for name, doc in documents.items():
            target = root / name
            with target.open('x', encoding='utf-8') as stream:
                created.append(target)
                json.dump(doc, stream, indent=2, ensure_ascii=False, allow_nan=False)
                stream.write('\n')
    except BaseException:
        for path in reversed(created):
            path.unlink(missing_ok=True)
        raise


def _cpu_plan(mode, sides, cpu_dtype, hardware_b, framework_b, **kwargs):
    if mode == 'paired':
        return None
    if hardware_b and hardware_family(hardware_b) != 'cpu':
        raise ValueError('CPU reference requires CPU hardware on side B')
    pins = {s[4:] for s in sides if s in ('cpu-fp32', 'cpu-fp64')}
    ref, declared = cpu_stack(framework_b) if framework_b else (None, None)
    if declared:
        pins.add(declared)
    if mode == 'cpu-fp64':
        pins.add('fp64')
    if cpu_dtype is not None:
        pins.add(cpu_dtype)
    if len(pins) > 1:
        raise ValueError('conflicting CPU precision in mode, side ID and cpu_dtype')
    return plan_cpu_reference(requested_dtype=next(iter(pins), 'auto'), reference_framework=ref, **kwargs)


def _expected_distributions(query, cpu):
    fw = framework_key(query.get('resolved_backend', query['framework']), query['hardware_family'])
    if cpu and not cpu['same_framework_on_cpu'] and not cpu['reference_framework']:
        if cpu['backend'] == 'diffusers-eager-cpu':
            return {'diffusers'}
        if cpu['backend'].startswith('pytorch-'):
            return {'torch', 'pytorch', 'transformers'}
    return {'pytorch': {'torch', 'pytorch'}, 'vllm-ascend': {'vllm', 'vllm-ascend'}}.get(fw, {fw})


def _reuse_parity(paths, recipes, cpu):
    """Bind current parity inputs to the selected stacks without fabricating strict receipts."""
    if all(p is None for p in paths):
        return None
    if any(p is None for p in paths) or Path(paths[0]).samefile(paths[1]):
        raise ValueError('supply distinct --parity-a and --parity-b bundles together')
    from hashlib import sha256
    from tools.environment_receipt import validate_parity_bundle
    from tools.check_env_parity import check_parity, read_parity_input

    bundles, digests = [], {}
    for key, path in zip(('side_a', 'side_b'), paths):
        raw = Path(path).read_bytes()
        doc = read_parity_input(raw)
        validate_parity_bundle(doc)
        query = recipes[key]['query']
        expected = {'ascend': 'cann', 'nvidia': 'cuda', 'cpu': 'cpu'}.get(query['hardware_family'])
        if (expected and expected != doc['backend']) or (doc['backend'] == 'cpu' and expected != 'cpu'):
            raise ValueError(f'{key} parity backend conflicts with the selected hardware')
        names = _expected_distributions(query, cpu if key == 'side_b' else None)
        if doc['framework']['name'].lower().replace('_', '-') not in names:
            raise ValueError(f'{key} parity framework conflicts with the selected stack')
        digests[key] = sha256(raw).hexdigest()
        bundles.append(doc)
    if ('checkpoint_sha256' in bundles[0]) != ('checkpoint_sha256' in bundles[1]):
        raise ValueError('a checkpoint comparison requires digests from both sides')
    return dict(check_parity(*bundles), input_sha256=digests)


def _next_steps(parity, recipes, cpu):
    steps = ['community_lookup']
    if parity is None:
        steps.append('check_parity')
    elif not parity['passed']:
        return steps + ['resolve_parity']
    if not all(side['matched'] for side in recipes.values()):
        steps.append('custom_recipe')
    if cpu and cpu['scope_mode'] != 'full-model':
        steps.append('bound_cpu_scope')
    return steps + ['bind']


def _compact(result):
    fields = ('status', 'runnable', 'todo', 'recipes', 'cpu_dtype', 'cpu_backend', 'cpu_scope',
              'parity', 'intentional_diffs', 'mismatches', 'next')
    return {name: result[name] for name in fields if result[name] is not None and result[name] != []}


def _default_contracts(profile, task, sides):
    a, b = sides
    exact_required = ['checkpoint-sha256', 'nan-inf-free']
    if profile == 'nb-diffusion-v1':
        exact_required += ['noise-sha256', 'timestep-schedule']
    elif profile == 'nb-diffusion-train-v1':
        exact_required += ['noise-sha256', 'timestep-schedule', 'batch-sample-ids']
    else:
        exact_required += ['token-ids', 'attention-mask']
        if task == 'rl':
            exact_required += ['action-positions', 'action-mask', 'eos-truncation', 'valid-action-count', 'rewards']
    contracts = {
        'exact-checks.json': dict(
            schema_version=1,
            sides=dict(side_a=a, side_b=b),
            required_checks=exact_required,
        ),
    }
    if profile == 'nb-diffusion-v1':
        contracts['diffusion-step.json'] = dict(schema_version=1, stage='diffusion-step', sides=dict(side_a=a, side_b=b))
        contracts['diffusion-latent.json'] = dict(schema_version=1, stage='diffusion-latent', sides=dict(side_a=a, side_b=b))
    elif profile == 'nb-diffusion-train-v1':
        contracts['diffusion-step.json'] = dict(schema_version=1, stage='diffusion-step', sides=dict(side_a=a, side_b=b))
        contracts['gradients.json'] = dict(schema_version=1, stage='gradients', sides=dict(side_a=a, side_b=b))
        contracts['updates.json'] = dict(schema_version=1, stage='updates', sides=dict(side_a=a, side_b=b))
    else:
        contracts['scores.json'] = dict(schema_version=1, sides=dict(side_a=a, side_b=b))
        if task == 'inference':
            contracts['distributions.json'] = dict(schema_version=1, sides=dict(side_a=a, side_b=b))
        else:
            contracts['gradients.json'] = dict(schema_version=1, stage='gradients', sides=dict(side_a=a, side_b=b))
    return contracts


def _adapter_hint(framework, profile, is_cpu_ref=False):
    if profile == 'nb-diffusion-v1':
        return str(_ADAPTER_DIR / 'diffusion_capture.py')
    fw = str(framework or '').strip().lower()
    if not is_cpu_ref and fw in ('vllm', 'vllm-ascend', 'vllm_ascend'):
        return str(_ADAPTER_DIR / 'vllm_capture.py')
    if is_cpu_ref or fw in ('transformers', 'pytorch', 'torch', 'peft', 'accelerate'):
        return str(_ADAPTER_DIR / 'transformers_capture.py')
    return None


def bootstrap_case(case_dir, *, model, framework, task='inference', sides,
                   dtype='bf16', mode='paired', profile='nb-default-v1',
                   cpu_dtype=None, hardware_a=None, hardware_b=None, framework_b=None,
                   parity_a=None, parity_b=None,
                   model_source=None, limits=None, custom_requirements=None,
                   param_count=None, checkpoint_bytes=None, host_ram_bytes=None):
    """Initialize a complete case workspace in one command."""
    recipe_task = task
    if task == 'diffusion':
        task, profile = 'inference', 'nb-diffusion-v1'
    elif task == 'diffusion-train':
        task, profile = 'sft', 'nb-diffusion-train-v1'
    elif profile == 'nb-diffusion-v1' and task == 'inference':
        recipe_task = 'diffusion'
    elif profile == 'nb-diffusion-train-v1' and task == 'sft':
        recipe_task = 'diffusion-train'
    root = Path(case_dir).resolve()
    sides = list(sides)
    frameworks = dict(side_a=framework, side_b=framework_b if framework_b is not None else framework)
    if any(not isinstance(fw, str) or not fw.strip() for fw in frameworks.values()):
        raise ValueError('both frameworks must be non-empty')
    cpu_plan = _cpu_plan(mode, sides, cpu_dtype, hardware_b, framework_b, framework=framework,
                         task=task, profile=profile, param_count=param_count,
                         checkpoint_bytes=checkpoint_bytes, host_ram_bytes=host_ram_bytes)
    plan = init_plan(task, sides, dtype=dtype, mode=mode, profile=profile,
                     cpu_dtype=cpu_plan['cpu_dtype'] if cpu_plan else 'fp64')
    resolved_sides = plan['workload']['sides']
    a, b = resolved_sides
    hardware = dict(side_a=hardware_a or a, side_b=hardware_b or ('CPU' if cpu_plan else b))
    if cpu_plan and hardware_family(hardware['side_a']) == 'cpu':
        raise ValueError('CPU reference requires an accelerator target')
    recipes = lookup_pair(hardware=hardware, frameworks=frameworks, task=recipe_task, profile=profile,
                          reference_backend=cpu_plan['backend'] if cpu_plan else None)
    parity = _reuse_parity((parity_a, parity_b), recipes, cpu_plan)
    steps = _next_steps(parity, recipes, cpu_plan)
    now = datetime.now(timezone.utc).isoformat()
    request_doc = dict(
        schema_version=1,
        created_at=now,
        model=model,
        framework=framework,
        frameworks=frameworks,
        task=task,
        mode=mode,
        profile=profile,
        dtype=dtype,
        sides=resolved_sides,
        hardware=hardware,
        model_source=model_source,
        limits=limits or 'No additional constraints',
        custom_requirements=custom_requirements,
        failure_policy='diagnose',
        completion_goal='restore_original_acceptance',
        recommended_adapters={
            side: _adapter_hint(fw, profile, recipes[side]['query']['hardware_family'] == 'cpu')
            if task == 'inference' and recipes[side]['matched'] else None
            for side, fw in frameworks.items()
        },
    )
    actions = {
        'community_lookup': 'Check community',
        'check_parity': 'verify environment parity',
        'resolve_parity': 'resolve mismatches in parity.json and recheck before capture',
        'custom_recipe': 'supply a custom collection method for unmatched sides',
        'bound_cpu_scope': 'record a bounded CPU reference scope',
        'bind': 'complete contracts and bind plan.json with case adapters',
    }
    state = state_template()
    state.update(
        stage='community_lookup',
        next_action=', '.join(actions[key] for key in steps) + '.',
        failure_policy='diagnose',
        completion_goal='restore_original_acceptance',
        stage_telemetry=dict(stages=[dict(stage='request', entered_at=now, exited_at=now, attempts=1, command_wall_seconds=0.0)]),
    )
    check = validate_state(state, request=request_doc, case_dir=root)
    if check['status'] != 'ok':
        raise ValueError('bootstrapped case-state failed validation: ' + '; '.join(check['problems']))
    documents = {'request.json': request_doc, 'recipe-lookup.json': recipes, 'plan.json': plan}
    if cpu_plan:
        documents['cpu-reference-plan.json'] = cpu_plan
    if parity:
        documents['parity.json'] = parity
    for name, doc in _default_contracts(profile, task, resolved_sides).items():
        documents['contracts/' + name] = doc
    for side in resolved_sides:
        documents[f'environments/{side}.json'] = dict(env={}, path_prepend=[], argv_prefix=[])
    documents['case-state.json'] = state
    _save_case(root, documents)

    todo = unbound_stages(plan)
    return dict(
        status='bootstrapped', runnable=not todo and 'bind' in steps, todo=todo,
        case_dir=str(root),
        sides=resolved_sides,
        profile=profile,
        mode=mode,
        recipes={side: [r['id'] for r in lookup['recipes']] for side, lookup in recipes.items()},
        cpu_dtype=cpu_plan['cpu_dtype'] if cpu_plan else None,
        cpu_backend=cpu_plan['backend'] if cpu_plan else None,
        cpu_scope=cpu_plan['scope_mode'] if cpu_plan else None,
        adapters=request_doc['recommended_adapters'],
        parity=parity['status'] if parity else 'pending',
        mismatches=[m['library'] for m in parity['mismatches']] if parity else [],
        intentional_diffs=[m['library'] for m in parity['intentional_diffs']] if parity else [],
        next=steps,
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.partition('\nCLI:')[0],
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--case-dir', required=True)
    parser.add_argument('--model', required=True)
    parser.add_argument('--framework', required=True)
    parser.add_argument('--task', default='inference', choices=('inference', 'sft', 'rl', 'diffusion', 'diffusion-train'))
    parser.add_argument('--sides', required=True, help='A,B for paired or A for cpu-ref/cpu-fp64')
    parser.add_argument('--dtype', default='bf16', choices=('bf16', 'fp16', 'fp32'))
    parser.add_argument('--mode', default='paired', choices=('paired', 'cpu-fp64', 'cpu-ref'))
    parser.add_argument('--profile', default='nb-default-v1', choices=('nb-default-v1', 'nb-diffusion-v1', 'nb-diffusion-train-v1'))
    parser.add_argument('--cpu-dtype', choices=('fp64', 'fp32'), help='pin CPU dtype, otherwise plan from size/RAM')
    parser.add_argument('--framework-b', help='side B stack if different from --framework')
    parser.add_argument('--parity-a', type=Path, help='current side A --include-source-state --parity-output bundle')
    parser.add_argument('--parity-b', type=Path, help='corresponding side B bundle')
    parser.add_argument('--summary', action='store_true', help='compact routing result, full files remain in CASE')
    parser.add_argument('--hardware-a')
    parser.add_argument('--hardware-b')
    parser.add_argument('--model-source')
    parser.add_argument('--limits')
    parser.add_argument('--custom-requirements')
    parser.add_argument('--param-count', type=int)
    parser.add_argument('--checkpoint-bytes', type=int)
    parser.add_argument('--host-ram-bytes', type=int)
    args = parser.parse_args(argv)
    try:
        options = vars(args).copy()
        compact = options.pop('summary')
        options['sides'] = [s.strip() for s in args.sides.split(',') if s.strip()]
        result = bootstrap_case(**options)
        print(json.dumps(_compact(result) if compact else result, separators=(',', ':'), ensure_ascii=False))
        return 1 if result['parity'] == 'mismatch' else 0
    except (OSError, ValueError) as exc:
        print(json.dumps(dict(status='error', reason=str(exc))))
        return 2


if __name__ == '__main__':
    sys.exit(main())
