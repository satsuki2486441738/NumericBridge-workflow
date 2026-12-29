#!/usr/bin/env python3
"""Look up standard precision collection recipes by hardware x task x framework (stdlib).
Call: lookup_recipe(hardware, task, framework)
Input: Hardware string (e.g. 'Ascend 910C', 'NVIDIA H200', 'CPU'), task ('inference'|'sft'|'rl'), framework ('vLLM', ...).
Output: Matching recipe(s) from skills/precision-compare/references/recipes/index.json with doc paths and guards.
Requires: Standard library only.

CLI: python tools/recipe_lookup.py --hardware "CPU" --task inference --framework vLLM
"""

__all__ = ['lookup_recipe', 'lookup_pair', 'hardware_family', 'framework_key', 'cpu_stack']
import argparse
import json
from pathlib import Path
import re
import sys

_ROOT = Path(__file__).resolve().parents[1]
# The exporter bundles tools/ inside precision-compare/scripts/.
COMPARE_DIR = _ROOT.parent if (_ROOT / 'acceptance.py').is_file() else _ROOT / 'skills' / 'precision-compare'
RECIPES_DIR = COMPARE_DIR / 'references' / 'recipes'
_HW_RULES = (
    (re.compile(r'ascend|\b910[bc]\b|\bnpu\b', re.I), 'ascend'),
    (re.compile(r'nvidia|cuda|\bh[12]00\b|\bb200\b|\brtx\b|\ba100\b', re.I), 'nvidia'),
    (re.compile(r'\bcpu\b|x86_64|aarch64|arm64', re.I), 'cpu'),
    (re.compile(r'moore|\bmtt\b', re.I), 'moore'),
)


def _norm(value):
    return str(value or '').strip().lower().replace(' ', '-').replace('_', '-')


def cpu_stack(framework):
    """Separate an explicit CPU role from a named engine. Preserve unrecognized labels."""
    key = _norm(framework)
    words = [w for w in re.split(r'[-()/]+', key) if w]
    if 'cpu' not in words:
        return key, None
    names = [w for w in words if w not in ('cpu', 'eager', 'ref', 'reference', 'fp32', 'fp64', 'float32', 'float64')]
    if names == ['pytorch', 'transformers']:
        names = ['transformers']
    if names and (len(names) != 1 or names[0] not in ('torch', 'pytorch', 'transformers', 'diffusers', 'trl')):
        return key, None
    pins = {w.replace('float', 'fp') for w in words if w in ('fp32', 'fp64', 'float32', 'float64')}
    if len(pins) > 1:
        raise ValueError('conflicting CPU precision in reference stack')
    return (names[0] if names else None), next(iter(pins), None)


def framework_key(framework, family):
    if family == 'cpu':
        return cpu_stack(framework)[0] or _norm(framework)
    return _norm(framework)


def hardware_family(hardware):
    raw = str(hardware or '').strip()
    for pattern, family in _HW_RULES:
        if pattern.search(raw):
            return family
    return _norm(raw) or 'unknown'


def _load_index(recipes_dir=RECIPES_DIR):
    path = Path(recipes_dir) / 'index.json'
    return json.loads(path.read_text(encoding='utf-8'))


def _lookup(index, recipes_dir, hardware, task, framework, profile):
    if task not in ('inference', 'sft', 'rl', 'diffusion', 'diffusion-train'):
        raise ValueError('task must be inference|sft|rl|diffusion|diffusion-train')
    query_task = 'inference' if task == 'diffusion' else ('sft' if task == 'diffusion-train' else task)
    implied = {'diffusion': 'nb-diffusion-v1', 'diffusion-train': 'nb-diffusion-train-v1'}.get(task)
    if implied and profile and profile != implied:
        raise ValueError('profile conflicts with the requested diffusion task')
    profile = implied or profile
    hw_fam = hardware_family(hardware)
    fw_key = framework_key(framework, hw_fam)
    exact, fallback = [], []
    for recipe in index['recipes']:
        if query_task not in recipe['tasks'] or (profile and recipe.get('profile') != profile):
            continue
        hw_ok = hw_fam in recipe['hardware_families']
        fw_ok = any(fw_key == _norm(name) for name in recipe['frameworks'])
        if hw_ok and fw_ok:
            exact.append(recipe)
        elif not exact and len(fallback) < 3 and (hw_ok or fw_ok):
            fallback.append(recipe)

    def entry(recipe):
        return dict(recipe, doc_path=str((Path(recipes_dir) / recipe['doc']).resolve()))

    query = dict(hardware=hardware, hardware_family=hw_fam, task=task, framework=framework)
    if profile:
        query['profile'] = profile
    return dict(
        kind='recipe-lookup',
        schema_version=1,
        query=query,
        matched=bool(exact),
        recipes=[entry(r) for r in exact],
        fallback_recipes=[] if exact else [entry(r) for r in fallback],
    )


def lookup_recipe(*, hardware, task, framework, profile=None, recipes_dir=RECIPES_DIR):
    """Allow cross-profile discovery only when a caller has not selected a profile."""
    return _lookup(_load_index(recipes_dir), recipes_dir, hardware, task, framework, profile)


def lookup_pair(*, hardware, frameworks, task, profile, recipes_dir=RECIPES_DIR, reference_backend=None):
    """Resolve A and B from one index snapshot without caching mutable files across cases."""
    index = _load_index(recipes_dir)
    result = {side: _lookup(index, recipes_dir, hardware[side], task, frameworks[side], profile)
              for side in ('side_a', 'side_b')}
    # A reference role has no framework of its own. Only resolve it using a
    # supported target and an actual CPU plan. A named request always wins.
    b = result['side_b']
    if (reference_backend and b['query']['hardware_family'] == 'cpu' and result['side_a']['matched']
            and cpu_stack(frameworks['side_b'])[0] is None):
        planned = _lookup(index, recipes_dir, hardware['side_b'], task, reference_backend, profile)
        planned['query'] = dict(b['query'], resolved_backend=reference_backend)
        result['side_b'] = planned
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.partition('\n\nCLI:')[0],
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--hardware', required=True)
    parser.add_argument('--task', required=True, choices=('inference', 'sft', 'rl', 'diffusion', 'diffusion-train'))
    parser.add_argument('--framework', required=True)
    parser.add_argument('--profile', choices=('nb-default-v1', 'nb-diffusion-v1', 'nb-diffusion-train-v1'))
    parser.add_argument('--output', help='write full recipe lookup JSON to this new path and print a compact summary')
    args = parser.parse_args(argv)
    try:
        result = lookup_recipe(hardware=args.hardware, task=args.task, framework=args.framework, profile=args.profile)
        if args.output:
            with Path(args.output).open('x', encoding='utf-8') as stream:
                json.dump(result, stream, indent=2, ensure_ascii=False)
                stream.write('\n')
            ids = [r['id'] for r in result['recipes']]
            print(json.dumps(dict(matched=result['matched'], output=str(Path(args.output).resolve()),
                                  recipes=ids,
                                  avoid_cpu_port=any(r.get('avoid_cpu_port') for r in result['recipes'])),
                             ensure_ascii=False))
        else:
            print(json.dumps(result, indent=2, ensure_ascii=False))
        return 0
    except (OSError, ValueError) as exc:
        print(json.dumps(dict(status='error', reason=str(exc))))
        return 2


if __name__ == '__main__':
    sys.exit(main())
