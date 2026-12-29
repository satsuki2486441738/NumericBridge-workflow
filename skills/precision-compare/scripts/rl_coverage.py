#!/usr/bin/env python3
"""Route group-centered RL coverage gaps from paired capture evidence.
Call: python scripts/rl_coverage.py --side-a FILE --side-b FILE --sides A B --output NEW.json
Input: Two online or fixed rl-group-evidence files. Optional --fixed-a FILE --fixed-b FILE.
Output: A coverage decision and counts. Exit 0 covered, 1 follow-up needed, 2 invalid input.
Requires: Standard library. Side B is the numerical reference. No workload launches.

Details:
Each collector emits {schema_version:1, kind:"rl-group-evidence", side, source:"online"|"fixed",
state_sha256, trajectory_sha256, action_mask_sha256, groups:[{id, rewards:[...],
valid_actions:[...], reward_grad_l2?:number}]}. Bind state to the task, objective,
policy version, starting weights, optimizer and accumulation window. Bind trajectory
to ordered prompt/response IDs, action positions and EOS/truncation. Digest the
effective mask separately. Record each complete group in trajectory order. Include
one finite scalar reward and post-filter/action-mask count per completion (zero if
fully masked). Compute reward_grad_l2 on that prompt's reward term alone before
cross-prompt aggregation. Omit it when unmeasured. Supply the optional fixed pair
for the same starting state to fill an online coverage gap in a single call.
The report never substitutes for native execution, exact checks or acceptance.
"""

__all__ = ['decide']
import argparse
import hashlib
import json
import math
from pathlib import Path
import re

from conditions import canonical, load_json, require


def _number(value):
    return type(value) is int or (type(value) is float and math.isfinite(value))


def _summarize(doc, side):
    require(isinstance(doc, dict) and doc.get('kind') == 'rl-group-evidence'
            and type(doc.get('schema_version')) is int and doc['schema_version'] == 1
            and doc.get('side') == side and doc.get('source') in ('online', 'fixed'),
            'invalid RL evidence or side identity')
    for field in ('state_sha256', 'trajectory_sha256', 'action_mask_sha256'):
        require(isinstance(doc.get(field), str) and re.fullmatch('[0-9a-f]{64}', doc[field]), f'invalid {field}')
    require(isinstance(doc.get('groups'), list), 'expected groups')
    ids = set()
    mixed = valid = measured = nonzero = 0
    for group in doc['groups']:
        require(isinstance(group, dict) and isinstance(group.get('id'), str)
                and group['id'].strip() and group['id'] not in ids, 'group IDs must be unique')
        ids.add(group['id'])
        counts, rewards = group.get('valid_actions'), group.get('rewards')
        require(isinstance(counts, list) and isinstance(rewards, list) and len(counts) == len(rewards) > 0
                and all(type(n) is int and n >= 0 for n in counts) and all(map(_number, rewards)),
                'expected aligned counts and rewards')
        if 'reward_grad_l2' in group:
            grad = group['reward_grad_l2']
            require(_number(grad) and grad >= 0, 'invalid reward gradient norm')
        valid += sum(counts)
        if len({r for n, r in zip(counts, rewards) if n}) > 1:
            mixed += 1
            if 'reward_grad_l2' in group:
                measured += 1
                nonzero += group['reward_grad_l2'] > 0
    return dict(groups=len(ids), valid_actions=valid, mixed_groups=mixed, measured_mixed=measured,
                nonzero_mixed=nonzero, evidence_sha256=hashlib.sha256(canonical(doc).encode()).hexdigest())


def _assess(pair, sides, expected_state=None):
    a, b = pair
    left, ref = _summarize(a, sides[0]), _summarize(b, sides[1])
    source = a['source']
    require(source == b['source'] and (expected_state is None or source == 'fixed'), 'incompatible capture sources')
    missing = 'replay_fixed' if source == 'online' else 'incomplete'

    def result(action, reason):
        return dict(action=action, reason=reason, covered=action.startswith('reuse_'), side_a=left, side_b=ref)

    if a['state_sha256'] != b['state_sha256'] or (expected_state and a['state_sha256'] != expected_state):
        return result('align_state', 'state_sha256')
    if a['trajectory_sha256'] != b['trajectory_sha256']:
        return result(missing, 'unpaired_trajectories')
    if a['action_mask_sha256'] != b['action_mask_sha256']:
        return result('diagnose_exact', 'action_mask')
    for field in ('id', 'valid_actions', 'rewards'):
        if [g[field] for g in a['groups']] != [g[field] for g in b['groups']]:
            return result('diagnose_exact', field)
    if not ref['mixed_groups']:
        return result(missing, 'no_valid_mixed_group')
    if ref['nonzero_mixed']:
        return result('reuse_' + source, 'mixed_reward_gradient')
    if ref['measured_mixed'] == ref['mixed_groups']:
        return result('inspect_gradient', 'zero_reward_gradient')
    return result(missing, 'missing_reward_gradient')


def decide(pair, sides, fixed=None):
    """Use at most one matched fixed pair, only for missing online coverage."""
    require(len(sides) == 2 and all(isinstance(s, str) and s.strip() for s in sides)
            and sides[0] != sides[1], 'two distinct sides required')
    result = _assess(pair, sides)
    evidence = {pair[0]['source']: result}
    if fixed is not None:
        require('online' in evidence, 'supply a second pair only after online capture')
        if result['action'] == 'replay_fixed':
            result = evidence['fixed'] = _assess(fixed, sides, pair[0]['state_sha256'])
    return dict(kind='rl-coverage', schema_version=1, sides=list(sides), **evidence,
                action=result['action'], covered=result['covered'], reason=result['reason'])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--sides', nargs=2, required=True, metavar=('A', 'B'))
    parser.add_argument('--side-a', type=Path, required=True)
    parser.add_argument('--side-b', type=Path, required=True)
    parser.add_argument('--fixed-a', type=Path)
    parser.add_argument('--fixed-b', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        require(bool(args.fixed_a) == bool(args.fixed_b), 'supply both fixed sides')
        pair = (load_json(args.side_a), load_json(args.side_b))
        fixed = map(load_json, (args.fixed_a, args.fixed_b)) if args.fixed_a else None
        report = decide(pair, args.sides, fixed)
        with args.output.open('x', encoding='utf-8') as stream:
            json.dump(report, stream, indent=2, allow_nan=False)
            stream.write('\n')
        print(json.dumps({key: report[key] for key in ('action', 'reason', 'covered')}, separators=(',', ':')))
        return 0 if report['covered'] else 1
    except (OSError, ValueError) as exc:
        print(json.dumps(dict(status='error', reason=str(exc))))
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
