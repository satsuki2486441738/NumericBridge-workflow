"""Decide when to pay for ranking preauthorized repair choices (standard library).

Input: Trusted optional adapter limits, untried IDs and measured command times.
Output: One auditable scheduling decision. No execution or acceptance here.
Call: decide(policy, state, *, trials, seconds, focus, native, native_left)
"""
from .conditions import canonical
from .workflow import _number, _positive, _require


def _count(value):
    return type(value) is int and value > 0


def validate(policy):
    """A ranking response can never supply or change the trusted adapter."""
    _require(isinstance(policy, dict) and set(policy) <= {'model', 'replay', 'gradient_scale'},
             'invalid adaptive policy')
    for kind, adapter in policy.items():
        if kind == 'gradient_scale':
            _require(adapter in ('proportional', 'inverse'), 'invalid effect on the B/A gradient norm ratio')
            continue
        base = {'argv', 'inputs', 'env_keys', 'timeout', 'estimate_seconds'}
        fields = {'metric'} if kind == 'replay' else {'max_calls', 'max_prompt_bytes', 'max_ids'}
        _require(isinstance(adapter, dict) and set(adapter) <= base | fields, 'invalid ' + kind + ' adapter')
        argv = adapter.get('argv')
        inputs = adapter.get('inputs')
        keys = adapter.get('env_keys', [])
        _require(isinstance(argv, list) and all(isinstance(x, str) and '\0' not in x for x in argv)
                 and argv.count('{request}') == 1 and argv[0] not in ('', '{request}')
                 and all(isinstance(a, list) and all(isinstance(x, str) and x for x in a) for a in (inputs, keys))
                 and _positive(adapter.get('timeout')) and _positive(adapter.get('estimate_seconds'))
                 and adapter['estimate_seconds'] <= adapter['timeout'], 'invalid ' + kind + ' command or time limits')
        if kind == 'replay':
            _require(isinstance(adapter.get('metric'), str) and adapter['metric'].strip(), 'missing replay metric')
        else:
            _require(_count(adapter.get('max_calls')) and _count(adapter.get('max_prompt_bytes'))
                     and _count(adapter.get('max_ids', 1)), 'invalid model limits')


def gradient_hint(effect, report, stock, values):
    """Predict one trial only for a declared scaling law and an isolated global ratio failure."""
    if effect not in ('inverse', 'proportional'):
        return None
    checks = report['checks']
    ratios = [r for r in checks if r['name'] == 'gradient_norm_ratio']
    if len(ratios) != 1 or ratios[0]['result'] != 'fail':
        return None
    ratio = ratios[0]
    controls = [r for r in checks if r['name'] == 'gradient_cosine' and r.get('report') == ratio.get('report')]
    if (not isinstance(ratio.get('report'), str) or not ratio['report'].strip() or len(controls) != 1
            or any(r['result'] not in ('pass', 'gap', 'not_applicable')
                for r in (*checks, *report['exact']) if r is not ratio)):
        return None
    control = controls[0]
    bounds, observed = ratio.get('accept'), ratio.get('value')
    if (ratio.get('kind') != 'range' or not isinstance(bounds, list) or len(bounds) != 2
            or control['result'] not in ('pass', 'gap') or control.get('kind') != 'min'):
        return None
    try:
        if (not all(_positive(v) for v in (stock, observed, *values.values()))
                or not all(_number(v) for v in (*bounds, control.get('accept'), control.get('value')))
                or not 0 <= bounds[0] <= 1 <= bounds[1] or bounds[0] <= observed <= bounds[1]
                or not 0 < control['accept'] <= 1 or control['value'] < control['accept']):
            return None
        matches = []
        for name, value in values.items():
            prediction = observed * (stock / value if effect == 'inverse' else value / stock)
            if not _positive(prediction):
                return None
            if bounds[0] <= prediction <= bounds[1]:
                matches.append(dict(candidate=name, predicted_ratio=prediction))
        return matches[0] if len(matches) == 1 else None
    except OverflowError:
        return None


def decide(policy, state, *, trials, seconds, focus, native, native_left, hint=None):
    """Reserve one full verification. Estimates never certify or reject a candidate."""
    tried = len(state['attempts'])
    count = len(state['order']) - tried
    reserve = focus + native
    slots = min(count, trials)
    if reserve > 0:
        slots = int(min(slots, max(0, seconds) / reserve))
    if native > 0:
        slots = int(min(slots, max(0, native_left) / native))
    calls = [d for d in state['decisions'] if d.get('adapter') == 'model']
    prompt_bytes = sum(d['prompt_bytes'] for d in calls)
    row = dict(attempt=tried + 1, choices=count, trials_left=trials, seconds_left=seconds,
               native_left=native_left, focus_seconds=focus, native_seconds=native,
               estimated_slots=slots, model_calls_used=len(calls), prompt_bytes_used=prompt_bytes)

    def direct(reason, strategy='direct', *, reconsider=False):
        return dict(row, strategy=strategy, reason=reason, take=1, reconsider=reconsider)

    if not tried and state['preferred']:
        return direct('matched verified evidence', 'prior', reconsider=True)
    if count == 1:
        return direct('one distinct choice')
    if hint and hint['candidate'] in state['order'][tried:]:
        return dict(direct('one predicted in-range ratio', 'gradient_scale', reconsider=True), **hint)
    if not slots or seconds <= reserve:
        return direct('reserve verification time', reconsider=True)
    # If all choices fit, even a perfect ranking can avoid at most N-1
    # full trials at the observed cost. With fewer slots, protect one try.
    limit = seconds - reserve
    if slots == count:
        limit = min(limit, (count - 1) * reserve)
    row['ranking_limit'] = limit
    costly = False
    for kind in ('replay', 'model'):
        if kind not in policy:
            continue
        adapter = policy[kind]
        if kind == 'model' and len(calls) >= adapter['max_calls']:
            return direct('model call limit')
        estimate = adapter['estimate_seconds']
        if kind == 'model' and calls:
            estimate = max(estimate, calls[-1]['wall_seconds'])
        if estimate >= limit:
            costly = True
            continue
        # Paying for a decision consumes wall time but no native command budget.
        after = int(min(slots, (seconds - estimate) / reserve)) if reserve > 0 else slots
        take = count if kind == 'replay' else min(after, adapter.get('max_ids', count))
        if kind == 'model' and count == 2:
            take = 1  # The second ID is implied.
        strategy = 'replay' if kind == 'replay' else 'step' if take == 1 else 'batch'
        return dict(row, strategy=strategy, adapter=kind, take=take, estimate_seconds=estimate, slots_after_ranking=after,
                    reason='limited trials' if slots < count else 'ranking fits estimated savings')
    if costly:
        return direct('ranking estimate exceeds potential savings or time left', reconsider=True)
    return direct('no adapter configured')


def prompt(data, take):
    """Send only the eligible field, bounded failure evidence and any rejections."""
    safe = canonical(data).replace('&', r'\u0026').replace('<', r'\u003c').replace('>', r'\u003e')
    goal = 'all keys of choices'
    if take < len(data['choices']):
        goal = 'one key of choices' if take == 1 else f'exactly {take} distinct keys of choices'
    return ('<task>Rank candidate IDs for this failed check. Use only the data. No tools.</task>\n'
            '<evidence>' + safe + '</evidence>\n'
            '<output>Return ' + goal + ' in priority order as a JSON array of strings. '
            'Copy keys exactly. Omit values and prose.</output>')


def ordered_ids(reply, allowed, take):
    """Require exactly the requested distinct IDs. Complete the tail locally."""
    _require(isinstance(reply, list) and len(reply) == take
             and all(isinstance(name, str) and name in allowed for name in reply)
             and len(set(reply)) == take, 'invalid ranking')
    selected = set(reply)
    return [*reply, *(name for name in allowed if name not in selected)]
