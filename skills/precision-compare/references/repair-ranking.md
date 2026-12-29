# Optional repair ranking

[Repair](repair-loop.md) tries approved, changed settings once each. Ranking only reorders trials. A trusted `--prefer OTHER_SEARCH` promotes a verified choice under matching conditions. Changed context or damaged evidence misses. Always reproduce stock and rerun both checks.

## Measured gradient scaling

Declare a known effect on B/A global gradient norm ratio in trusted config. Omit when unknown.

```json
{"adaptive":{"gradient_scale":"inverse"}}
```

`inverse` predicts measured ratio × stock / trial (B divisor), `proportional` uses trial / stock (B multiplier). Require positive values, one failed global ratio, pass or gap cosine from that report and no other failed or noise-limited checks. Promote only a unique prediction inside the original interval. Otherwise, or after rejection, use remaining policy.

## Static inputs

- For external ranking add `"order":"proposals.json"` and run `--config repair.json --prompt` on a recorded diagnosis. Review the XML before authorized sharing. Save one client's JSON array of string IDs. Unknown IDs are ignored, other choices retain order. Budget this client separately.
- For [CPU replay](../../precision-repair/scripts/replay.py) add `"replay":{"path":"effects.json","metric":"relative_l2","sha256":"<report digest>","acceptance_sha256":"<failed gate digest>"}`. Use exact settings and operands, key changes by ID and include `revert:ID` controls. Prioritize improvements above three times repeat noise with matching revert, largest first, after any preferred hit.

## Adaptive scheduling

Omit static `order` and top-level `replay`. Combine any of the scale rule and these optional adapters. Review foreground programs and authorize transfers first. Omit `model` to stay local.

```json
{
  "adaptive": {
    "replay": {
      "argv": ["python", "-B", "effects.py", "{request}"],
      "inputs": ["effects.py", "operands.json"],
      "metric": "relative_l2", "estimate_seconds": 0.2, "timeout": 5
    },
    "model": {
      "argv": ["python", "-B", "rank.py", "{request}"],
      "inputs": ["rank.py"], "estimate_seconds": 12, "timeout": 40,
      "max_calls": 1, "max_prompt_bytes": 2048
    }
  }
}
```

<schedule>
  <direct>After stock reproduction try a matching prior or sole choice, then a unique scale prediction. Reconsider after rejection.</direct>
  <reserve>Reserve one trial using latest focused, capture, downstream and uncached times. Count native spend including stock separately. Parallel sums can overestimate. Hashing, scheduling and provider delays can cause overruns.</reserve>
  <rank>Prefer affordable replay then model. When all trials fit, require estimated cost below avoidable trial time. Otherwise preserve one trial. Without affordable ranking try in order.</rank>
  <limit>Request only IDs fitting after client cost. Two choices need one ID. Use max_ids of 1 for rejection feedback. Budget at least the previous client duration. On call or byte limit continue locally within budget.</limit>
</schedule>

Pass one literal `{request}` path. Declare inputs and optional `env_keys`. Log to stderr. Emit one JSON result (≤1 MiB) on stdout. Requests contain field, stock, eligible `choices`, failed checks and prior rejections.

- Replay reads JSON including `acceptance_sha256`. Return v2 interventions with `request_sha256` of exact request bytes. Apply static controls.
- Model reads XML with up to eight relevant checks. Return exactly the requested distinct eligible IDs as a JSON array. One invocation per turn. `max_prompt_bytes` covers cumulative UTF-8 inputs. The adapter owns output limits, provider accounting and extra instructions. Exclude credentials and private evidence from prompts and logs.

Review `decisions` for forecasts, reasons, selections, durations and receipts. Failed or invalid results end ranking and preserve order. Reconcile interruptions and timeouts before resuming. Rankings, calls and spend persist.
