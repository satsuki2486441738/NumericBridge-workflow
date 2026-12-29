# Optional repair ranking

Use with [bounded configuration repair](repair-loop.md). A rank only changes trial order within the approved set. Failed, unchanged and unapproved settings cannot be selected.

## Measured gradient scaling

For a confirmed single-scale issue, add one declaration to the trusted config. Declare its effect on the **B/A global gradient norm ratio**. Keep the declaration out when the law is unknown.

```json
{"adaptive":{"gradient_scale":"inverse"}}
```

- `inverse` predicts measured ratio × stock / trial, as for a divisor on B. `proportional` predicts measured ratio × trial / stock, as for a multiplier on B.
- Require positive numerical settings, one failed global norm ratio, a passing or gap cosine from that report, and no other failed or noise-limited checks. Promote only a unique prediction inside the original acceptance interval. A missing control, ambiguous result or rejected prediction leaves the remaining choices to the configured policy.
- Use `decisions` in the ledger to inspect the prediction and subsequent rejections. Even a predicted match must pass both real verifications.

## Static inputs

- **No client required.** Optionally add `"order":"proposals.json"` and use `--config repair.json --prompt` to print an XML ranking request. Review data before sharing. The prompt includes up to eight relevant failed rows and only the selected field and choices. Save one authorized client's JSON array of IDs. Unknown IDs are ignored, unranked options keep their original order and non-string entries are rejected. The caller owns that separate model budget.
- **Optional CPU replay.** Supply `"replay":{"path":"effects.json","metric":"relative_l2","sha256":"<report digest>","acceptance_sha256":"<failed gate digest>"}` for a task-owned [interventions report](../../precision-repair/scripts/replay.py). Use the exact settings and operands, key single changes by choice ID and include `revert:ID` controls. Only improvements beyond three times the repeat noise with a matching revert receive priority, largest improvement first. A matching prior success takes precedence. Other choices retain their relative order. Replay never certifies a fix.
- **Prior success.** For a new run, pass `--prefer OTHER_SEARCH` to promote a verified choice with matching conditions. The prior directory must be a trusted local ledger. Evidence damage or a different context causes a miss. Reproduce stock and rerun both checks even on a hit.

## Adaptive scheduling

To schedule ranking inside the same search, add an `adaptive` object to the trusted config. Omit static `order` and top-level `replay`. The scale declaration above can share this object with either optional adapter. Omit `model` to keep the entire search local. Supply only reviewed foreground programs and authorize any data transfer before enabling a client. The names and times below are examples.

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

1. Reproduce the defect first. Try a matching `--prefer` result or the only remaining eligible choice directly. Next, try the unique scale prediction if eligible. Reconsider the remaining choices after a rejection.
2. Estimate one full trial from the latest focused command plus the latest capture, downstream and noncached stage times. Count the native budget separately, including earlier baseline commands. Summed child times may overestimate parallel work. Hashing, scheduling and provider delays can still exceed the forecast.
3. Reserve one estimated trial. When all remaining choices fit, skip ranking if its estimate reaches the cost of all avoidable trials. When trials are scarce, allow ranking if a full trial still fits. Prefer eligible local replay. With neither adapter eligible, test in order and update the estimate after a rejection.
4. Ask for at most as many IDs as trials estimated to fit **after** paying for the client. With two choices, the first ID determines both. Optional `max_ids: 1` requests one ID at a time with rejection feedback. The next estimate uses at least the previous client duration. Stop requesting once the call or byte budget is spent. Test any remaining eligible choices locally within the original limits.

Each command receives a single literal `{request}` path. Declare scripts, data and optional `env_keys` as for the focused check. Write one JSON result to stdout (up to 1 MiB) and diagnostics to stderr.

- **Replay** reads JSON containing the field, stock value, eligible ID-to-value map `choices`, failed checks, optional previous rejections and `acceptance_sha256`. Use the corresponding operands. Return the v2 interventions object with a top-level `request_sha256` equal to the SHA-256 of the exact request file. The same effect and revert checks apply as for static replay.
- **Model** reads an XML prompt containing the field, stock value, remaining choices, up to eight relevant checks and any rejected IDs with outcomes. Return a JSON array of exactly the requested number of distinct eligible IDs. One adapter invocation represents one turn. `max_prompt_bytes` caps cumulative UTF-8 request bytes. The adapter owns output limits, provider usage accounting and any additional instructions. Keep provider credentials and private evidence out of requests and logs.

Inspect `decisions` in the search ledger for forecasts, choices, reasons, actual command times and receipt paths. A rejected or failed adapter result preserves the authorized order and ends ranking. Interrupted or timed-out calls block the search for reconciliation. Resume retains paid rankings, spent calls and elapsed search time. No proposal can change a setting outside the configured choices or replace either verification.
