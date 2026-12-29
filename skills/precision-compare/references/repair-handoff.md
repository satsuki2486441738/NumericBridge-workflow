# Run a prepared configuration repair

Use a reviewed [v1 repair config](repair-loop.md) for **one authorized local scalar** after failed stock acceptance. From the checkout root or installed Compare `scripts/` directory run

```sh
python -B -m tools.repair_loop --config repair.json --workspace SEARCH --handoff
```

<repair_handoff>
  <input>Keep the original request, baseline, diagnosis and files immutable. Use the same private search directory and flags on resume. Follow declared budgets and client permissions.</input>
  <diagnosis>Use the selected supported config_mismatch or confirmed primary cause. With an open check, supply the finding below only after independent verification.</diagnosis>
  <trial>Reproduce the regression on stock once. Try approved values on copies. Reject failures before the full run. Reuse unaffected captures.</trial>
  <verify>Require focused pass and original acceptance on the same change under the frozen contract. Keep gap distinct from pass.</verify>
  <stop>Review outstanding hypotheses, conclude, decide and audit before delivery. No deployment, submission or case closure occurs here.</stop>
</repair_handoff>

## Record a new mismatch in the same call

If the selected hypothesis is the current check, put your **verified** finding in the trusted config. Cite nonempty files relative to the plan root, including evidence beyond the gate. Skip this field for an already recorded diagnosis.

```json
{"config_mismatch":{"finding":"Observed divisor differs from the recorded loss scale","evidence":["operands.json","settings.json"]}}
```

The search saves the updated diagnosis once as `SEARCH/finding.json`. Predictions, proposals and triage alone cannot establish the mismatch. Use [optional ranking](repair-ranking.md) only for declared effects or approved adapters.

## Recover a stale baseline

If a stage needs execution, inspect `python -B -m tools.workflow status --plan PLAN --workspace BASE --summary` in the pinned environment. Restore matching inputs and runtime when possible. Reconcile pending owners first. If a new stock comparison is authorized, preserve the old receipts and cumulative spend, rerun affected stages on a working copy and bind a fresh diagnosis to the new failed gate. Reconcile any earlier search charges before proceeding.

## Follow the compact result

| Status | Action |
|---|---|
| `needs_review` | No trial. Follow the pending check, refinement, stop or review in the source diagnosis. |
| `paused` | Repeat on the same workspace. Use `--steps N` to bound new trials. |
| `blocked`, input error | Reconcile pending work, ownership and evidence before proceeding. |
| `exhausted`, `budget_exhausted` | Keep rejections in `SEARCH/state.json`. Diagnose residuals within scope or stop at the limit. |
| `verified` | Review `SEARCH/delivery-summary.json` for the case checkpoint. It separates the failed baseline, focused receipts and exact retest. Merge with existing case and community records. |

When `recorded` is present, use a working copy of `SEARCH/diagnosis.json` for [review and audit](../../precision-repair/references/stage-decisions.md). Resolve `remaining` hypotheses against new evidence. At the diagnostic limit only the verification summary is added. Keep all generated evidence intact. Exit 0 means verified, 1 needs attention and 2 indicates invalid input or state.
