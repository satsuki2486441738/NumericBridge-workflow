# Patch and verify a localized cause

For one authorized local setting [prepare a plan](../../precision-compare/references/repair-loop.md) or [run a reviewed one](../../precision-compare/references/repair-handoff.md) for both receipts and the candidate entry.

<repair>
  <candidate>On either side try the cheapest applicable known fix, setting, upgrade or patch. Reuse a comparable baseline. Change one factor at a time.</candidate>
  <execution>Recover all required outputs on the original path. Return to comparison. Distinguish recovery from first acceptance.</execution>
  <semantic>Show the same regression failing before and passing after.</semantic>
  <precision>Match operands. Check reference precision. Measure improvement and bound compliance against an analytic or FP64 result.</precision>
  <controls>Measure task effects separately. A wider gap alone cannot isolate a new regression. Use controls including reverts when available. If interactions matter, compare the combination with the sum of individual effects using existing controls.</controls>
  <coverage>Add samples for coverage or regression risk. Check runtime and memory when relevant.</coverage>
  <verify>Check the exact final change or combination independently on the original workload. Reuse unaffected captures. Record identity, paired metrics, coverage and both checks with diagnosis_state.py record.</verify>
</repair>

See [interventions](../scripts/replay.py), [measured identity](../../precision-compare/references/acceptance.md#repair-completion-evidence) and [recovery](../../precision-compare/references/comparison.md#recover-an-interrupted-stage).

## Focused-verification record

Generate and validate `focused-verification` with [focused_verify.py](../../precision-compare/scripts/focused_verify.py) `run` or `from-runs` from distinct before/after `record_run` receipts. Bind `request.defect_id` when specified, `base_sha256`, final `change_sha256` and fail/pass evidence. Cite the JSON in the checkpoint candidate's `focused_report` and `evidence`. Preserve both runs and the separate original acceptance report.

## Upstream draft precheck

Apply [upstream policy](../../numericbridge/references/stage-diagnose-repair.md#upstream-status-check-on-confirmed-library-defect) with [upstream_status.py](../../precision-compare/scripts/upstream_status.py). Target the official maintained branch. Inspect its resolved commit with [pr_draft.py](../../precision-compare/scripts/pr_draft.py) `inspect --repo CLONE --ref TARGET_COMMIT [--repository OWNER/REPO]`.

Follow the [required PR format](upstream-pr-format.md) including template, DCO, title, lint, checklists, minimal regression and single plain Markdown footer. Without a template mark `fallback_used: true` in the inbox draft with Problem / Change / Validation / Patch. Public copy uses Problem / Change / Validation with scope, non-goals, before/after table and exact command. Omit internal diff digests. Maintainers handle public filing.
