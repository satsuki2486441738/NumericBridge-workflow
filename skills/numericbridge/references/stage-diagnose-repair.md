# Diagnosis, repair and operator optimization

Enter on failed acceptance, a reproduced native fault, a named defect or a localized operator.

## Diagnose a difference

[Start or resume diagnosis](../../precision-repair/SKILL.md#diagnose). Check parity and locate the first difference. Screen coarse [boundaries](../../precision-compare/references/layerwise.md) with `capture_boundaries.py` and `localize.py` before capturing selected children. For a ready [ledger](../../precision-repair/references/diagnostic-round.md), use [replay_round.py --auto](../../precision-repair/references/offline-replay.md) to reconcile jobs and budget and run approved offline checks. Plan only with `diagnostic_round.py round --summary`.

Verify probes against native controls. Only decisive valid results unlock `depends_on`. Keep hypotheses, findings and blockers in `diagnosis.json`. Follow `start`, `record --next` or `next`.

<route>
  <check>Use the cheapest decisive check for check or refine.</check>
  <recompare>Correct setup and return to comparison.</recompare>
  <repair>Verify the confirmed cause within scope. For a prepared local setting use the handoff below.</repair>
  <stop>Render issues.md distinguishing workarounds from original-path fixes. Audit before delivery.</stop>
</route>

## Upstream status check (on confirmed library defect)

Run `upstream_status.py` in a local clone on merged main, latest release and pin. Follow the [decision matrix](../../precision-repair/references/stage-decisions.md#ownership--decision-matrix). Verify any matching open PR on this hardware pair and attach evidence without duplicating it. Draft untracked defects on main. Prefer upgrade for merged fixes. Backport only to a verified active release branch with a documented upgrade blocker.

## Repair and verify

For one authorized local setting [run a prepared plan](../../precision-compare/references/repair-handoff.md). Otherwise [verify the smallest fix](../../precision-repair/references/stage-patch-verify.md). Reuse single-change evidence before combinations. Return to `comparison` on the original workload under the frozen criterion, reusing unaffected valid captures. Preserve baseline, focused and retest evidence separately. Reopen `diagnosis` on failure if an untried in-scope check could change the decision.

<delivery>
  <gate>Require pass or gap on the exact final change. Bind delivery.candidate_id, base_sha256, patch_sha256 or change_sha256, focused_report and original_workload for a completion_goal or restoration by a changed candidate. Validate against request.json.</gate>
  <restored>For acceptance_restored use patched with focused_report or operator_policy with delivery.operator_optimization validated by operator_optimization.py against operator_verdict.py. Confirmed numerical_policy decisions require --operator-verdict.</restored>
  <partial>Deliver partial if required work remains blocked after jobs settle.</partial>
</delivery>

## Operator optimization

For each localized operator compare captured operands against FP64 with `operator_verdict.py`. [Hand off](../../operator-optimize/references/handoff.md) to [optimization](../../operator-optimize/SKILL.md) outside the bound within existing resources. Within the bound enter only if `operator_optimize.enabled`. Skip a gap without a localized operator. Optional work must preserve local delivery timing and original acceptance.

Try settings, [backends](../../operator-optimize/references/backends.md), upstream versions and slow fixes before kernels. On Ascend NPU with `cannbot`, optionally delegate via `cannbot_handoff.py`. Verify candidates with `kernel_check.py` and native end-to-end tests. Use independent repeats on every required shape, FP64 scoring and paired timing on one host/session. Record native results per kept change. Package [evidence](../../precision-compare/references/community-records.md#operator-variants) with `operator_optimization.py` as `handoff_open` for missing measurements or `round_delivered` when complete.
