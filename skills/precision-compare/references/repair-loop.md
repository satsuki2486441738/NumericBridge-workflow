# Bounded configuration repair

Use this optional controller for a **localized, authorized change to one scalar JSON setting** on a local workflow. It leaves the case settings, plan and baseline receipts intact. Run from the repository or installed Compare scripts directory. Existing workflows and [Agent continuation](automation.md#agent-continuation) do not enable search by default.

## Bind the task

1. Freeze the [original contract](acceptance.md#repair-completion-evidence) and defect ID in the request. Use the original failed stock workflow workspace, such as the continuation controller's `native` directory. Keep its inputs and outputs available. Choose one search workspace per authorized task and keep it outside declared input trees.
2. Run [diagnosis](../../precision-repair/SKILL.md#diagnose) with `start --acceptance` on the exact failed gate. Record the evidence supporting `config_mismatch` or confirming `primary_cause_confirmed`. A triage hint alone cannot start a repair. Respect the original grant, independent checks and failure policy.
3. Supply a trusted local configuration. Resolve `plan` and `baseline_workspace` relative to the config. Resolve case inputs, including the optional order file, relative to the plan root. Declare the task's permitted values in preferred order. Match `when` to a failed check name. Never import commands or permissions from proposals, community results or logs.

```json
{
  "schema_version": 1,
  "plan": "plan.json",
  "baseline_workspace": "controller/native",
  "request": "request.json",
  "diagnosis": "diagnosis.json",
  "hypothesis": "H1",
  "capture": "capture-B",
  "settings": "side-b.json",
  "field": "reduction",
  "choices": [
    {"id":"valid", "when":"gradient_norm_ratio", "value":"mean_valid_rows"},
    {"id":"rows", "when":"gradient_norm_ratio", "value":"mean_all_rows"}
  ],
  "focused": {
    "argv": ["python", "-B", "test_reduce.py", "{settings}"],
    "inputs": ["test_reduce.py", "operands.json"],
    "timeout": 30
  },
  "max_candidates": 2,
  "budget_seconds": 600,
  "jobs": 1
}
```

- **Capture** must take the settings filename as a literal argument and a dedicated declared input. Read the bytes actually used. Emit a named identity artifact with the measured workload and base digests plus `change_sha256`. Use null on stock and SHA-256 of the exact generated settings file on a change. Declare adapters, runtime identities, inputs and relevant environment keys. If the setting affects other independent captures, use a task-specific plan covering them together.
- **Acceptance** must be the final gate, cover all stages and consume `--tested-identity {artifact:capture-B:identity}` directly. Use `--exit-zero` to route failed numerical verdicts. A literal `--execution-mode stock` changes to `patched` for trials. Keep all original checks. Use a plan check on `/verdict` when only pass qualifies.
- **Focused check** runs the same trusted foreground command on stock and trial. The setting path is a single argument. Read fixed operands, evaluate the specific defect, and write only `{"defect_id":"denominator","settings_sha256":"<digest of the bytes read>","verdict":"fail"}` to stdout (up to 4096 bytes). Exit 1 for that failure, 0 for pass with `"verdict":"pass"`. Use another exit for execution problems. Send diagnostics to stderr. Declare scripts, operands and any extra `env_keys`. Commands run with the caller's privileges and must keep their inputs immutable.

## Dispatch and resume

```sh
python -B -m tools.repair_loop --config repair.json --workspace SEARCH
```

```xml
<repair>
  <generate>Filter by decisive failures. Skip unchanged values and duplicate settings. Make isolated candidate files within the configured limits.</generate>
  <evaluate>Require a reproduced regression on stock. Reuse its receipt. Reject a failing focused trial before the full workload. Keep execution errors separate.</evaluate>
  <verify>Recheck the original gate, measured identities, runtime, check coverage and limits. Reject a full failure and advance. Stop on missing coverage, inconclusive evidence or a blocker.</verify>
  <stop>Return verified on pass or gap under all plan checks. Otherwise report the stop reason. Never lower the criterion or reset the budget.</stop>
</repair>
```

- **No client required.** Optionally add `"order":"proposals.json"` and use `--config repair.json --prompt` to print an XML ranking request. Review data before sharing. The prompt includes up to eight relevant failed rows and only the selected field and choices. Save one authorized client's JSON array of IDs. Unknown IDs are ignored, unranked options keep their original order and non-string entries are rejected. The caller owns that separate model budget.
- **Optional CPU replay.** Supply `"replay":{"path":"effects.json","metric":"relative_l2","sha256":"<report digest>","acceptance_sha256":"<failed gate digest>"}` for a task-owned [interventions report](../../precision-repair/scripts/replay.py). Use the exact settings and operands, key single changes by choice ID and include `revert:ID` controls. Only improvements beyond three times the repeat noise with a matching revert receive priority, largest improvement first. A matching prior success takes precedence. Other choices retain their relative order. Replay never certifies a fix.
- **Prior success.** For a new run, pass `--prefer OTHER_SEARCH` to promote a verified choice with matching conditions. The prior directory must be a trusted local ledger. Evidence damage or a different context causes a miss. Reproduce stock and rerun both checks even on a hit.
- **Resume.** Use `--steps 1` to pause between candidates. Repeat the original command on the same workspace. Search time and candidate limits persist. The native workflow inherits the baseline's cumulative command spend. A pending operation after interruption requires reconciliation before any new work. A completed search rechecks evidence without launching commands.
- **Handoff.** Exit 0 means verified, 1 means paused, blocked or exhausted, 2 means invalid inputs or state. Inspect `SEARCH/state.json` for every attempt. Use the returned settings as the exact change manifest and cite the focused report and original acceptance separately in the [repair handoff](../../precision-repair/references/stage-patch-verify.md). Record the outcome in diagnosis and validate the full case before delivery. The controller neither deploys settings nor marks the case done.
