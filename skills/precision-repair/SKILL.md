---
name: precision-repair
description: Diagnose reproducible failures of supported native paths and numerical defects; verify fixes on the original workload.
---

# Precision repair

Run scripts from this skill. Open the guide for the current phase only.

<guardrails>
  <scope>Stay within the case grant. Draft against maintained upstream branches and submit only to NumericBridge intake. Never open upstream PRs directly.</scope>
  <logs>Pipe verbose tests or training logs through python -B -m tools.summarize_log --save-raw raw.log from the repo root, or python -B ../precision-compare/scripts/tools/summarize_log.py --save-raw raw.log when installed.</logs>
  <acceptance>Verify the final change on the original workload under the frozen criterion. Keep focused checks separate.</acceptance>
</guardrails>

## Diagnose

[Localize the failure](references/stage-localize.md). Start or resume on matching evidence and follow each returned action.

```sh
python scripts/diagnosis_state.py start --state diagnosis.json --acceptance acceptance.json --report scores.json --community search.json
python scripts/diagnosis_state.py record --next --state diagnosis.json --hypothesis H1 --label LABEL --finding TEXT --evidence PATH
```

Repeat `--report` as needed. Omit unavailable options. For a reproduced native fault use `--native-failure TRIGGER.json` in place of `--acceptance`. Use `next` for full detail or existing `init` states.

For multiple checks reconcile the [round ledger](references/diagnostic-round.md). With several saved cross-replays, [advance offline](references/offline-replay.md) until a review or budget stop.

## Hand off to optimization

Write [handoff.json](../operator-optimize/references/handoff.md) under `result/optimize/<operator>/` for each localized [operator verdict](scripts/operator_verdict.py). Outside the bound, enter [operator optimization](../operator-optimize/SKILL.md). Within it, enter only if `operator_optimize.enabled`. Include any slow fix and its isolated endpoint contribution. Keep investigating residuals.

## Patch and verify

[Verify the smallest fix](references/stage-patch-verify.md) with paired `focused-verification` evidence, original-workload acceptance and upstream eligibility checks.

## Declare contribution decisions

<completion_gate>
Before delivery, conclude the diagnosis, record one decision per confirmed or blocked hypothesis, render issues.md and pass diagnosis_state.py audit --case-dir . with the state file.
</completion_gate>

Use [ownership, upstream rules and audit commands](references/stage-decisions.md).
