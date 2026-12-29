# Follow saved cross-replays

For multiple [cross-replay specs](../examples/causal-replay.md#cross-replay-at-a-leaf-boundary), run [replay_round.py](../scripts/replay_round.py) on a trusted [v1 ledger](diagnostic-round.md). For one check use `replay.py cross` directly.

```sh
python scripts/replay_round.py --input diagnostic-round.json --state progress.json
```

```xml
<offline_replay>
  <inputs>Use a failed numerical acceptance report with comparable captures. Verify prior evidence and any required probe pilots. Resolve exact mismatches first. Use immutable local files.</inputs>
  <plan>Set the round limit within the remaining case budget. Mark only approved offline rows with cross_replay. Test for a local-source signature, tracing upstream on mismatch. Use depends_on for prerequisites.</plan>
  <evaluate>Run in ledger order or the selected cost order. Each calculation reserves a check and consumes zero accelerator seconds. Continue only on propagation within the matched-input noise band.</evaluate>
  <review>Inspect the indicated row and its replay_report. Validate a candidate with an invariant or FP64. Resolve mixed effects, amplification, absent signal or invalid controls before proceeding.</review>
  <stop>Respect manual, native, diagnostic-only, running and budget stops. Record the finding in diagnosis.json. Only original-workload verification can change acceptance.</stop>
</offline_replay>
```

Add these fields to an offline row with its own ID, question, fingerprint, planned phase and zero estimate.

```json
{"cross_replay":"block3/cross.json","on_match":"Check FP64","on_mismatch":"Trace upstream"}
```

Resolve report and spec paths from the ledger and arrays from the spec. Use distinct self-replay and capture references for each side. Repeats with the same fingerprint must use the same spec. The tool only reads evidence and updates its own state. It never executes text from a ledger.

`recorded` lists new checks. A local candidate records `match`, propagation records `mismatch`. Either a local candidate or amplification pauses for `review`. Invalid inputs, failed self controls, absent signal and mixed effects record `inconclusive` and pause. An inconclusive row cannot unlock a dependent check.

Keep one state path per plan. Repeat the command to verify the plan, progress and consumed files before resuming. If no computation starts, no state is created. Reconcile an interrupted reservation before replanning. After review, preserve progress, start the revised ledger without `replay_session`, and carry forward finished charges exactly once. Give changed evidence a new fingerprint.
