# Follow saved cross-replays

With an approved [v1 ledger](diagnostic-round.md), use one command to reconcile jobs, select the next action and run eligible [saved checks](../examples/causal-replay.md#cross-replay-at-a-leaf-boundary). For several independent ledgers see [batch replay](replay-batch.md).

```sh
python scripts/replay_round.py --auto --input diagnostic-round.json --state progress.json
```

<offline_replay>
  <inputs>Keep immutable files. Verify comparability, prior evidence and required probes. Resolve exact mismatches first. Supply distinct self and native capture references per side.</inputs>
  <plan>Within the remaining grant, mark approved offline rows with cross_replay. Use depends_on for prerequisites. Test for a local source and trace upstream on mismatch.</plan>
  <evaluate>Only failed numerical acceptance can trigger computation. Reserve each check before execution. Continue on propagation within matched-input noise only. Reconcile running jobs first.</evaluate>
  <review>Read the named replay_report. Test local candidates with FP64 or an invariant. Investigate amplification, mixed effects, absent signal or invalid controls before proceeding.</review>
  <stop>Respect manual, native, diagnostic-only and budget stops. Record findings in diagnosis.json. Verify the original workload to change acceptance.</stop>
</offline_replay>

Add these fields to a planned offline check. Resolve evidence and specs from the ledger and arrays from the spec. Reused fingerprints require the same spec.

```json
{"cross_replay":"block3/cross.json","on_match":"Check FP64","on_mismatch":"Trace upstream"}
```

| Returned mode | New work |
|---|---|
| `summary` | None. A fresh summary routes the ledger only. Reconcile jobs or handle the proposed action manually. |
| `single` | One calculation. |
| `chain` | `added` calculations, each selected after the previous result. |

Follow `action` in all modes. A candidate records `match`, propagation records `mismatch`. Invalid, missing or mixed evidence records `inconclusive` and blocks dependents. Inspect `check_id` on review or `last_propagation` on a clean stop. `waiting` counts pending dependencies and budget stops. Use `diagnostic_round.py round` on progress for full details.

Repeat the command with the same state per plan. It verifies progress, plan and consumed files. No computation means no new file. Reconcile interrupted reservations. For changed evidence or a revised plan, preserve prior state, carry charges once, remove `replay_session` from the new ledger and update affected fingerprints.

Omit `--auto` for the original numerical-failure interface with new IDs and labels in `recorded`. For one known check outside a round use `replay.py cross` directly.
