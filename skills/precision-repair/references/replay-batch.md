# Independent replay cases

[Route](offline-replay.md) independent plans sequentially in one process. Split shared limits first. Keep dependent checks together in one ledger.

```sh
python scripts/replay_round.py --batch cases.json --compact
```

Use directory names as case IDs when filenames match.

```json
{"schema_version":1,"directories":["a","b"],"input":"plan.json","state":"progress.json"}
```

For different paths, use explicit entries.

```json
{"schema_version":1,"cases":[{"id":"A","input":"a/plan.json","state":"a/progress.json"},{"id":"B","input":"other.json","state":"other-state.json"}]}
```

Use distinct IDs and files relative to the manifest. Duplicate plans and state aliases fail before execution. Check every ID in `cases`. Exit 2 flags an invalid manifest or `status=invalid` in a case. Other cases can advance. Resume with the same state paths.

With `--compact`, merge `budget_per_case` into each budget. These values apply separately to each case. For a review without `next`, look up `next_by_reason[reason]`. Omit the flag for self-contained rows.
