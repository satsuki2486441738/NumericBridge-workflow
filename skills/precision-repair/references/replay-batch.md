# Independent replay cases

Use [automatic replay](offline-replay.md) in one process when multiple approved plans are ready together. Each case keeps its own grant, progress and files. Split shared limits before batching. Keep dependent checks together in one ledger.

```sh
python scripts/replay_round.py --batch cases.json
```

```json
{"schema_version":1,"cases":[
  {"id":"A","input":"a/plan.json","state":"a/progress.json"},
  {"id":"B","input":"b/plan.json","state":"b/progress.json"}
]}
```

Use distinct IDs and files. Paths resolve from the manifest. The tool rejects duplicate plans and state aliases before execution. It processes cases sequentially and returns an action per ID in `cases`. Exit 2 flags an invalid manifest or a case with `status=invalid`. Check all entries because other cases can advance. Correct the affected input and resume with the same progress paths.
