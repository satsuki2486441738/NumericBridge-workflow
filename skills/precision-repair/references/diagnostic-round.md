# Bounded diagnostic rounds

Keep the v1 ledger beside `diagnosis.json`. [Plan](../scripts/diagnostic_round.py) without launching work. Omit `--summary` for full settled decisions and references. [Automatic replay](offline-replay.md) includes scheduling for approved offline checks.

```sh
python scripts/diagnostic_round.py round --input diagnostic-round.json --summary
python scripts/diagnostic_round.py probe --input probe-control.json
```

## Plan, spend and resume

<round>
  <scope>Keep the original verdict. Only acceptance on the original supported workload can establish a pass. Keep hypotheses, findings, contribution decisions and audit in diagnosis_state.py.</scope>
  <budget>Count all devices and active reservations. Charge deliberate repeats within one check. Raise limits only with a new grant.</budget>
  <selection>Order cheap decisive checks before broad sweeps. For interchangeable checks, least_accelerator minimizes estimated accelerator-seconds among eligible rows, including independent work during reconciliation. Ties follow ledger order. Estimates measure neither latency nor diagnostic value.</selection>
  <reuse>Reuse a matching fingerprint only with a usable result. For an unusable prior or dependency, obtain independent evidence or change the method materially before retrying.</reuse>
</round>

### Ledger schema (v1 JSON)

| Field | Value |
|---|---|
| `schema_version` | `1` |
| `trigger` | `verdict` (`fail` or `noise_limited`) and report ref `evidence`, or the native trigger below |
| `accelerator_seconds_limit`, `check_limit` | Approved nonnegative integers |
| `prior_accelerator_seconds`, `prior_checks` | Optional charges outside `checks`, counted once |
| `selection` | `declared` by default or `least_accelerator` |
| `checks` | Ordered rows including negatives, interruptions and blockers |
| `bounded_delivery` | Optional `established`, `not_established`, `reopen_when` and nonempty `evidence` list |

For a supported native failure before acceptance, verify a separate comparable reproduction of the same fault. A log label alone is insufficient. Embed the following trigger without a verdict and pass the same object to `diagnosis_state.py init --native-failure FILE`.

```json
{"kind":"native_failure","evidence":"original/summary.json","reproduction":"repeat/summary.json"}
```

### Check fields & dependencies

Each row needs a unique `id`, `kind`, `phase`, `question`, distinct `on_match` and `on_mismatch` decisions and a lowercase SHA-256 `fingerprint` of inputs, runtime, batch, coordinates, method and factor.

- `offline` always uses CPU. For `native` and `probe` set `resource` to `cpu` for CPU work, otherwise it defaults to `accelerator`. Require integer `estimated_accelerator_seconds` of zero for CPU or at least one for accelerators.
- List earlier IDs once. `depends_on` requires usable results. `after` waits for settlement even on failure and makes the follow-up `diagnostic_only` for crash or capture debugging.

### Check states

| Phase | Rules |
|---|---|
| `planned` | Check dependencies and budget. Inspect `reused` and `deferred` before launching. |
| `running` | Attach `job_receipt`. A wrapper timeout leaves the job pending. |
| `finished` | Record `actual_accelerator_seconds`, `outcome` (`match`, `mismatch`, `inconclusive`), nonempty `evidence` and `probe_control` for probes. A crashed probe without receipts is inconclusive. |
| `blocked` | Give `blocker` (`access`, `resource_scope`, `missing_evidence`) and concrete `detail`. The scheduler identifies budget blocks. |

`settled` keeps charged results. Inconclusive results, unverified probes, diagnostic-only rows and unsatisfied dependencies set `usable_result=false`. Keep them in fault notes and out of attribution and `bounded_delivery.evidence`.

### Actions & delivery boundaries

- `run_check` proposes one eligible row. Record launch immediately.
- `reconcile_running` checks active jobs first. Only the named independent check may overlap reservations.
- `review` pauses for inspection of the named replay.
- `summarize` calls for a supported boundary or another discriminating check.
- `deliver_bounded` requires explicit evidence, limits and a restart condition with no running or eligible checks.

## Exact same-side probe control

Before attributing from hooks, archive native receipts and check a pilot with `schema_version=1` and two objects, `untapped` and `tapped`. The tool compares receipt fields. Verify raw data separately.

- Match `side` with distinct `run_id` and `evidence` per run. Preserve native batching and execution path.
- Match `workload_sha256`, `runtime_sha256`, `schedule_sha256` and `coordinates_sha256` for actual inputs, shared runtime excluding the probe, observed schedule and endpoint coordinates.
- Require equal positive `expected` and `observed` counts across all contributing ranks and identical `endpoint_sha256` over canonical bytes in coordinate order. Summary metrics cannot establish identity.

Use [untapped repeats](../../precision-compare/references/acceptance.md) for noisy paths. Unverified pilots remain diagnostic-only.
