# Durable two-side execution

Run these commands from a pinned NumericBridge checkout (or, for core tools, the installed Compare `scripts/` directory). The caller must confirm access, budget, and whether detached execution is allowed. These tools never grant access, schedule devices, install software, or submit contributions.

## Bind and run

1. **Plan the DAG** (`python -B -m tools.workflow init` or hand-authored plan).
   - Keep Side A and Side B independent until comparison.
   - Split model preparation (with hash verification), native preflight, capture, repeat, and comparison into separate resumable stages.
2. **Bind host overrides** in `bindings.json` (keyed by stage ID) with literal `argv` or `remote_profile`, declared `inputs`, `outputs`, and task-owned checks. Never mark a template runnable with unresolved commands. Validate offline:
   ```sh
   python -B -m tools.workflow bind --plan template.json --bindings bindings.json --output plan.json
   python -B -m tools.workflow status --plan plan.json --workspace PRIVATE_WORKSPACE --summary
   ```
3. **Execute** using the matching mode:
   - **Detached controller** (requires explicit background authorization; run on a persistent POSIX host, never a detached process on a queue-managed login node):
     ```sh
     python -B -m tools.workflow_controller start --plan plan.json --workspace PRIVATE_WORKSPACE --seconds 7200 --jobs 2
     ```
   - **Supervised watch**: `python -B -m tools.workflow watch --plan plan.json --workspace PRIVATE_WORKSPACE --watch-seconds 7200 --jobs 2 --output NEW.json`
   - **Single pass / read-only**: `workflow run` advances one pass; `workflow status` launches and probes nothing.

For `run`, `status` and `watch`, `--summary` returns counts, verdicts, routes and the next action. Use `--output NEW.json` to also save the full report outside inputs and run directories. Omit both flags for the original JSON interface. Inspect the full report for parallel blockers.

**Recovery rules:**
- New templates collect one independent same-side repeat per verified primary run. Unchanged resumes reuse it after hash checks. Use `--refresh capture-A-repeat` for another noise sample or `--refresh capture-A` for a new pair (substitute the actual side ID). Existing `cache: false` stages continue to execute on each run.
- Keep the plan, workspace, and controller JSON report in the case checkpoint.
- Restart the same controller with its recorded paths only if the **controller host** reboots or its process dies (a browser disconnect is not a reboot). No daemon, queue access, or unbounded retry is implied.

### Remote stage contract

Replace stage `argv`/`execution` with `remote_profile: "profiles/A-download.json"`, set `outputs: {"receipt":"remote.json"}`, and give the stage controller `timeout` enough headroom for an SSH status round trip (≥ 40 s recommended). Profiles are trusted local config, never peer-provided data.

| Profile field | Contract |
|---|---|
| Identity & paths | `schema_version: 1`, authorized `host`, absolute worker `python`, absolute private `state_dir` (one stable dir per logical stage, existing parent), absolute pinned NumericBridge `checkout`, and `worker_revision` (Git SHA for SSH). Never swap the stage root to bypass a reservation. |
| `argv` | Absolute executable + optional `{run}` placeholder. Must run in the **foreground** (never another detached launcher) and write its readiness JSON only after native work settles (e.g., all shard hashes verified → `{run}/ready.json`). |
| Bounds & checks | `timeout_seconds` bounds the native process; `readiness` matches exact JSON under `{run}` (e.g., `{"path":"ready.json","equals":{"ready":true,"verified_shards":16}}`); optional `inputs` pins remote files by SHA-256. Keep raw evidence under the worker's private root; controller receives only the receipt. |
| Retries | Optional `max_attempts` (≤ 4) + allowlisted `retry_exit_codes` apply only after a verified retryable terminal exit; downloads must reuse verified shards. Unknown outcomes, connectivity loss, unverified PIDs, or SSH exits never authorize a fresh launch or grant change. |

**Reconciliation:**
- Live/unreachable reservation → `observe_remote`; the controller reconciles it while advancing independent stages.
- Terminal receipt + passing output checks unlocks dependents.
- Unknown reservation → stop without refreshing; never edit the plan, switch workspaces, or delete receipts to bypass reconciliation.
- Legacy bare PID/launcher records predate this protocol: verify/adopt their evidence with the original adapter before creating a new remote stage.

## Agent continuation

Run `python -B -m tools.continuation --config controller.json --workspace PRIVATE_CONTROLLER --summary` from a checkout or the installed Compare scripts directory. The controller runs a bound plan under `PRIVATE_CONTROLLER/native`, rechecks evidence after each client turn and persists its budgets across restarts. Start a new controller with this minimal configuration for a bound comparison that needs no model.

```json
{
  "plan": "plan.json",
  "completion_stage": "acceptance",
  "max_calls": 0,
  "budget_seconds": 600
}
```

The plan path is relative to the config. The final stage must depend on every other stage, directly or transitively, and declare checks or an acceptance output. A standard acceptance gate accepts `pass` or `gap`. Add an explicit output check on `/verdict` if only `pass` qualifies. Completion covers the declared plan only. Apply the case delivery and repair requirements separately.

| Optional setting | Use |
| --- | --- |
| `jobs: 2` | Run independent native stages concurrently within the grant. Default 1. Model turns stay serial. |
| `retry_exit_codes: {"prepare-A":[75]}` | Only for an idempotent local command whose documented exit 75 means a transient failure. One retry reservation per named stage across restarts. No retries by default. Use the worker profile for remote retries. |
| `poll_interval_seconds: 15` | Reconcile live reservations within the remaining time budget. Default stop for observation. Unknown ownership stops even with polling. |
| `max_unchanged_calls: 1` | Skip the second attempt when the same action has no new verified prerequisite evidence. Default 2 allows a follow-up. |

For model-assisted repair, set a positive `max_calls`, ordered `agent_stages` such as `["capture-A","acceptance"]`, and literal `agent_argv` such as `["/absolute/path/to/approved-client","{prompt}"]`. The caller supplies the approved noninteractive client. Use a fresh controller only for a new task or authorized configuration change, after reconciling outstanding work.

```xml
<controller>
  <evaluate>Run ready stages, reconcile owners and check remaining budgets. Retry only a matching local failure with explicit permission.</evaluate>
  <repair>Dispatch one allowed blocker. First attempts precede follow-ups. Break ties by agent_stages order. Read action paths relative to the plan root, the client working directory.</repair>
  <verify>Run the plan again. Only verified prerequisite outputs count as evidence. Client text cannot certify success. Stop at completion, an unresolved blocker or a budget limit.</verify>
</controller>
```

For a verified nonpassing acceptance, resolve `action.acceptance_in_run` against `action.run`. Pass the resulting path to [Repair](../../precision-repair/SKILL.md#diagnose) when routed to diagnosis. The controller sends the path only. Stabilization and capture recovery stay in Compare.

Keep client arguments, working files and receipts private. The controller records the decision in `state.json` (stage, attempt, evidence digest, retry reservations and stop reason). Check the full report for simultaneous blockers. Only reuse the original config and plan bytes when resuming. The engine participates in stage identities, so an upgrade can invalidate cached work.

For one localized, authorized setting, [prepare a repair config](repair-loop.md) or [run it](repair-handoff.md) on the failed native workspace. Use the original grant. Both verification stages can run without a model.

## Native vLLM worker

`python -B -m tools.native_vllm --profile NATIVE.json` validates the isolated interpreter, run space, fixed model manifest/caches, imports, and hardware (installs and downloads nothing). Add `--execute --run-dir {run}` to launch the case's **trusted collector** in the foreground.

| Profile setting | Contract |
|---|---|
| `hardware` & devices | `910c` (`device_mode: "logic-id"`, cross-checks Chip Logic ID, chip/physical inventory, and runtime count) or `b200` (explicit `index`/`uuid`, checks ordered CUDA UUIDs against exact physical GPUs). Select `devices` from grant-approved `approved_devices`. Busy/ambiguous inventory is a blocker, never license to pick another device; host queue allocation is still required. |
| Workspace & model | Absolute `work_root` (`0700`, private), `model_candidates` under allowed cache roots, `model_files` mapping every required file to SHA-256, plus optional `min_free_bytes`, `vllm_version`, `extra_imports`. Cache misses belong to the authorized preparation stage; reverify remote resources in their own context. |
| `scratch_root` | Required resolved absolute path of an existing grant-covered node-local dir (prefer scheduler scratch; `/tmp` only if allowed; older profiles must bind it explicitly). Launcher creates a short `0700` per-run child for compiler temp/cache/IPC only (not weights/evidence/receipts), rejects unverified/shared mounts, and checks workspace and scratch free bytes/inodes separately (optional `scratch_min_free_bytes`, `scratch_min_free_inodes`; filesystem headroom does not prove user/scheduler quota). |
| `argv` | Starts with `{python}`; supports `{model}` and `{run}`. Isolated rank/visibility/temp/cache/IPC env vars are set before import probing and launch. `environment_checked` is **not** a readiness receipt; the collector must still verify backend, dtype, device binding, coverage, and capture semantics. |

## Private inference exchange

[Inference](inference.md#distribution-comparison) defines the comparison; `python -B -m tools.minimal_exchange --help` defines local wire-object operations.

- **Authority**: Authenticate the per-run grant digest and sender query digests over the already authorized channel; never treat a received file as its own authority.
- **Permitted transfers**: Peers receive only addressed top-100 token ID inventories; the authorized reviewer receives separate inventories, exact-union scores, tail mass, and preselected target scores. Move only explicitly allowed files over approved transport.
- **Stay local**: Native contracts, histories, full arrays, logs, and private IDs never leave the host.
- **Verification**: Keep multiple targets at one position in separate explicit sparse groups, verify coverage of **all** groups, and bind same-side repeat/exact checks as usual. This grant does not permit community sharing.
