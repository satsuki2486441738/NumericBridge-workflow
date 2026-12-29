# Maintainer scripts

Python modules in `scripts/` handle collection, integration planning, public projections, statistics export, publication guardrails, skill export, and validation. CI calls these modules directly (business logic does not live in `.github/` YAML). Modules load lazily; RSI snapshots read retained receipts without importing or running the RSI engine.

Install dev dependencies: `python -m pip install -r requirements-dev.txt`.

## Common commands

```sh
python -B -m scripts --help
python -B -m scripts validate
python -B -m scripts plan-history --help
python -B -m scripts export-statistics --help
python -B -m scripts export-search --refresh --site "$SITE"
python -B -m scripts export-search --check --site "$SITE"
python -B -m scripts install --output /tmp/exported-skills
python -B -m scripts smoke-install
```

| Command | Purpose |
|---|---|
| `validate` | Validates skill frontmatter/structure and tracked Markdown links & heading anchors (for catalog validation, run `python -B -m community.records validate --site "$SITE"`). |
| `export-search` | Builds deterministic `data/search-index.json` for browser and standalone skill search (`--check` fails on missing, stale, or edited snapshots). |
| `install` | Exports self-contained skills (bundling required `tools/`) into a fresh directory. |
| `smoke-install` | Requires NumPy + Torch; exports skills and runs a CPU gradient/repair smoke test (no downloads or accelerator). |
| Additional CLI commands | `collect-differences`, `prepare-public`, `export-paper`, `rsi-snapshot`, `validate-immutability` (see module docstrings; [history-integration.md](../docs/history-integration.md) defines planning vs. publication). Note: legacy `validate-history` and `validate-differences` hardcode `community/site/` (no `--site` flag) and fail on this catalog-free checkout; use `community.records validate --site "$SITE"` instead. |
| Direct-invocation scripts | `python -B -m scripts.workflow_release` (release ZIP + SHA-256), `python -B -m scripts.site_bundle` (static site preview bundle), `python -B -m scripts.skills_release` (legacy skill release helper). |
| Public CI unit suites | Tracked `unittest` modules (`scripts/test_*.py`) plus 10 in `community/test_*.py`, run automatically by `.github/workflows/ci.yml`. |

**Execution invariants**: Paths resolve against the checkout root regardless of cwd. Network/external access happens **only** on explicit collector/refresh invocations (never during import or validation). Exporters keep no-overwrite and privacy bounds and never upgrade partial evidence to numerical acceptance.

## Evaluate workflow efficiency

At equal numerical acceptance and required coverage, a workflow revision must show lower elapsed time or lower total agent tokens against a comparable baseline (report both and tradeoffs; keep separate from the task's numerical verdict).

- Match task, agent model/settings, resources, starting evidence, and acceptance checks; evaluate cold starts and repeated tasks separately; reuse verified matching baselines.
- **Time**: Workflow start to accepted handoff (setup, tools, retries); report scheduler queue time separately.
- **Tokens**: Sum reported input + output across all agent calls (including tool outputs and retries) with provider breakdown; never double-count cached/reasoning subtotals or treat missing usage as zero.
- If neither metric improves reliably (repeat noisy runs if needed), report efficiency as unproven.

### Compare case setup

Run [benchmark_bootstrap.py](benchmark_bootstrap.py) with three clean checkouts, Python 3.12 and cached `o200k_base` from `tiktoken`.

```sh
python -B scripts/benchmark_bootstrap.py --baseline /path/to/original --previous /path/to/previous --candidate . --trials 10 --output /path/to/new.json
```

Each block rotates the revision and interface order within each synthetic case. Setup covers five cases. Four more have pre-existing environment bundles, including negative controls. Compare the candidate's full and summary outputs, then the merged check against separate commands. Report counts for normalized stdout and command text separately. Timings include process startup and file writes. They exclude receipt collection, models, workloads and Agent deliberation.

The fixture verifies common request fields, stage definitions, acceptance arguments, paired parity outcomes and the original required checks. It records the earlier run-binding and repeat-cache differences separately. Candidate training cases also check for inappropriate inference adapters and missing RL invariants. These comparisons measure preparation only.

### Reproduce the CPU microbenchmark

Use Python 3.12 with NumPy and the optional `tiktoken` dependency. Preload `o200k_base` for offline runs.
Run the same [benchmark script](benchmark_workflow.py) from each clean checkout. Keep result files outside the checkout.

```sh
python -B /path/to/benchmark_workflow.py --trials 3 --output /path/to/full.json
python -B /path/to/benchmark_workflow.py --trials 3 --agent-output --output /path/to/compact.json
```

Use the first command on both revisions. Run the second on revisions supporting compact output.
Compare `acceptance_sha256`, routes and packet digests before comparing medians.
The fixture runs real comparators and acceptance on synthetic CPU inputs. It counts CLI stdout tokens, static guide sizes and no-op client invocations. Actual model usage requires separate provider receipts.

### Reproduce controller decisions

Run [benchmark_continuation.py](benchmark_continuation.py) and its sibling workflow fixture from the same source directory against each clean checkout. Use the CPU microbenchmark dependencies above.

```sh
python -B /path/to/benchmark_continuation.py --policy default --trials 5 --output /path/to/default.json
python -B /path/to/benchmark_continuation.py --policy parallel --trials 5 --output /path/to/parallel.json
python -B /path/to/benchmark_continuation.py --policy single --trials 5 --output /path/to/single.json
```

Run only the default policy on older revisions. Parallel enables two native workers and one declared local retry in the transient fixture. Single additionally disables unchanged-action follow-ups. Compare terminal status, verified stages, verdicts and acceptance hashes first. The second-try fixture deliberately needs a follow-up. Prompt tokens count the exact controller-to-client argument. Normalized counts replace temporary case and checkout paths. Neither measures provider billing or client tool reads.

### Reproduce diagnosis decisions

Run [benchmark_diagnosis.py](benchmark_diagnosis.py) once with two clean checkouts and the cached tokenizer.

```sh
python -B scripts/benchmark_diagnosis.py --baseline /path/to/previous --candidate . --trials 6 --output /path/to/new.json
```

Each block rotates three variants. The previous revision and the new split path both use `triage → init → record → next`. The compact path uses `start → record --next`. Each receives the same synthetic reports, real acceptance results and scripted findings. Inspect the saved stdout and per-case assertions before comparing block medians. Timing covers CLI subprocesses only. Tokens count stdout with `o200k_base`. The targeted checks exercise known edge cases and controls. They do not estimate field accuracy or model usage.

### Reproduce multi-step cross-replay

Run [benchmark_replay_round.py](benchmark_replay_round.py) on POSIX with NumPy, tiktoken and cached `o200k_base`.

```sh
python -B scripts/benchmark_replay_round.py --baseline /path/to/original --previous /path/to/previous --candidate . --trials 5 --output /path/to/new.json
```

Ten deterministic CPU cases rotate five arms. The baseline, previous revision and split candidate each use one `round` per selection and one `cross` per executed check. The summary arm adds `--summary` to `round`. The automatic arm invokes [offline replay](../skills/precision-repair/references/offline-replay.md) once. Every arm stops immediately on a candidate or invalid replay. Check the identical evidence, outcomes, remaining limits and stopping points before comparing medians. The real FP32 gate checks the original endpoint and a scripted single change at the expected location where applicable. A second error must keep the endpoint failing.

Timing covers CLI processes. It excludes generating inputs, the split client's ledger updates, scoring, endpoint checks and a separate automatic resume. Count normalized commands and literal stdout separately. No model, accelerator, account usage or training throughput is measured.

### Compare replay routing

Use the same dependencies and an earlier checkout that has `replay_round.py`. Run [benchmark_replay_routing.py](benchmark_replay_routing.py) from the candidate checkout.

```sh
python -B -m scripts.benchmark_replay_routing --baseline /path/to/original --previous /path/to/previous --candidate . --trials 14 --output /path/to/new.json
```

Each block rotates seven interfaces over the ten CPU cases above. Compare the split baseline, the previous and current per-case runners, automatic routing, a small Python loop over the previous runner and the [batch command](../skills/precision-repair/references/replay-batch.md) with and without `--compact`. All three grouped arms use the same directory list. The loop shares imports to isolate process startup. Compare batch latency at the group level. Each saved report, decision, stop, budget and input digest must agree. Separate resume calls must preserve state bytes.

Count the manifest once per group in addition to stdout and normalized command text. Timing covers CLI processes with ready plans and manifests. The driver source, scoring, setup, caller-side ledger updates and external tools are excluded. The fixture reports no model usage.

### Reproduce repair decisions

Run the same [repair fixture](benchmark_repair.py) from each clean checkout root. Use Python 3.12 with NumPy, tiktoken and the cached o200k_base tokenizer. Set SCRIPT to the absolute path of the new fixture. The command below uses the current checkout's tools.

```sh
python -B -c 'import runpy,sys; runpy.run_path(sys.argv.pop(1),run_name="__main__")' "$SCRIPT" --mode serial --output /path/to/fresh.json
```

Use `serial` on the previous checkout and `batch`, `native`, `prior` and `replay` on the new checkout. Rotate modes across blocks. Serial is a scripted control using the existing focused and workflow primitives, with one decision per distinct trial. Batch returns that order once. Native uses the configured order. Prior also promotes a matching verified choice from the same block. Replay times a CPU intervention on the captured sum against a masked FP64 control, including the extra CLI. All five reuse the stock regression and filter locally before full verification. The tight-budget fixture tests whether a better order can change the outcome.

Timing covers repair after the failed comparison and diagnosis, including any scripted client processes. It excludes fixture creation, scoring and resume checks. Prompt counts measure only the generated request text. These synthetic CPU cases use real NumPy captures and the FP32 gate. Inspect per-attempt checks and identities before comparing latency. No provider, GPU or NPU is involved.

### Compare adaptive scheduling

Use the same fixture and invocation above with `--mode adaptive`. The default reduction suite computes replay effects only on dispatch and offers a prior success from the same block. Compare against `cold` without the prior on the same revision and against `replay` and `batch` on a revision with static ranking. The static and scheduled replay implementations both evaluate the captured sum against the masked FP64 mean. Check the effects within floating-point precision.

Add `--suite unscale` for five loss-scaling cases with no replay adapter. Compare `native`, `batch` and `adaptive`. The scripted client orders divisors by distance to the measured norm ratio. The policy forecasts a 21.2 s remote call. Only actual local client time is included in the CPU measurements. The fixture checks the native gate, trial caps, no-solution controls, preservation of inputs and zero-command resume. Inspect the recorded decisions and compare success before timing.

### Compare the repair handoff

Run [benchmark_handoff.py](benchmark_handoff.py) with the same dependencies and three clean checkouts. The previous version must support adaptive repair.

```sh
python -B -m scripts.benchmark_handoff --baseline /path/to/original --previous /path/to/previous --candidate . --trials 7 --output /path/to/new.json
```

Each block rotates seven interfaces over eight CPU cases. The original uses an external serial loop over its workflow and focused checks. Both this control and `informed` on the previous version get an external inverse scaling rule. Compare `previous` to `legacy` with identical flags, then `handoff` with automatic evidence preparation, `scaled` with declared scaling and `joined` with a supplied finding. The stand-in ranker runs locally. Check that both unsolved cases stay unresolved and that all methods verify the same exact changes.

Time the stock workload, diagnosis commands, repair including the original retest, external ordering and evidence assembly. Time resume separately. Exclude fixture creation, operand interpretation, writing the config, scoring and token counting. Count normalized commands and replies separately from config text and scripted ranking messages. The driver source is excluded. The results measure local process costs and text volume only.

## Migrating old script commands

Run from repository root (flags unchanged; `.github/` retains GitHub platform config only; final reports live in the [server catalog](../docs/community-storage.md); frozen provenance strings stay untouched):

| Retired `.github/` script | Current command |
|---|---|
| `validate.py` | `python -B -m scripts validate` |
| `validate_history.py` | `python -B -m community.records validate --site "$SITE"` (catalog-free checkout; legacy `scripts validate-history` hardcodes `community/site/`) |
| `validate_differences.py` | `python -B -m community.records validate --site "$SITE"` (catalog-free checkout; legacy `scripts validate-differences` hardcodes `community/site/`) |
| `validate_immutability.py` | `python -B -m scripts validate-immutability` |
| `collect_differences.py` | `python -B -m scripts collect-differences` |
| `export_paper_results.py` | `python -B -m scripts export-paper` |
| `export_statistics.py` | `python -B -m scripts export-statistics` |
| `plan_history_integration.py` | `python -B -m scripts plan-history` |
| `prepare_public_results.py` | `python -B -m scripts prepare-public` |
| `rsi_snapshot.py` | `python -B -m scripts rsi-snapshot` |
| `smoke_install.py` | `python -B -m scripts smoke-install` |

## Repository layout migration

| Former checkout entrypoint | Current entrypoint |
|---|---|
| `python -m precision_maintenance ...` | `python -m scripts ...` |
| `python -m precision_core.record_run ...` | `python -m tools.record_run ...` |
| `from precision_core.workflow import run_workflow` | `from tools.workflow import run_workflow` |
| `python -m precision_rsi ...` | Local research only (excluded from public checkout) |

Flags and formats are unchanged. Update active caller commands and re-export standalone skills; historical plans, command receipts, and version identities remain unchanged.
