# Stage playbook: Request, Setup, and Comparison

Load this playbook during `request`, `community_lookup`, `environment`, and `comparison`.

## Fast-path bootstrap (1 command)

Run once from the checkout root or installed Compare scripts. Reuse the request, state, recipe lookup, contracts, CPU plan and workflow template.

```sh
python -B -m tools.bootstrap_case --case-dir CASE --model MODEL --framework FW \
  --task inference --sides A,B --dtype bf16 --summary
```

- Supply hardware for opaque side IDs and `--framework-b FW` for a different B stack. Use `--task rl` for updates or `--task diffusion` for generation.
- For a CPU reference use `--mode cpu-ref --sides A`. Supply parameter count or checkpoint bytes and host RAM when known. Pin `--cpu-dtype` only if required. Respect bounded scope.
- With current parity bundles add `--parity-a FILE --parity-b FILE`. Follow `next`. Exit 1 preserves the case and mismatches in `parity.json`. Resolve them before capture. Exit 2 means input or I/O error.
- Empty recipe lists require custom collection. Complete contracts and [bind](../../precision-compare/references/automation.md#bind-and-run) each `todo` with adapter code, inputs, runtime identity and rank evidence.

## Community lookup

- Call `search_community` (`https://numericbridge.com/mcp`) with public hardware, model, library, and task (`inference`, `sft`, `rl`, `diffusion`, or `diffusion-train`) per stack. If unavailable or empty, continue without fallback.
- Record `community_lookup` in `case-state.json` and pass it to `diagnosis_state.py start --community` on diagnosis.
- Past PASS does not transfer; inspect **`known_defects`** (cross-hardware/cross-model defects and tracked `upstream_prs`) alongside `matches`/`related` to prioritize checks before bisecting from scratch. Reproducing a known defect on a new hardware pair is valuable supporting evidence.
- If contribution is allowed and local contribution MCP is available, `check_contribution_catalog` may be called early without blocking local evaluation.

## Prepare the environment

Methods: [framework adaptation](../../framework-adapt/SKILL.md), [pinned public model download and mirror fallback](../../framework-adapt/references/public-model-download.md).

- Prepare A and B sides in parallel (`workflow.py run --jobs 2 --summary`) when authorized.
- Model, workspace, and output paths, runtime, and launch commands are environment-stage outputs, not required handoff inputs. Reuse matching caches, modules, and images in an isolated case directory without editing shared environments.
- On Hugging Face connectivity failure (when public download is authorized), try `https://hf-mirror.com` (exact pinned revision) or ModelScope (verified mapped snapshot) and verify all required files against the official pinned manifest before loading.
- For `vLLM` on 910C or B200, use `tools/native_vllm.py` and bind a node-local scratch directory for compiler temp/cache and IPC (never a shared filesystem).
- **Require current parity before capture.** Reuse passing `parity.json` only for unchanged stacks and matching input digests. Otherwise refresh each changed side with `environment_receipt.py --include-source-state --parity-output SIDE.json` and the pinned checkpoint digest if available. Keep strict receipts separate. Run `python -B -m tools.check_env_parity --side-a A.json --side-b B.json --output NEW.json`. Resolve version skew, dirty sources and weight conflicts.
- Follow the [CPU plan](../../precision-compare/references/cpu-reference.md) for eager reference execution. Record backend differences and use identical weights and inputs.

## Run the comparison

Methods: [capture](../../precision-compare/SKILL.md#collect), [default batch](../../precision-compare/examples/minimal-precision-batch.md), [acceptance](../../precision-compare/references/acceptance.md), [diffusion](../../precision-compare/references/diffusion.md), [CPU reference](../../precision-compare/references/cpu-reference.md).

- Use the recommended adapter in `request.json` for supported inference. For training capture native gradients and updates.
- Run independent A/B captures concurrently (`workflow.py run --jobs 2 --output NEW.json`). Bind same-side repeats to primary reports with `--noise-for` (skip repeat capture on deterministic CPU reference).
- Pass `--sides A B`, `--dtype` as the accelerator compute dtype (`bf16`/`fp16`/`fp32`), `--profile nb-default-v1` (or `nb-diffusion-v1` for diffusion/video), `--execution-mode stock|patched|operator_policy` (`patched` requires `tested_identity.change_sha256`; `operator_policy` requires `--side-modifications` or `change_sha256`), `--exact-report`, `--tested-identity`, and `--output acceptance.json`.
- When `completion_goal` is set, freeze `request.original_contract` (`workload_sha256`, `base_sha256`, `criterion_sha256`) before formal capture and embed `tested_identity` from the unchanged baseline onward.
- For cross-host inference evidence, use the minimal exchange protocol (only top-100 ID inventories go to the peer; raw logs and full rows stay in place).
- One side alone supports standalone checks only. Stay `partial` if A/B was required. For paired results follow the [comparison routes](workflow.md#run-the-comparison). Use `--refresh capture-A-repeat` when a new noise sample is required.
