# Stage playbook: Request, Setup, and Comparison

Load this playbook during `request`, `community_lookup`, `environment`, and `comparison`.

## Fast-path bootstrap (1 command)

Create the request, checkpoint, contract templates and plan together. Reuse `recipe-lookup.json` and any `cpu-reference-plan.json` while their inputs match.

```sh
python -B -m tools.bootstrap_case --case-dir CASE --model MODEL --framework FW \
  --task inference --sides A,B --dtype bf16
```

*(For diffusion/video pass `--task diffusion` or `--task inference --profile nb-diffusion-v1`; for single-side card-vs-CPU pass `--mode cpu-ref --sides A --cpu-dtype fp64|fp32`.)*

The plan is a template. Complete the contracts and [bind](../../precision-compare/references/automation.md#bind-and-run) the stages listed in `todo`. Declare adapter code, inputs and runtime identities. Check that each adapter emits the required manifests and rank evidence before launching.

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
- **Mandatory cross-side parity check before capture**: run `environment_receipt.py --include-source-state --parity-output parity-a.json [--checkpoint-sha256 SHA]` per side (emits both the strict receipt and the core-library parity bundle in one pass; `check_env_parity.py` also accepts `runtime_probe.py` `distributions`), then run `python -B -m tools.check_env_parity --side-a parity-a.json --side-b parity-b.json --output parity.json`. Catch library version skew (`transformers`, `peft`, `accelerate`, `torch`, etc.), dirty checkouts, or checkpoint SHA mismatches before burning accelerator time.
- **Single-side accelerator vs. CPU (`card-cpu` / `--mode cpu-ref`)**: verify the CPU plan or run `python -B -m tools.cpu_reference plan` first to choose `cpu-fp64` vs `cpu-fp32` safely within host RAM. Do **not** compile or port accelerator-only serving engines (`vLLM`, `vLLM-Ascend`, `SGLang`, `TensorRT-LLM`, `MindIE-LLM`) to CPU; run native PyTorch/Transformers/Diffusers eager CPU on identical weights and inputs and record the intentional backend difference.

## Run the comparison

Methods: [capture](../../precision-compare/SKILL.md#collect), [default batch](../../precision-compare/examples/minimal-precision-batch.md), [acceptance](../../precision-compare/references/acceptance.md), [diffusion](../../precision-compare/references/diffusion.md), [CPU reference](../../precision-compare/references/cpu-reference.md).

- Prefer standard built-in adapters (`skills/precision-compare/scripts/adapters/transformers_capture.py`, `vllm_capture.py`, `diffusion_capture.py`) when applicable rather than rewriting capture scripts from scratch.
- Run independent A/B captures concurrently (`workflow.py run --jobs 2 --output NEW.json`). Bind same-side repeats to primary reports with `--noise-for` (skip repeat capture on deterministic CPU reference).
- Pass `--sides A B`, `--dtype` as the accelerator compute dtype (`bf16`/`fp16`/`fp32`), `--profile nb-default-v1` (or `nb-diffusion-v1` for diffusion/video), `--execution-mode stock|patched|operator_policy` (`patched` requires `tested_identity.change_sha256`; `operator_policy` requires `--side-modifications` or `change_sha256`), `--exact-report`, `--tested-identity`, and `--output acceptance.json`.
- When `completion_goal` is set, freeze `request.original_contract` (`workload_sha256`, `base_sha256`, `criterion_sha256`) before formal capture and embed `tested_identity` from the unchanged baseline onward.
- For cross-host inference evidence, use the minimal exchange protocol (only top-100 ID inventories go to the peer; raw logs and full rows stay in place).
- One side alone supports standalone checks only. Stay `partial` if A/B was required. For paired results follow the [comparison routes](workflow.md#run-the-comparison). Use `--refresh capture-A-repeat` when a new noise sample is required.
