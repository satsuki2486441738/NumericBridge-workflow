# RL update and fixed replay

Use this method for an RL **update**. A recipe match identifies capture points. Verify the installed [trainer and native preflight](../rl.md#native-preflight) on the target hardware. Keep rollout-only requests on the scoring path.

| Side | Capture |
| --- | --- |
| Native trainer | Pin model, optimizer, policy version and accumulation boundary. Trace group and action IDs through filtering, packing and redistribution. Collect effective scores, rewards, advantages, objective, pre/post-clip gradients and actual parameter deltas. For an online handoff, verify the next rollout uses the new policy. |
| [CPU reference](../cpu-reference.md) | Reuse the same fixed trajectories, weights, masks and optimizer state. Use PyTorch eager with autograd and the planned reference dtype and scope. Record injected scores, rewards and advantages separately from recomputed values. Limit claims to the stages recomputed. |

Match token histories, action positions, masks, EOS/truncation, valid counts and rule rewards exactly. Preserve group boundaries. Compare action scores and [training stages](../sft.md#training-stages) only on aligned observations. Missing native update evidence stays incomplete.

For group-centered objectives, run the [paired coverage check](../rl.md#group-centered-reward-coverage). Resolve gaps with the smallest valid [fixed replay](../../examples/minimal-precision-batch.md#fixed-precision-batch). Keep its results separate from the online run.
