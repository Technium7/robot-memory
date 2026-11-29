# Rollout-state data audit

The existing unsteered collection can supply autonomous memories for the 42 source tasks. It does not contain the eight diagnostic tasks, and it does not store a separate log of environment-applied actions. A five-step memory can still be built from the saved chunk prefix, after dropping steps that the episode never executed.

Source: `results/rollout_state_retrieval/unsteered/`. Collection set `n_action_steps = 20` and saved one record at each replan. Counts match `reports/rollout_state_retrieval/dataset_collection.md`.

## What the 840 episodes contain

| Item | Present |
|---|---|
| Episode ID, task, environment seed, success | Yes, in each `episodes.jsonl` |
| Split | Yes: 672 `train`, 168 `val`, drawn from `compressor_train` |
| Overlap with `online_eval` | No. 0 of 840 |
| Terminal length | Yes: `n_steps`. Replan count is `ceil(n_steps / 20)` on all 840 episodes |
| VLM prefix | Yes: `h`, shape `(replans, 960)`, float16 |
| Compressed embedding | Yes: `z`, shape `(replans, 64)`, float16, finite on one file per task |
| Proprioception | Yes: `proprio`, 32-d |
| Action normalization | Yes: `results/rollout_state_retrieval/normalizer.json`. Mean and standard deviation match the collection runtime and the published selector statistics (max absolute error 0) |
| Chronological alignment | Implicit. Record `i` is the observation before replan `i`, at step `20i`. There is no separate timestep array |

Episode success is 554 / 840 (66.0%). Replans: 9,642.

## Action representations

The file stores four different actions. Only one of them is a candidate for autonomous memory.

| Field | What it is | Use as autonomous memory |
|---|---|---|
| `raw_env`, `clipped_env`, `raw_norm`, `clipped_norm` | Five scripted-expert steps from a restored simulator state, raw and environment-clipped | No |
| `one_shot` | First 16 steps of the deployment intention `x_1 - v(x_1, 1)` | No |
| `executed` | First 16 steps of the generated 50-step chunk, normalized policy commands | Only the prefix the environment consumed |
| Environment-clipped VLA commands | Not stored | Unavailable |

`executed` is misnamed for this purpose. The policy generated 50 steps and the environment consumed 20, while the file kept 16. Steps 16–49 of the chunk were never sent. On the last replan, some of the saved 16 can also fall after termination.

`executed_prefix_lengths` in `src/robot_memory/rollout_state.py` returns, for each replan, how many saved steps were actually sent: `min(16, 20, n_steps - 20i)`. A five-step window is kept only when that length is at least 5. Across the collection that keeps 9,515 replans and drops 127. All 554 successful episodes have at least one such window.

Those five steps are normalized policy commands, the same representation as the expert memory bank. Clipped copies of the VLA commands were not recorded, so they cannot be stored separately.

The `steered/` rollouts are a different policy and are not part of this bank. `expert_oneshot/` is scripted expert action at bank query states.

## Coverage

Each of the 42 source tasks has 20 episodes. Successes per task:

- 14 tasks have 20/20: `button-press-topdown-v3`, `button-press-topdown-wall-v3`, `button-press-v3`, `button-press-wall-v3`, `coffee-button-v3`, `door-close-v3`, `drawer-close-v3`, `faucet-close-v3`, `handle-press-side-v3`, `handle-press-v3`, `plate-slide-back-side-v3`, `plate-slide-side-v3`, `window-close-v3`, `window-open-v3`.
- 36 tasks have at least 5 successes.
- 6 tasks have fewer than 5: `basketball-v3` (4), `lever-pull-v3` (3), `handle-pull-v3` (2), `soccer-v3` (1), `handle-pull-side-v3` (0), `pick-out-of-hole-v3` (0).

The eight diagnostic tasks are absent: `stick-push-v3`, `sweep-into-v3`, `hand-insert-v3`, `pick-place-wall-v3`, `coffee-push-v3`, `assembly-v3`, `plate-slide-v3`, `peg-insert-side-v3`. No autonomous episodes were collected for them in this pass.

## Decision

The source-task files are reusable for a feasibility comparison at 1 and 5 successful episodes on the 36 tasks that reached five successes, and at 20 episodes on the 14 tasks listed above. That 14-task pool is the easy end of the benchmark, so a result there does not answer the diagnostic tasks.

Diagnostic-task collection has not been started. The next collection should be unsteered, at most 100 attempts and 20 successes per diagnostic task, on seeds that do not overlap `online_eval`. Expert demonstrations will not be substituted when a task fails to succeed.
