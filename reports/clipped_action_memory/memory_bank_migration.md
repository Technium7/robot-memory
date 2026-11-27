# Memory bank migration

The shared cross-task bank was migrated without recollecting demonstrations. Paired rollouts on four development seeds showed that stepping an explicitly clipped expert command reproduces the raw-command rollout, including end-effector position, object position, reward, success, and episode length. The maximum absolute difference on those quantities is zero.

The migrated file is `results/clipped_action_memory/banks/shared_m50.npz`. It has 31261 windows of shape `(50, 32)`. The original bank at `results/general_task_benchmark/compressor_ema_cross_task/banks/shared_m50.npz` is unchanged.

Each row keeps:

- the existing compressed embedding `z`
- `action_chunk`, the original normalized raw expert command
- `action_chunk_raw`, a copy of that original chunk
- `action_chunk_clipped`, the same chunk after denormalizing, clipping the four command dimensions to `[-1, 1]`, and renormalizing with the original statistics
- source task, source episode, and window index

Padding dimensions beyond the four commands are copied through. Normalization statistics were not refit. The recorded mean is `[0.2547, 0.5097, -0.1269, 0.3760]` and the recorded standard deviation is `[2.0261, 2.0075, 3.3882, 0.7099]`. Mocap workspace limits are not applied. The dataset version is `clipped-command-v1`.

Future demonstration collection stores the clipped command in `actions` and the scripted command in `raw_actions`. Existing datasets are not rewritten.
