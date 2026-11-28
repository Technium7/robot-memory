# Rollout-state collection

Unsteered frozen SmolVLA rollouts on the 42 source tasks. The eight diagnostic tasks are absent. Each replan stores the deployment one-shot and a five-step scripted expert label taken from a restored simulator state.

- Tasks collected: 42
- Episodes: 840
- Replans: 9642
- Episode success: 66.0%
- Labels high / low / invalid: 1638 / 8004 / 0
- Valid label rate: 100.0%
- First-replan recoveries: 61 / 840

The frozen compressor was trained with all 50 tasks in its data, including the diagnostic tasks, so this is a memory-held-out feasibility run rather than a strict task holdout. Easy-task queries use the same bank, which contains no easy-task memories.
