# Clipped-action decision

Executable commands were checked before any steering change. On four development seeds, stepping the scripted expert command and stepping that command after an explicit clip to `[-1, 1]^4` produce the same end-effector trajectory, object trajectory, reward, success, and episode length. The environment already clips XYZ inside `set_xyz_action` and limits the gripper actuator to `[-1, 1]`. Stored commands use that action-space clip. They do not use the later mocap workspace limit.

The existing bank can therefore be migrated without recollecting demonstrations. `results/clipped_action_memory/banks/shared_m50.npz` keeps the original normalized chunks and adds the denormalize-clip-renormalize chunks. The source bank is unchanged, and the normalization statistics were not refit. Of 31,261 windows, 22.0% of XYZ entries exceed the action box, 57.5% of steps contain a clipped dimension, and 68.5% of five-step prefixes contain one. No gripper entry exceeds the box. The median five-step direction change is 1.87 degrees. The 90th percentile is 25.8 degrees. Five-step nearest neighbors agree on 40.5% of cross-task queries, and top-50 overlap is 0.489. Magnitude changes the DTW neighbor much more often than it changes the direction.

## Oracle

At memory weight 1.0, with the live expert used only to choose an existing memory:

| Condition | Success | Versus raw oracle |
|---|---:|---|
| Raw DTW, raw prior | 72.9% | — |
| Clipped DTW, raw prior | 74.2% | 16 gained, 13 lost, p=0.711 |
| Raw DTW, clipped prior | 74.2% | 13 gained, 10 lost, p=0.678 |
| Clipped DTW, clipped prior | 77.1% | 20 gained, 10 lost, p=0.099 |
| Clipped L2, clipped prior | 76.2% | 22 gained, 14 lost, p=0.243 |

The fully clipped oracle has the best point estimate. The paired test against the matched raw oracle does not clear 0.05. The raw arm selects the same first memory as the published 75.0% global oracle on every development episode. Later success differs on 9 episodes because the flow sample is not identical across runs.

## Realistic selection

At memory weight 0.5, visual top-50 direction reranking remains the best condition in the matched run, at 57.9% (30 baseline failures rescued, 12 baseline successes lost, p=0.0079). Clipped direction, a clipped prior, both together, and clipped L2 all land between 55.0% and 56.7%. Each loses the paired comparison with the raw method. Peg-insert-side falls from 15/30 to 10/30 when the direction is clipped. Assembly rises by two episodes. Smoothness is effectively unchanged.

The direction feature was unlikely to move: most prefixes change angle by only a couple of degrees. DTW does change neighbors, and the privileged oracle shows a small gain from using those neighbors together with a clipped prior. The deployable score cannot make that selection.

## What was not run

The memory-weight sweep, the larger restricted oracles, and compressor retraining were not started. Clipped distances did not improve realistic success, so a new compressor supervised by those distances is not the next step. The live intention-accuracy probe was not repeated; the online reranking arms are the measurement of whether a clipped direction is a better compatibility signal.

The remaining gap is still selection. Candidate memories that the expert can use are not the memories chosen by five-step direction or L2. The next experiments are the oracle-distilled memory selector and the asymmetric compressor, with the VLA kept frozen.
