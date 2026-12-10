# Assumptions

Conservative choices for Phase 0. Each one is a reason the estimate or the seed map could have been read differently.

1. **Reproduction uses the committed jsonl.** The section 0 check does not re-roll. A later ten-step rerun (`results/diffusion_steps/pca8_e50_holdout10/sweep/`) disagrees with some published success bits. Those fresh rows are not substituted for the reference logs.

2. **Task-macro means are unweighted.** Each of the ten tasks counts equally. That is how 581/1000, 690/1000, and 670/1000 become 58.1, 69.0, and 67.0.

3. **E10+A50 "yield" is both the eval rate and the attempt count.** The table lists 67.0 and 887 attempts. The eval jsonl give 67.0. The acquisition jsonl reach the 50th success at attempt counts that sum to 887.

4. **Eval stays frozen.** `online_insertion` in `configs/pca8_default.yaml` names the acquisition writer. Frozen evals do not insert. Phase 0 does not change that.

5. **Expert E50 is one set.** Size lists `(1, 5, 10, 50)` and `(10, 50, 100)` at seed 0 produce the same E10 and E50 sets on the current `m300` order. The bank sidecar's list order is not that permutation order. Membership matches.

6. **GPU time is episode wall time.** `wall_seconds` includes the simulator. Planning-only milliseconds are not the estimate. Memory eval wall time comes from the flow-10 PCA-8 sweep because the original E50 jsonl do not store `wall_seconds`.

7. **35-task steered episodes are priced from a ratio.** No 35-task memory `wall_seconds` exist. The estimate multiplies the 35-task unsteered mean by the holdout memory/base ratio. Using the slower unsteered mean for those episodes would raise the total.

8. **Section 4 counts the plan's matrix, not a smaller one.** Nine steered conditions per seed on the ten tasks, five seeds, unsteered once, plus 35-task E50 per seed and unsteered once. Acquisition uses the measured 1,685 attempts per seed. Calibration is 60 rollouts on all 35 tasks for each of five seeds, because the 35-task arm is in section 4.

9. **Cold start is costed at the cap.** The plan caps attempts at 1,000 per task. Expected attempts without expert data are unknown, so the budget reserves the cap. A lucky run would be shorter. The schedule cannot promise that.

10. **Section 6 is a lower bound.** It adds full RtS and the stripped RtS-adapted baseline on the 35-task E50 seeds, their own expanding acquisition at the measured yield, and one A100 eval on the ten holdout tasks. It does not include the unspecified tuning grid or Route B. RtS wall time is assumed equal to PCA-8 wall time because the simulator, not the extra flow steps, dominates.

11. **B3 is out of the required total.** The seed-size sweep is marked optional in the plan. Leaving it out still leaves the total above 48 hours.

12. **Seeds stay as they are.** Four named seeds are not threaded through. Doing so would touch `_rollout`, the manifests, calibration, and every eval script. That is past the "small change" bar for this phase.
