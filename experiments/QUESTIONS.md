# Questions

Phase 0 stopped because sections 4–6 are about 149 GPU-hours, above the 48-hour cap. These are the questions that would have to be answered before any later phase. None of them was resolved by writing code.

1. **Is the 48-hour cap a hard stop for the whole of sections 4–6, or only for one phase?** Section 4 alone is about 63 hours (about 51 hours if calibration is dropped and 35-task steered episodes use the faster holdout rate). There is no subset of the written matrix that fits in 48 hours without cutting seeds, tasks, or conditions.

2. **Which numeric ranges are `TUNE_SEEDS`, `EVAL_SEEDS`, and `CONFIRM_SEEDS`?** The plan names them and does not assign integers. The current eval set is whatever is already in `online_eval` (100 ids per task). Replacing it would make the new runs unpaired with the published jsonl.

3. **Should seed threading land before any multi-seed run?** It was not done here. The implicit seeds are listed in `experiments/RECON.md`. A broad patch can change the default path even when the author intends not to. The later ten-step rerun also shows that the same episode ids are not bit-stable on this GPU, so a "reproduce one prior jsonl bit for bit" test cannot gate that patch.

4. **Is calibration redrawn for 35 tasks or only the 10 held-out tasks?** The estimate uses 35, because section 4 evaluates E50 on 35 tasks and says to redraw `r_q` per task per seed.

5. **What is the RtS tuning grid, and how many `TUNE_SEEDS` episodes does each cell get?** Until that grid exists, the section 6 number is a lower bound.

6. **For the expanding RtS arm, which checkpoints are evaluated?** The estimate includes acquisition plus one A100 eval. Adding A50, or evaluating on all 35 tasks, increases the cost.

7. **Does cold start have to reserve 1,000 attempts per task?** If a lower cap is acceptable, section 5 shrinks. The plan as written reserves the cap.

8. **Are E60 and E110 required to be prefixes of the same permutation as E10 ⊂ E50 ⊂ E100?** The plan asks for both `E10 ⊂ E50 ⊂ E100` and `E10 ⊂ E60 ⊂ E110`. Those two chains can share E10 and then diverge. The current helper takes prefixes of one permutation, so E60 would contain E50 only if 60 is on the same chain as 50. That has to be specified before banks are built.
