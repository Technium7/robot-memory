# Project plan: memory-augmented SmolVLA

Status as of 2026-11-02. This tracks the remaining work against `writeups/proposal.tex`. Steering and `H_i` work so far covers one task, `push-wall-v3`.

## Where things stand

| Proposal part | Status |
|---|---|
| Frozen SmolVLA baseline | Done and reproduced on `push-wall-v3`. All 50 tasks screened at 10 episodes each |
| Flow steering and `s_flow` schedules | Done in `src/robot_memory/flow_steering.py` |
| Oracle steering (expert actions as the prior) | Done on 2 scenes, and reproduced |
| Extracting `H_i` | Done for `suffix_out` and the VLM prefix output |
| β from cosine similarity | Not started. Fixed at 1 |
| Memory dataset `M` | 198 demos across 4 proposed tasks, kept locally in `data/hidden_states/` |
| DTW and compressor `E_φ` (plan 1-2) | Tested on expert-state queries and in a pilot on policy rollouts |
| Geometric alignment and `G_ψ` (plan 3) | Not started |
| Retrieved chunks improving success (plan 4) | Pilot done on 4 tasks. No gain over unsteered yet |
| Novel or long-horizon tasks (plan 5) | Not started |
| Ablations (plan 6) | Not started |

## Remaining work, in order

### 1. Fix the evaluation setup

- Done: `scripts/run_task_survey.py` screened all 50 tasks at 5 scenes x 2 noise seeds (295/500 successes, 76 minutes). It found 6 tasks too hard, 28 mid-range, and 16 too easy, and all 28 mid-range tasks passed the expert and scene checks. `push-wall-v3` scored 9/10, so it leaves little room to improve.
- Done: a follow-up at 20 scenes x 3 noise seeds on 10 tasks, in `results/kiran_wsl/task_survey_stage2/`. Success ranged from 25% to 60%.
- Proposed final tasks: `stick-push-v3` (58%) and `hand-insert-v3` (50%), where outcomes mostly depend on noise; `drawer-open-v3` (57%), where they mostly depend on the scene; and `shelf-place-v3` (28%), which has the most room to improve.
- Done: `paired_comparison` in `src/robot_memory/survey.py` compares steered and unsteered runs on matching scene and noise seeds. Not used on real runs yet.
- To check: `reach-v3` scored 1/10 despite high rewards, and 3 of its failures reached a max reward of at least 9.

### 2. Finish `H_i` extraction

`scripts/extract_hidden_states.py` saves `suffix_out` at t = 1.0 and t = 0.1, plus the pooled VLM prefix output, so the compressor can compare them without regenerating the dataset.

- The proposal doesn't say which hidden state `H_i` is, so the team should choose based on results from step 4.

Only t = 1.0 is available before steering starts, so queries must use it. Memory and query should use the same t.

### 3. Build the memory dataset

- Roll out scripted experts on the chosen tasks and save `(H_i, A_i, task, seed, step)` to `data/hidden_states/`. Use scene seeds 2000-2049. Survey seeds 1000-1019 were used to choose the tasks, so report final steering results on fresh seeds, such as 3000 onward.
- Keep `A_i` as raw 4-D environment actions.
- Hold out seeds for testing, so a scene can't retrieve its own demo.

### 4. Train the compressor (plan 1-2)

Code is in `src/robot_memory/compressor.py` and `scripts/train_compressor.py`. It uses DTW or Euclidean distance (`--distance`), `w_ij`, and a small MLP with the proposal's loss. `H_i` is mean-pooled over its 50 positions.

First results, as mean within-task DTW to the retrieved chunk on held-out scenes, using expert-state queries and one training seed:

| Method | Mean DTW |
|---|---|
| Random memory from the same task | 1.276 |
| Raw prefix output / raw `suffix_out` at t = 1.0 | 0.107 / 0.098 |
| Compressor, prefix, DTW, `τ_A` = 0.1 | 0.079 |
| Compressor, `suffix_out` at t = 1.0, DTW, `τ_A` = 0.3 | 0.081 |
| Best possible match | 0.033 |

- A median-based `τ_A` left the loss almost flat. Smaller values fixed this, and the default is now 0.1.
- The gain comes mostly from `shelf-place-v3` and `hand-insert-v3`. On `drawer-open-v3` and `stick-push-v3`, raw features are already about as good.
- `τ_A` was chosen on the same held-out scenes it is scored on, so these numbers are slightly optimistic.
- Raw and compressor chose the same memory on only 71 of 500 aligned plans in the retrieval pilot, yet success barely changed.
- Still to do: repeat with several training seeds and separate tuning scenes, and score queries from real SmolVLA rollouts.

### 5. Connect retrieval to steering (plan 4)

Done: `RetrievalSteerer` in `src/robot_memory/retrieval_steering.py` and `scripts/run_retrieval_steering.py`. Pilot with no transforms, γ = t, β = 1, 50-step replanning, on scene seeds 3000-3009 x 2 noise seeds, excluding the 2 `shelf-place-v3` scenes where the expert failed (3001 and 3004), in `reports/kiran_wsl/retrieval_steering_summary.json`:

| Condition | stick-push /20 | hand-insert /20 | drawer-open /20 | shelf-place /16 | Total /76 |
|---|---|---|---|---|---|
| Unsteered | 10 | 8 | 13 | 6 | 37 |
| Raw prefix retrieval | 9 | 10 | 14 | 3 | 36 |
| Compressor retrieval | 9 | 9 | 14 | 3 | 35 |
| Random memory, same task | 0 | 3 | 2 | 0 | 5 |
| Same-scene expert demo | 10 | 11 | 14 | 6 | 41 |

- The compressor did not beat raw features on success: only 1 of 76 paired episodes differed (raw won it). This is too few to rule out a small effect.
- Neither retrieval method beat unsteered (raw 5 gained, 6 lost; compressor 4 gained, 6 lost). Both beat random by a wide margin, so a badly chosen memory is very harmful and retrieval avoids that.
- The same-scene demo gained 5 and lost 1 (p = 0.22), so even the upper limit is small at these settings. This may be specific to γ = t or to these tasks.
- Noise seeds on a scene are not independent, so the p-values are optimistic. These seeds have now been looked at, so use new ones for final results.

Still to do:

- Make the replanning interval a setting, and compare 50 and 20 steps.
- Try `β = max(0, cos)` and other schedules on tuning seeds. Find out why the same-scene demo adds so little.
- Add the remaining controls: a memory from the wrong task, and open-loop replay of the retrieved chunk.
- Fix schedules and settings on tuning seeds before running the fresh test seeds, and don't choose test episodes because they failed.

#### Compressor comparison on `push-wall-v3`

`scripts/compare_compressors.py` compared our compressor with the Last-KV compressor from `feature/kv-memory-compressor`, whose modules are copied here unchanged. It used the same 50 memory demos, 200 training demos, γ = t², β = 1, and 100 new scenes (seeds 60300-60399) with one noise seed each. Results are in `reports/kiran_wsl/compressor_compare/`.

| Condition | Success /100 | Gained / lost against unsteered |
|---|---:|---:|
| Unsteered | 80 | |
| Raw prefix | 86 | 7 / 1 |
| Raw last-layer KV | 86 | 7 / 1 |
| Our compressor (prefix) | 86 | 7 / 1 |
| Last-KV compressor | 85 | 7 / 2 |
| Last-KV recipe on prefix | 83 | 6 / 3 |
| Random memory | 20 | 2 / 62 |
| Same-scene expert demo | 87 | 8 / 1 |

- Compressors did not beat raw features: our compressor matched raw prefix on all 100 scenes, and Last-KV differed from raw KV on 1. Use raw features unless a compressor shows a gain elsewhere.
- Retrieval tends to help on this task, but not conclusively (7 gained, 1 lost, p = 0.07 before correcting for the 13 comparisons).
- At γ = t², retrieval is already within 1-2 successes of the same-scene demo, so a better retriever has little left to gain at this schedule.
- Offline DTW did not predict success. Each recipe won on its own metric, and online results were the same.
- One compressor training seed and one task. Some successes have a low max reward (4 of 80 unsteered, 7 of 85 Last-KV), so the success flag needs checking.

### 6. Add geometric alignment (plan 3)

- Search a coarse grid of `s` and `θ` for labels, then train `G_ψ`.
- Transform only the xyz deltas, never the gripper, and do it before normalizing and padding.
- Confirm the action axes match the table frame.

### 7. Test novel tasks (plan 5)

- Hold out tasks from memory and use few-shot demos.
- Check the model card for SmolVLA's training tasks, because the downloaded checkpoint has no `train_config.json`. If it trained on all 50, none is truly novel, so LIBERO or a modified task may be needed.

### 8. Run ablations and write up (plan 6)

- Compare no transform, scaling, and rotation plus scaling across several seeds.
- "Learned confidence" has no definition yet. Define it or drop it.

## Open risks

- **Expert versus policy states:** memories come from expert states, but queries come from the policy's states, which drift when it's failing. Test retrieval on real policy rollouts too.
- **No batching in steering:** `OracleActionSteerer` holds one prior and one cursor, so parallel environments would all share them.
- **Weak steering evidence:** the result that γ = t², t and √t work with another scene's demo while γ = 1 fails comes from one scene. Don't lock in a schedule yet.
- **Borderline case:** episode 4, noise 3, γ = t failed in the committed run and succeeded in the reproduction. Don't rely on that contrast.
- **`H_i` separation is barely tested:** the noise check only compared the first and last states of 2 demos. Neighbouring states will be much closer.

## Decisions so far

| Decision | Choice | Reason |
|---|---|---|
| Replanning interval | Keep 50 as the baseline, and test 20 with retrieval | 50, 20 and 10 steps showed no clear difference (8/10, 8/10, 9/10), and failing episodes stayed stuck despite extra replans |
| Batch size | 1 for anything reported | Batched runs scored lower (15-20/24 against 20-22/24), and the cause is not understood |
| Renderer (WSL) | llvmpipe | Fastest working option and the only one with repeatable frames. Other machines may differ, so keep one renderer within a comparison |
| Scope if time runs short | Cut LIBERO first, then learned confidence | Plan 1-4 is the core result |

## Running experiments

On the WSL laptop (RTX 5070, 8 GB):

```bash
source ~/miniforge3/etc/profile.d/conda.sh && conda activate robot-memory
source scripts/wsl_env.sh
```

- Use 4 processes at batch size 1 with no video, each with `OMP_NUM_THREADS=2 LP_NUM_THREADS=4`, its own seeds, and its own output folder. That gives about 31 environment steps per second and uses about 4.5 GB of GPU memory.
- `lerobot-eval` always saves up to 10 videos per process. Going video-free needs a wrapper that passes `max_episodes_rendered=0`, without editing the submodule.
- For much larger surveys, use a machine with native Linux and an NVIDIA GPU. The committed baseline's machine was roughly 3x faster.

Useful commands:

```bash
python scripts/compare_replication.py   # compare local results with the committed ones
python scripts/run_replan_sweep.py      # replanning sweep on the committed episodes
python scripts/run_task_survey.py       # baseline across all 50 tasks; rerun to resume
python scripts/extract_hidden_states.py --tasks push-wall-v3 --seeds 1002 1004
python scripts/run_retrieval_steering.py --compressor results/kiran_wsl/compressor/prefix_dtw_tau0.1/compressor.pt
```
