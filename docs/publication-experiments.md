# Final Publication Experiments: RTS Comparison and Visual Distribution Shift

## 0. General instructions

Review the latest repository, finalized experimental configurations, and existing results before implementing new experiments.

The continual learning experiment on the ten held-out Meta-World tasks is already completed. Do not repeat it unless required for a specific baseline comparison.

The goal is to complete two publication-quality experiments:

- A fair and reproducible comparison against Retrieve-then-Steer (RTS).
- Memory-based adaptation under previously unseen visual conditions.

Reuse existing infrastructure, memory banks, PCA projections, evaluation seeds, and finalized steering configurations wherever possible. Do not modify the proposed method simply to improve performance on the new test set.

# Experiment F: Fair comparison against Retrieve-then-Steer

## F1. Audit the RTS implementation

References:

- Paper: https://arxiv.org/html/2605.10094v1
- Official implementation: https://github.com/ZJC25127/Retrieve-then-Steer

Compare our existing RTS implementation against the official implementation.

Specifically verify:

- Visual feature extraction and normalization.
- Cosine similarity retrieval.
- Top-k candidate selection.
- Similarity thresholding.
- Pairwise DTW trajectory consistency filtering.
- Similarity-weighted elite action aggregation.
- Confidence-adaptive intermediate flow-matching initialization.
- Definition, direction, and discretization of the flow-matching time parameter.
- Number of remaining denoising steps after prior injection.
- Fallback to the original policy when retrieval is rejected.

Pay particular attention to whether the RTS time convention is consistent with SmolVLA's noise-to-action integration direction.

Create a document explaining the correspondence between the official RTS implementation and our SmolVLA adaptation.

Do not silently omit components that are inconvenient to implement. Explicitly document differences, including the absence of VLAC-based progress calibration if we use environment-verified successful demonstrations instead.

## F2. Comparison configurations

Use the following configurations.

| Method | Retrieval | Action generation |
|---|---|---|
| Base | None | Original SmolVLA |
| RTS-Published | RTS retrieval pipeline | Official guidance rules and published defaults |
| RTS-Calibrated | RTS retrieval pipeline | Thresholds and guidance calibrated on validation data |
| RTS-SharedKey | PCA-8 with RTS filtering and aggregation | Calibrated RTS guidance |
| Ours-960D | Full pooled prefix | Finalized proposed steering |
| Ours-PCA8 | PCA-8 | Finalized proposed steering |

RTS-Published should reproduce the published method as closely as the SmolVLA architecture permits.

RTS-Calibrated is important because the original similarity threshold may not transfer to SmolVLA's feature space or our smaller memory banks.

RTS-SharedKey controls for representation differences and helps isolate whether performance improvement comes from the proposed steering mechanism rather than the feature representation.

For all configurations, use the same:

- SmolVLA checkpoint.
- 50-step predicted action chunk.
- Synchronous replanning every 20 executed actions.
- Evaluation seeds and initial states.
- Episode termination criteria and maximum episode length.
- Action normalization and observation preprocessing.
- Source demonstration trajectories and eligible action windows for the controlled comparison.

Allow RTS to use its native sampling schedule. Separately report actual inference cost and number of action-expert evaluations.

## F3. RTS calibration

Use separate validation episodes from tasks outside the ten-task held-out set.

Start with the published RTS configuration and our previous calibrated configuration.

Keep the RTS candidate count, DTW procedure, and elite aggregation faithful to the reference implementation unless there is a documented reason to change them.

Investigate:

| Parameter | Candidate settings |
|---|---|
| Similarity gating | Published threshold, validation-calibrated threshold, disabled |
| Top-k retrieval | Published default, 5, 10, 20 |
| DTW filtering | Published default, limited alternative settings |
| Prior injection | Published adaptive schedule and a limited fixed-time sweep |

Avoid a large Cartesian hyperparameter sweep. Use a staged calibration procedure.

The no-threshold variant is particularly important because we previously observed that similarity gating may prevent RTS from intervening when the memory bank is small.

Select the RTS configuration using validation success rate and freeze it before final evaluation.

Do not tune separately on the final test episodes.

Give RTS a reasonable tuning budget comparable to that used for our own method. Report all tested configurations, not only the best-performing result.

## F4. Fixed-memory evaluation

### Primary benchmark

Use the same ten tasks excluded from the PCA fit.

For each task:

- 50 same-task expert demonstrations in the memory bank.
- 100 held-out evaluation episodes.
- Identical evaluation seeds across methods.
- Frozen memory during evaluation.

Reuse existing results when the configuration and seeds match exactly.

### Low-memory benchmark

Evaluate the same methods with:

- 1 expert demonstration.
- 5 expert demonstrations.
- 10 expert demonstrations.
- 50 expert demonstrations.

Use nested memory subsets and at least three independent acquisition seeds for the 1-, 5-, and 10-demonstration settings.

This experiment should establish whether the proposed method is more effective than RTS when successful experiences are limited.

### Extended benchmark

After completing the ten-task comparison, evaluate the strongest calibrated RTS configuration on the existing 35-task benchmark.

Reuse our finalized 35-task results wherever possible.

Do not prioritize rerunning every ablation across all 35 tasks.

## F5. Steering-only controlled comparison

To isolate the contribution of our steering mechanism, construct a controlled comparison in which RTS and our method receive exactly the same retrieved action prior.

Test:

| Configuration | Action prior | Guidance mechanism |
|---|---|---|
| A | RTS elite prior | RTS intermediate initialization |
| B | RTS elite prior | Our velocity-field steering |
| C | Our retrieved prior | RTS intermediate initialization |
| D | Our retrieved prior | Our velocity-field steering |

Disable additional retrieval-dependent transformations where necessary to preserve identical prior inputs within each pair. Document any unavoidable differences.

This experiment is important because an end-to-end comparison alone cannot establish whether our steering mechanism is superior.

Run this ablation on five prespecified representative tasks initially.

## F6. Optional online RTS comparison

If an equivalent online RTS comparison does not already exist, reuse the completed continual learning protocol on the ten held-out tasks.

Run only the missing RTS baseline using the same:

- Initial memory.
- Acquisition episode budget.
- Memory capacity.
- Memory update conditions for the controlled comparison.
- Evaluation checkpoints.
- Acquisition and evaluation seeds.

Do not rerun our existing continual learning experiments unless necessary.

Distinguish a shared success-memory comparison from a full RTS implementation using its native progress-based memory admission.

## F7. Metrics and deliverables

Report:

- Per-task and mean success rates.
- Absolute improvement over the base policy.
- Paired difference between RTS and our method.
- Rescued and lost episodes relative to the base policy.
- Retrieval intervention and rejection rates.
- Success rate conditional on intervention.
- Selected prior injection time distribution.
- Actual number of action-expert evaluations.
- Mean and p90 inference latency.
- Memory footprint and retrieval latency.

Use paired bootstrap confidence intervals for success-rate differences and McNemar tests for paired per-task comparisons. For aggregate claims, account for variation across tasks and acquisition seeds.

Generate:

1. Main comparison table across the ten held-out tasks.
2. Success rate versus number of expert demonstrations.
3. Per-task comparison against calibrated RTS.
4. Steering-only ablation table.
5. Inference latency versus success rate.
6. RTS implementation audit and calibration report.

# Experiment G: Adaptation under visual distribution shift

## G1. Scientific questions

Determine whether:

1. PCA-8 preserves action-relevant information under task-irrelevant visual perturbations.
2. Memory collected under the original visual conditions remains useful after a distribution shift.
3. Successful experiences collected after the shift allow the frozen policy to recover or improve performance.
4. PCA-8 offers better, equivalent, or worse robustness compared with full 960-dimensional features.

Do not assume PCA necessarily improves visual invariance. The experiment must test this hypothesis.

## G2. Implement controlled visual perturbations

Start with changes that preserve the underlying manipulation dynamics.

### Primary perturbations

| Perturbation | Description |
|---|---|
| Object color | Change the manipulated object from its original color to three predefined unseen colors |
| Background appearance | Change table or background color |
| Lighting | Change illumination intensity or direction within a reasonable range |

Apply perturbations directly to the simulator's rendering configuration where possible.

Keep the following unchanged:

- Object position and orientation.
- Robot position and configuration.
- Collision geometry.
- Object mass, friction, and contact properties.
- Camera pose for the primary experiments.
- Task instruction.
- Success criteria.
- Initial state distribution.

Verify that the changes affect the actual image observations provided to SmolVLA rather than only a separate visualization camera.

Save paired screenshots and simulator state checks for each perturbation.

Do not initially change object shape or size. These changes may alter manipulation geometry and should be treated as a separate physical generalization experiment.

## G3. Representation and retrieval sensitivity

Extend the existing push-wall observation:

Changing the puck from red to cyan produces a PCA-8 cosine similarity of approximately 0.992. Only one original top-three neighbor remains in the top three, and the previous rank-one neighbor becomes rank two.

Evaluate this systematically rather than relying on one frame.

Sample approximately 200 observations per task across successful trajectories and different manipulation stages.

For each observation, generate paired versions with identical physical states and different visual appearances.

Compare:

- Full 960-dimensional pooled prefix.
- PCA-64, if already available.
- PCA-8.

For each representation, calculate:

- Cosine similarity between original and perturbed observations.
- Euclidean distance before cosine normalization.
- Top-1 agreement.
- Top-3 and top-10 overlap.
- Rank of the original nearest neighbor.
- Similarity margins between nearest neighbors.
- Difference between retrieved action windows.
- Difference between final generated action chunks using identical initial noise.

Evaluate action discrepancies primarily over the first 20 executed actions. Report translation and gripper discrepancies separately.

### Physical sensitivity control

Additionally generate physically different states by moving the manipulated object by small controlled distances, such as 5, 10, 20, and 40 mm, where feasible.

Compare the feature displacement caused by visual perturbations against that caused by physical changes.

The key question is whether the representation responds more strongly to changes that actually require different robot actions.

Define:

Visual-to-physical sensitivity ratio = feature distance under visual perturbation / feature distance under physical perturbation.

Report this ratio at each physical displacement rather than relying on one arbitrary scale.

Also measure the difference in the base policy's predicted actions to determine whether the physical perturbation genuinely requires a different action.

Keep the PCA projection fixed throughout. Do not refit PCA on perturbed observations.

## G4. Fixed-memory robustness

Select five representative tasks in advance, preferably from the existing ten held-out tasks, covering different manipulation types and difficulty levels.

Include push-wall as an additional diagnostic task if it is not already in that set.

Do not select tasks based on observed robustness gains.

Compare:

| Method | Memory |
|---|---|
| Base SmolVLA | None |
| RTS-Calibrated | Original-appearance demonstrations |
| Ours-960D | Original-appearance demonstrations |
| Ours-PCA8 | Original-appearance demonstrations |

Use 50 same-task expert demonstrations collected exclusively under the original appearance.

Evaluate:

- Original appearance.
- Three unseen object colors.
- Changed background appearance.
- Changed lighting.

Use identical initial states across original and perturbed conditions.

Initially run 30 paired episodes per task and condition as a screening experiment.

For publication-quality results, expand the prespecified primary conditions to 100 episodes per task and method.

Do not discard perturbations or tasks where memory performs poorly.

Report absolute success rate, improvement relative to the base policy under the same perturbation, and performance degradation relative to the original appearance.

## G5. Online adaptation after distribution shift

This is the primary new experiment.

Initialize the robot with memory collected under the original visual appearance. Then introduce a previously unseen visual condition and allow repeated deployment.

Compare the following methods:

| Method | Initial memory | Online update |
|---|---|---|
| Base | Empty | No |
| Ours-Frozen | 50 source demonstrations | No |
| Ours-Continual | 50 source demonstrations | Add successful target rollouts |
| Ours-TargetOnly | Empty | Add successful target rollouts |
| RTS-Frozen | 50 source demonstrations | No |
| RTS-Continual | 50 source demonstrations | Add successful target rollouts |

Use PCA-8 as the default representation for our method.

Repeat the most informative online comparison with the full 960-dimensional features to determine whether compression affects adaptation.

Use the same calibrated RTS configuration selected in Experiment F, without tuning on the shifted environment.

### Adaptation protocol

For each task and visual perturbation:

1. Initialize the memory under the original visual condition.
2. Introduce the visual perturbation.
3. Evaluate performance before any target experience is collected.
4. Allow the policy to attempt episodes under the new condition.
5. Add only successfully completed target episodes to the memory.
6. Evaluate at acquisition budgets of 0, 5, 10, 25, 50, and 100 attempted episodes.

Acquisition checkpoints must be defined by attempted episodes, not successful episodes. Otherwise, the experiment hides the cost of collecting successful experiences.

Use the existing continual learning infrastructure and memory capacity policy where possible.

Keep evaluation episodes separate from acquisition episodes. Freeze memory during each evaluation checkpoint and never add evaluation trajectories to the memory bank.

Use at least three independent acquisition seeds with shared episode sequences across methods.

No target expert demonstrations, ground-truth object positions, weight updates, PCA refitting, or target-specific threshold calibration are permitted.

### Memory capacity control

Ensure that online methods have comparable maximum memory capacities.

Record source and target memory occupancy at each checkpoint.

If the memory eviction policy can remove source demonstrations, report when this occurs. Use a consistent capacity-management policy for the controlled comparison and document any native RTS differences.

### Primary metrics

Report:

- Zero-shot success under the shifted appearance.
- Success rate versus attempted acquisition episodes.
- Cumulative number of successful acquisition episodes.
- Area under the adaptation learning curve.
- Final success rate after 100 attempts.
- Attempts required to achieve a predefined success threshold.
- Fraction of retrieved windows originating from source versus target memory.
- Changes in retrieval similarity and intervention rate during adaptation.

Where possible, report performance versus the number of acquired successful episodes as a secondary analysis.

## G6. Return-to-original-condition test

After completing adaptation under the shifted appearance, return the environment to its original visual condition.

Evaluate the adapted memory without further updates.

Compare against:

- Original frozen memory.
- Adapted mixed source-target memory.
- Target-only memory.

This determines whether adding successful target experiences preserves performance in the original environment or introduces interference through memory retrieval.

This is a useful test of continual learning without parameter updates: frozen policy weights do not necessarily guarantee that the memory-augmented system avoids forgetting.

## G7. Publication figures

Generate the following figures:

**Figure G1: Controlled visual perturbations**

Paired images with identical physical states and different visual appearances.

**Figure G2: Representation sensitivity**

Compare visual perturbation-induced feature distances against physical displacement-induced feature distances for PCA-8 and full features.

**Figure G3: Fixed-memory robustness**

Success rates for the base policy, RTS, full features, and PCA-8 across visual conditions.

**Figure G4: Online adaptation**

Success rate versus attempted acquisition episodes, including uncertainty across seeds.

Show frozen memory, growing memory, target-only memory, and RTS baselines.

**Figure G5: Retention**

Original-condition performance before and after adaptation.

# Execution order and computational priorities

Execute the work in the following order:

1. Audit RTS against the official implementation.
2. Calibrate RTS using independent validation data.
3. Complete the ten-task fixed-memory comparison.
4. Implement and validate the visual perturbation infrastructure.
5. Run inexpensive representation and retrieval sensitivity tests.
6. Run the 30-episode fixed-memory visual robustness screening.
7. Run the primary online adaptation experiment under object-color shifts.
8. Expand the prespecified primary experiments to publication-quality sample sizes.
9. Complete steering-only ablations, retention tests, and the extended 35-task RTS comparison.
10. Evaluate shape or size generalization only if computational resources remain.

Prioritize completing rigorous primary experiments over running a large number of secondary experiments.

# Reporting and reproducibility

Create separate report directories for Experiments F and G, following the existing repository conventions.

Save:

- Raw episode-level results.
- Exact configurations and command-line arguments.
- Model and PCA checkpoint identifiers.
- Memory bank identifiers and acquisition seeds.
- Per-task summary CSV files.
- Statistical analysis scripts.
- Publication-ready PDF and PNG figures.
- LaTeX-compatible result tables.
- A concise experimental report explaining positive, negative, and inconclusive results.

Support resumable execution and avoid overwriting existing results.

Record the repository commit used for each run.

Do not suppress unfavorable comparisons, selectively remove tasks, or change the proposed method based on final evaluation results.

The final conclusions must distinguish between improvements attributable to the compressed representation, retrieval strategy, steering mechanism, and online memory accumulation.
