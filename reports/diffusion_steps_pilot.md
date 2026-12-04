# Diffusion-step pilot results

This 1,600-rollout pilot uses the original learned Last-H compressor, cosine top-1 retrieval, and the 35-task shared M50 bank. It is **not** the paper-default PCA-8 intention method. Source commit `c26b6069b2a06ead7b9435c9ecc7ae742458fc29`.

For Siri, who authored the experiment, and teammates. Protocol: [diffusion_steps.md](diffusion_steps.md).

## Run

- Dec 2-3 2026, following `reports/diffusion_steps.md` at commit 4af2aed.
- NVIDIA RTX 5070 Laptop GPU, driver 610.60, torch 2.11.0+cu128.
- Policy revision `8d82bdf3487776404e5e863f585c9d5210b96d14`.
- 1,600/1,600 rollouts, 0 condition failures, about 10.7 h.

## Results

Task-macro success over 8 tasks, 200 paired episodes per cell. Latency is steady-state p50 per replan.

| Steps | Base success (%) | Memory success (%) | Base p50 (ms) | Memory p50 (ms) |
|---:|---:|---:|---:|---:|
| 10 | 33.5 | 52.5 | 335.0 | 338.5 |
| 8 | 34.0 | 52.5 | 280.0 | 289.7 |
| 6 | 33.0 | 54.5 | 236.4 | 246.8 |
| 4 | 36.5 | 54.5 | 188.1 | 197.8 |

## Findings

- Going from 10 to 4 steps cut p50 latency by about 40% with no measurable loss of success. Success change at 4 steps minus 10 steps: base +3.0 pp, 95% CI [-1.5, +7.5]; memory +2.0 pp [-1.5, +5.5].
- Memory gained about 18-22 points at every step count (+19.0, +18.5, +21.5, +18.0 pp at 10, 8, 6, 4 steps).
- 4-step memory vs 10-step base: +21.0 pp [14.5, 27.5] at 0.59x p50 latency.
- Retrieval costs a few ms (p50 2.2 to 4.3 ms).

## Reproduction

- The smoke protocol audit passed (no noise mismatches), but 3 of 12 10-step rows differed from the published rows: 2 length differences of 2-3 steps and 1 outcome flip (dial-turn 582).
- The pilot's 10-step controls against the published `sync20_mask25` rows on the same 200 episodes:

| Arm | Successes, this run | Successes, published | Outcome flips | Identical in outcome and length |
|---|---:|---:|---:|---:|
| Base | 67 | 65 | 10 | 147/200 |
| Memory | 105 | 105 | 8 | 162/200 |

- The likely cause is different hardware. This is NOT confirmed: run-to-run determinism on one machine was not tested.
- Compare step counts within this run, not against the published 46.3% (base) and 61.2% (memory).

## Limits

- 8 of 35 tasks, 25 episodes each.
- Exploratory, with no preset noninferiority margin.
- The memory bank includes target-task expert demos.
- Latency is from a laptop GPU.
- The pilot has nothing below 4 steps. 1 step did much worse in the 6-episode smoke run, which is too small to conclude from.

## Not run, not committed

- The full benchmark projects to about 176 h on this machine and was not run.
- Raw logs and run metadata are not committed (they contain local paths); available on request.
- The memory-arm per-condition summary `.json` files are also left out because their `bank_path` field is a local path. The per-episode `.jsonl` files for those conditions are included.

Result files are in `results/diffusion_steps/pilot/` and `results/diffusion_steps/smoke/`.
