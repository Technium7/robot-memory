# Can shared retrieval memory compensate for fewer SmolVLA denoising steps?

The sweep is implemented on `siri-diffusion-steps` from `91ca645daddf98862c5c2915b49039f73fd5a076`, which matches the local `origin/cursor/autonomous-comparison-results-8e0c` tracking ref. The remote query and LeRobot submodule clone both failed at DNS resolution. The published logs remain intact.

## Execution and coverage

| Stage | Planned tasks | Planned paired IDs per task | Planned rollouts across arms | Completed |
|---|---:|---:|---:|---:|
| Smoke, including one-step check | 2 | 3 | 36 | 0 |
| Pilot | 8 | 25 | 1,600 | 0 |
| Full benchmark | 35 | 100 | 28,000 | 0 |

The smoke command stopped at preflight because the pinned LeRobot checkout is missing. The checkout contains the compressor, task manifests, and calibration inputs. The m50 bank has 31,261 windows of 50 actions from 35 tasks. The local macOS host has no CUDA. A cloud instance listing was also blocked by write restrictions on the existing Google Cloud SDK credential database. The pilot and full benchmark reached plan generation.

The historical 10-step controls were 1,619/3,500 (46.3%) for base and 2,143/3,500 (61.2%) for memory. The smoke selection matched the published episode IDs, scene fingerprints, and flow seeds for the first three episodes of assembly and dial-turn in both arms. The 12 historical rows and their episode lengths are in `results/diffusion_steps/smoke/analysis.json`. There are no rerun outcomes to compare with those rows.

Local verification used PyTorch with a fixture model, a base Euler loop, and the repository's guided integrator. It observed 10, 4, and 1 denoiser calls per replan, one prefix forward, no additional backbone forwards, and matching noise tensors in all six fixture conditions. A synthetic runner resumed a completed fixture run without starting more subprocesses, rejected 10-step data copied to the 4-step arm, and recovered known paired contrasts and a latency ratio. A second CPU fixture exercised the actual last-H retrieval steerer with a stubbed backbone and prefix and obtained the same call counts and noise pairing. Both plot panels rendered from synthetic data. The existing flow and retrieval test invocation produced 13 passes and two failures on imports from the absent LeRobot package. The actual SmolVLA call counts, rollout success, GPU instrumentation, latency, and one-step rollout remain unverified. There is no measured speed–success curve or fastest supported configuration.

## Protocol

The sweep uses 50-action predictions, 20 actions executed per replan, top-1 from the same shared expert m50 bank, and a hard 25-action steering mask. SmolVLA and the last-H compressor are frozen. The bank can contain expert memories from the evaluated task. The sweep estimates performance in that setting.

Both samplers read `model.config.num_steps`. The reference `--success-rate` path uses the manifest calibration rounded to eight decimal places and computes the per-retrieval exponent `clip(calibration / cosine, 0.05, 4)`. The steerer canonicalizes the exponent string before applying `clamp(t ** exponent, 0, 1)` at beta 1. The run logs the actual float32 time grid and reconstructs the applied weights from that grid and canonical schedule. The first 25 actions receive those weights and the remaining actions receive zero. At one step, the only evaluation is at time 1, so the weight on the masked prefix is 1. There is no schedule retuning. [Pinned LeRobot SmolVLA sampler](https://github.com/huggingface/lerobot/blob/2b8aeee410753fcfaa44ec259707474bf6141b62/src/lerobot/policies/smolvla/modeling_smolvla.py#L756)

Every arm uses the same ordered manifest slice. The environment resets with the manifest seed and the evaluator uses that seed for PyTorch and NumPy immediately before rollout. The smoke audit hashes the sampler's own initial noise at each replan and compares hashes by episode ID and replan ordinal, up to the available matching replans. The evaluator uses the frozen policy's normalization statistics if a feature index is absent.

Latency runs in serial on an otherwise idle accelerator. The probe synchronizes immediately before converting raw observation inputs and after the action queue is populated. It includes observation preprocessing, prefix encoding, memory retrieval where applicable, steering, and denoising. The first replan per process is excluded from latency summaries, including after resume. CUDA events measure denoiser calls on the current stream. Rollout wall time includes simulator work and instrumentation and is recorded separately. Latency percentiles pool steady-state replans on the common episode slice and may reflect different rollout lengths across arms.

The analysis reports task-macro success and all five paired contrasts, with 95% percentile intervals from fixed-task, within-task paired episode resampling. The practical comparison includes median end-to-end latency relative to Base(10). The comparisons are exploratory and no noninferiority claim is planned. The report gives per-condition missing IDs and per-task changes in JSON and generates the two success plots when there are measured outcomes.

## Frozen pilot

The first 25 online-eval IDs from each of the following tasks were selected using historical results before any reduced-step outcomes were available. The exact IDs, fingerprints, and individual seeds are in `results/diffusion_steps/pilot/plan.json`.

| Task | Benchmark tier | Scene and flow seeds | Published memory gain (pp) |
|---|---|---|---:|
| assembly-v3 | Medium | 50580–50604 | +43 |
| push-wall-v3 | Medium | 50330–50354 | +4 |
| dial-turn-v3 | Hard | 50580–50604 | −16 |
| basketball-v3 | Hard | 50607–50631 | +7 |
| handle-pull-v3 | Hard | 50580–50604 | +55 |
| lever-pull-v3 | Very hard | 50580–50604 | −1 |
| pick-out-of-hole-v3 | Very hard | 50580–50604 | +95 |
| reach-v3 | Very hard | 50580–50604 | −17 |

## Commands

On the CUDA rollout host, initialize the pinned submodule and activate the environment from `scripts/setup.sh`. Run the stages from the repository root on an idle GPU. The runner records the Hugging Face policy snapshot revision at preflight and reuses it on resume.

```bash
git submodule update --init --recursive
bash scripts/setup.sh

python scripts/run_diffusion_steps.py smoke
python scripts/run_diffusion_steps.py smoke --resume
python scripts/report_diffusion_steps.py results/diffusion_steps/smoke

python scripts/run_diffusion_steps.py pilot
python scripts/report_diffusion_steps.py results/diffusion_steps/pilot

python scripts/run_diffusion_steps.py full
python scripts/report_diffusion_steps.py results/diffusion_steps/full
```

Repeat an interrupted command with the same options plus `--resume`. Existing logs are validated by condition and run fingerprint, including the artifact hashes and episode set. A changed plan needs a new output directory. If compute is constrained, run the eight conditions on the first 25 episodes for each of the 35 tasks before scheduling the remaining 75 in a second directory. If pilot results lead to a protocol change, reserve the second slice for confirmation.

```bash
python scripts/run_diffusion_steps.py full --limit 25 --output results/diffusion_steps/full_first25
python scripts/report_diffusion_steps.py results/diffusion_steps/full_first25

python scripts/run_diffusion_steps.py full --offset 25 --limit 75 --output results/diffusion_steps/full_next75
python scripts/report_diffusion_steps.py results/diffusion_steps/full_next75
```

The output directories hold the frozen plan, runtime metadata when preflight succeeds, condition logs, per-episode JSONL, and latency and success analysis. A preflight failure is recorded separately from individual rollout failures.
