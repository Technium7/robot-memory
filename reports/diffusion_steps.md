# SmolVLA diffusion-step sweep GPU handoff

Use one idle NVIDIA GPU on Linux. Run the 36-rollout smoke test first, then the 1,600-rollout pilot, then the full benchmark. These are three separate outputs. The 28,000-rollout full benchmark has not been run. Published control success was 1,619/3,500 (46.3%) for base and 2,143/3,500 (61.2%) for memory. Measure all new latency comparisons against the rerun 10-step controls.

## Checkout and environment

Once the audited branch is pushed, run these commands on the GPU host. Start from a clean checkout with GitHub access to the private repository.

```bash
git clone --branch siri-diffusion-steps git@github.com:Technium7/robot-memory.git
cd robot-memory
git merge-base --is-ancestor 91ca645 HEAD
git submodule update --init --recursive
test "$(git -C third_party/lerobot rev-parse HEAD)" = 2b8aeee410753fcfaa44ec259707474bf6141b62
nvidia-smi

# Create this environment once. Reuse it for every stage.
conda env create -f environment.yml
conda activate robot-memory
python -m pip install --index-url https://download.pytorch.org/whl/cu128 'torch==2.11.0' 'torchvision==0.26.0'
bash scripts/setup.sh
python -m pip install 'transformers==5.5.4' 'gymnasium==1.4.0' 'numpy==2.2.6'
python -m pip check
python scripts/check_environment.py
```

The wheel and package versions above match the versions recorded in the parent benchmark metadata. The setup script installs the pinned editable LeRobot checkout with the SmolVLA, Meta-World and evaluation extras. It uses the CUDA 12.8 PyTorch wheels if the environment lacks a working CUDA build. The benchmark uses Meta-World 3.0.0 and MuJoCo 3.3.0. Keep the final package versions, NVIDIA driver, visible GPU, and EGL configuration fixed across stages. The setup script creates `reports/environment_versions.md` locally. Keep machine-generated environment and result files out of the commit.

## Assets

| Asset | Expected location or source |
|---|---|
| Benchmark config and frozen roster | Tracked `configs/general_task_benchmark.yaml` and `results/general_task_benchmark/summary.json` |
| Calibration | Tracked `results/general_task_benchmark/steering_manifest.json` |
| Frozen last-H compressor | Tracked `results/general_task_benchmark/compressor/checkpoints/general_last_h.pt` and its `.json` sidecar |
| Shared m50 retrieval bank | Tracked `results/general_task_benchmark/banks/shared_m50.npz` and its `.json` sidecar. The bank has 31,261 windows of shape 50×32 from 35 tasks. |
| Task manifests | Tracked `data/tasks/<task>/manifest.json` for 34 tasks and `data/kv_push_wall/manifest.json` for push-wall. Use the checkout defaults or provide the same layout under `DATA_DIR`. |
| Published controls | Tracked `results/general_task_benchmark/sync20_mask25/<task>/{base_a20,last_h_m50_a20_s25}.{json,jsonl}` |
| Policy weights, configuration, processor files, and normalization tensors | Hub snapshot of `lerobot/smolvla_metaworld` in `HUGGINGFACE_HUB_CACHE`, default `.cache/huggingface/hub` |
| Backbone configuration, processor, tokenizer, and any enabled backbone weights | Hub downloads named by the policy configuration and processor assets. The policy uses `HuggingFaceTB/SmolVLM2-500M-Video-Instruct` for its backbone and tokenizer. Use the same cache for workers and keep snapshot revisions with the run metadata. |

The frozen compressor has no action transform. The sweep needs the manifests and existing bank, with no expert rollout videos, reconstructed feature dump, or retraining.

## Persistent session and preflight

```bash
tmux new-session -s diffusion
cd /path/to/robot-memory
conda activate robot-memory
export CUDA_VISIBLE_DEVICES=0
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
nvidia-smi
df -h . "${HF_HOME:-.cache/huggingface}"
python scripts/run_diffusion_steps.py smoke --preflight --policy-revision 8d82bdf3487776404e5e863f585c9d5210b96d14
```

Use the visible GPU index appropriate to the host. Detach with `Ctrl-b d` and reattach with `tmux attach-session -t diffusion`. An idle GPU is required for rollout latency. Scheduler allocations and other users' GPU jobs are outside the runner's control. Run one stage at a time.

`--plan-only` produces manifests and counts without a CUDA check. Use `--preflight` on the GPU host to validate the runtime before paying for rollouts. The example pins the verified Hub policy snapshot. The tracked control metadata does not identify the historical policy snapshot. [Policy snapshot](https://huggingface.co/lerobot/smolvla_metaworld/commit/8d82bdf3487776404e5e863f585c9d5210b96d14)

Use `--reference-run` for the pilot and full benchmark to reuse every Hub revision recorded by smoke. Keep the same Hugging Face cache. Preflight records artifact hashes, runtime details, and Hub revisions, and workers load from that cache offline. Allow at least 5 GiB free for a cold Hub cache and roughly 1.8 GiB of output headroom for a full run. The runner serializes sweeps started by the same user. Check GPU occupancy separately for other users and jobs.

## Smoke and resume

```bash
python scripts/run_diffusion_steps.py smoke
python scripts/report_diffusion_steps.py results/diffusion_steps/smoke
python scripts/run_diffusion_steps.py smoke --resume
```

Expect 2 tasks × 3 episode IDs × 3 budgets (10, 4, 1) × 2 arms = **36 rollouts**. Require all 36 completed results, six fully paired first replans, matching noise hashes at the replans present in both arms, expected denoiser counts and time grids, and usable timing samples after warmup. Investigate any failure or numerical rejection. The report compares the 12 new 10-step rows with their published episode IDs, seeds, scene fingerprints, success flags, and rollout lengths. Investigate success or length differences before advancing. Hardware and rendering differences can affect closed-loop trajectories and need to be recorded.

The second command invocation with `--resume` should skip all completed conditions. For a real interruption, use Ctrl-C once, wait for the worker to exit, and repeat the same stage and options with `--resume`. Successfully saved episodes are skipped and the interrupted episode is retried. An interrupted write can leave an unterminated final JSONL row. Explicit resume quarantines those bytes and retries the episode. Duplicate IDs, malformed complete rows, and incompatible metadata stop the run. Review diagnostics and keep the original logs. Preserve logs when changing configuration and start a new output directory. Use fresh output directories for this audited revision if the host already has plans from an earlier implementation. If an error is systemic, fix it before restarting the stage.

## Pilot and full benchmark

The pilot freezes the first 25 online-eval IDs from eight tasks selected from historical gains before reduced-step outcomes. The expected budgets are 10, 8, 6, and 4, each with base and memory.

| Task | Tier | Scene and flow seeds | Historical memory gain (pp) |
|---|---|---|---:|
| assembly-v3 | Medium | 50580–50604 | +43 |
| push-wall-v3 | Medium | 50330–50354 | +4 |
| dial-turn-v3 | Hard | 50580–50604 | −16 |
| basketball-v3 | Hard | 50607–50631 | +7 |
| handle-pull-v3 | Hard | 50580–50604 | +55 |
| lever-pull-v3 | Very hard | 50580–50604 | −1 |
| pick-out-of-hole-v3 | Very hard | 50580–50604 | +95 |
| reach-v3 | Very hard | 50580–50604 | −17 |

```bash
python scripts/run_diffusion_steps.py pilot --reference-run results/diffusion_steps/smoke
python scripts/report_diffusion_steps.py results/diffusion_steps/pilot --require-complete
```

The completed pilot report projects GPU-hours for 28,000 rollouts from measured episode wall time, which includes simulator and policy work. When the pilot has 64 clean worker attempts, the report adds measured per-process overhead for the 280 full-benchmark conditions. See `full_runtime_projection` in `analysis.json`. Difficulty mix, episode lengths, restarts, and contention affect wall time.

```bash
python scripts/run_diffusion_steps.py full --reference-run results/diffusion_steps/smoke
python scripts/report_diffusion_steps.py results/diffusion_steps/full --require-complete
```

If compute is constrained, prioritize a common 25-episode slice over all 35 tasks and all eight conditions. Run the remaining 75 IDs in a second directory with the same options if time allows. Report both slices with their coverage. If pilot outcomes influence any protocol changes, reserve the later IDs for confirmation and disclose the exploratory decision.

```bash
python scripts/run_diffusion_steps.py full --reference-run results/diffusion_steps/smoke --limit 25 --output results/diffusion_steps/full_first25
python scripts/report_diffusion_steps.py results/diffusion_steps/full_first25 --require-complete

python scripts/run_diffusion_steps.py full --reference-run results/diffusion_steps/smoke --offset 25 --limit 75 --output results/diffusion_steps/full_next75
python scripts/report_diffusion_steps.py results/diffusion_steps/full_next75 --require-complete
```

## Monitoring and results

Watch the tmux pane or `results/diffusion_steps/<stage>/progress.json` for progress, the active condition, elapsed time and estimated remaining time. In another terminal, use `nvidia-smi` and inspect the active condition's `.log` beneath `results/diffusion_steps/<stage>/flow<steps>/<arm>/<task>/`. Each condition writes its per-episode JSONL and summary alongside that log. A simulator crash appears as a worker exit in the failure log, while completed task failures appear as `success: false` in the episode JSONL. Stage-level files include `plan.json`, `metadata.json`, preflight or condition failure diagnostics, `analysis.json`, `report.md`, and `success_latency.png` when observations are available. Archive the run directory when sending results back. Keep the published benchmark directory intact.

## Interpretation and GPU checks

Both samplers read `model.config.num_steps`. Both predict 50 actions and execute 20 before replanning. The memory arm uses top-1 shared m50 retrieval with a hard 25-action mask. Checkpoint and calibration stay fixed. For positive cosine, the evaluator uses `clip(calibration / cosine, 0.05, 4)`. For nonpositive cosine it uses the upper bound when calibration is positive and the lower bound when calibration is zero. The original time-dependent schedule stays fixed. One step evaluates at time 1, which gives full weight to the masked prefix. The bank includes target-task expert memories, and the comparison applies to that setting.

The pinned rollout resets the policy, policy processors, and seeded environment and uses inference mode for action selection. The probes validate the actual denoiser count, finite values, prefix forward count, and action queue behavior without changing the RNG or precision. Timed inference starts before raw observation preprocessing and ends when the action queue is ready, with CUDA synchronization at both ends. It includes retrieval and steering. Simulator reset and stepping, denoiser timing, and overall rollout wall time are separate measurements. The first three replans of each condition process, including restarted processes, are excluded from steady-state estimates. Condition order rotates by task to spread cold-start and thermal effects. The reference runner ran its arms in sequence in one process per task. The sweep starts each condition in a fresh process and checks historical outcomes during smoke. Policy trajectories can diverge and contribute different numbers of replans to the latency percentiles.

The analysis uses an all-condition common episode set and a task-macro success mean. Paired bootstrap intervals resample episodes within tasks and keep tasks fixed. The difference-in-differences comparison measures the change in sensitivity to reduced budgets beyond memory's benefit at 10 steps. Comparisons are exploratory and there is no noninferiority margin. A faster median with an uncertain success difference cannot establish comparable success.

Real GPU validation is pending for environment creation and rendering, Hub processor resolution, historical reproduction, matched noise over actual replans, CUDA timing and memory, and closed-loop success. These are smoke-test gates before committing substantial GPU time.
