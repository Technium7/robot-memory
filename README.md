# Memory-augmented SmolVLA

This repository is the reproducible baseline for research on memory-augmented vision-language-action control. The current stage evaluates a frozen pretrained policy, `lerobot/smolvla_metaworld`, on Meta-World tasks through the official LeRobot evaluator. It does not train the policy, change the action expert, or implement memory retrieval.

The same tree is meant to run on this Ubuntu workstation (RTX A2000 12GB), Google Colab, a Google Cloud GPU VM, and another Linux machine. Paths come from environment variables. Collaborators reproduce the run from the Git submodule pin and `scripts/setup.sh`, not by copying a conda environment.

## Research objective

Compare later memory-augmented controllers against this frozen SmolVLA baseline. Memory will be built from past action chunks, retrieved with a contrastive compressor, and used to steer SmolVLA's flow-matching action expert. Those pieces are described under [Future Research Extensions](#future-research-extensions) and are intentionally absent from this checkout.

## Directory structure

```text
memory/
├── README.md
├── .gitignore
├── .gitmodules
├── environment.yml
├── configs/baseline.yaml
├── scripts/
│   ├── setup.sh
│   ├── check_environment.py
│   ├── test_rendering.py
│   ├── test_policy.py
│   ├── probe_scene_seeds.py
│   ├── run_eval.sh
│   └── analyze_results.py
├── src/robot_memory/
├── tests/
├── notebooks/cloud_smoke_test.ipynb
├── reports/
├── results/                  # local outputs, not committed
├── data/
├── checkpoints/
└── third_party/lerobot/      # Git submodule, unmodified
```

LeRobot stays a submodule. Do not commit edits inside `third_party/lerobot`. If upstream code has to change, fork LeRobot and point `.gitmodules` at that fork so other people can check out the same patch.

## Linux installation

Confirmed on Ubuntu 24.04 with an RTX A2000 and NVIDIA driver 595.84 (driver CUDA compatibility 13.2). The driver is already new enough for PyTorch's CUDA 12.8 wheels. Do not reinstall it as part of this setup.

Install Miniforge for the user, without changing the system Python:

```bash
curl -fsSL -o /tmp/Miniforge3-Linux-x86_64.sh \
  https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh
bash /tmp/Miniforge3-Linux-x86_64.sh -b -p "$HOME/miniforge3"
```

## Git submodule initialization

```bash
git clone --recurse-submodules <MY_GITHUB_REPOSITORY_URL>
cd memory
```

If the clone was already made without submodules:

```bash
git submodule update --init --recursive
git -C third_party/lerobot rev-parse HEAD
```

The commit recorded by `.gitmodules` and the gitlink is the LeRobot revision this project was tested against. `reports/environment_versions.md` repeats that commit after setup.

## Python environment setup

```bash
bash scripts/setup.sh
```

The script creates a conda environment named `robot-memory` with Python 3.12 when Miniforge is available, installs the CUDA 12.8 PyTorch wheels when CUDA is not already usable, then installs the checked-out LeRobot tree with the `smolvla`, `metaworld`, and `evaluation` extras. Those extras exist in the pinned `pyproject.toml`. It also installs pandas, matplotlib, PyYAML, and pytest for summaries and tests.

On Colab, or any machine that should keep its current interpreter:

```bash
export ROBOT_MEMORY_USE_CURRENT_PYTHON=1
bash scripts/setup.sh
```

`scripts/setup.sh` does not copy this machine's conda prefix. A new machine resolves packages from `environment.yml` and the LeRobot pin.

Useful variables, all optional:

| Variable | Default |
|---|---|
| `PROJECT_ROOT` | repository root |
| `HF_HOME` | `$PROJECT_ROOT/.cache/huggingface` |
| `RESULTS_DIR` | `$PROJECT_ROOT/results` |
| `DATA_DIR` | `$PROJECT_ROOT/data` |
| `REPORTS_DIR` | `$PROJECT_ROOT/reports` |
| `CONDA_ROOT` | `$HOME/miniforge3` |

## GPU verification

```bash
conda activate robot-memory
python scripts/check_environment.py --write-report
```

The report lists Python, the PyTorch build, CUDA availability, the GPU name, free and total VRAM, and whether LeRobot, Meta-World, and MuJoCo import.

## MuJoCo rendering setup

Headless rendering uses EGL:

```bash
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
export TOKENIZERS_PARALLELISM=false
python scripts/test_rendering.py
```

The script writes `results/render_test.png` from a minimal MuJoCo model and `results/metaworld_render_test.png` from `push-wall-v3`. If EGL fails, it retries once with `MUJOCO_GL=osmesa` and leaves the NVIDIA driver alone.

`scripts/setup.sh` pins `mujoco==3.3.0` after the LeRobot extra. Meta-World 3.0.0 writes an 11-value mocap weld, and MuJoCo 3.17 widened that row to 12, so the newest wheel cannot reset these tasks. Meta-World 3.3.0 is also the contact model the Meta-World maintainers pin for benchmark stability.

## SmolVLA model loading

Weights stay in the Hugging Face cache (`HF_HOME`). They are not committed.

```bash
python scripts/test_policy.py --policy lerobot/smolvla_metaworld --task push-wall-v3 --device cuda
```

The script loads the checkpoint with LeRobot's policy factory, prints parameter count, input keys, action dimension, chunk size, and flow-matching `num_steps`, then steps one observation through `preprocess_observation` and the saved preprocessor. Batch size is 1, which fits the 12GB A2000. If a smaller GPU runs out of memory, rerun with `--use-amp`. That flag enables PyTorch autocast. It does not change the network or the meaning of the actions. A machine that still cannot load the checkpoint needs a larger GPU, such as a Colab or Cloud GPU, rather than a local architecture change.

## Single-task evaluation

Inspect the installed command before a long run:

```bash
lerobot-eval --help
```

One episode:

```bash
bash scripts/run_eval.sh --task push-wall-v3 --episodes 1 --seed 1000
```

Ten episodes of the same task, after the smoke test succeeds:

```bash
bash scripts/run_eval.sh --task push-wall-v3 --episodes 10 --seed 1000
```

The wrapper checks the task name against LeRobot's Meta-World task table, exports the rendering variables, and calls `lerobot-eval`. This LeRobot commit also needs `--rename_map='{"observation.image":"observation.images.camera1"}'`, which is the camera rename stored in the checkpoint's `train_config.json`. The wrapper adds that flag. Results go to:

```text
$RESULTS_DIR/baseline/<task>/seed_<seed>/episodes_<n>/
```

A directory that already contains `eval_info.json` is left untouched unless `--force` is passed. Each run stores `eval.log`, `versions.json`, `run_metadata.json`, `scene_probe.json`, and the videos LeRobot writes.

Prepared medium-difficulty tasks:

- `push-wall-v3`
- `peg-insert-side-v3`
- `bin-picking-v3`

Any other name in LeRobot's `TASK_NAME_TO_ID` table is accepted. The wrapper does not launch those tasks on its own.

### What the seed controls

- LeRobot builds `metaworld.MT1(task, seed=42)` and selects `train_tasks[0]`. Episode indices then call `reset(seed=start_seed + index)`. The task slot is fixed.
- On `push-wall-v3`, seeds 1000, 1001, and 1002 changed `obj_init_pos` and `_target_pos`. The attribute named `goal` stayed at `[0.05, 0.8, 0.015]`.
- `scene_probe.json` records the fields the environment exposes and lists which of them actually change. Read `fields_that_vary` before treating two seeds as two scenes.

## Result analysis

```bash
python scripts/analyze_results.py
```

This reads `eval_info.json` trees under `RESULTS_DIR` and writes:

- `reports/baseline_summary.csv`
- `reports/baseline_success_rates.png`

Columns include the task, episode count, success count, success rate, seed range, average rollout time, policy id, LeRobot commit, and Meta-World version. Rows come only from files produced on this checkout. Published Meta-World numbers are not filled in when a run is missing.

## Google Colab execution

Open `notebooks/cloud_smoke_test.ipynb`. Set `REPO_URL` to this GitHub repository. The notebook clones with submodules, runs `scripts/setup.sh` against Colab's Python, checks CUDA, and loads the same checkpoint. The one-episode evaluation cell runs only when `RUN_EVAL` is `1`. Results go to `RESULTS_DIR`. Mount Drive yourself if you want that directory on Drive; the notebook does not mount it.

A Cloud VM uses the Linux instructions above. Point `RESULTS_DIR`, `DATA_DIR`, and `HF_HOME` at the persistent disk.

## Git collaboration workflow

This research code lives in one repository. LeRobot is the submodule in `third_party/lerobot`.

```bash
git checkout -b feature/short-name
# edit files outside third_party/lerobot
git add -A
git commit
git push -u origin HEAD
```

Open a pull request into `main`. Reviewers should be able to rerun `bash scripts/setup.sh` and `bash scripts/run_eval.sh --task push-wall-v3 --episodes 1 --seed 1000`.

Create the private GitHub repository with the GitHub CLI after `gh auth login`, then:

```bash
gh repo create robot-memory --private --source . --remote origin
git push -u origin main
```

The clone URL is whatever that command prints. This README does not guess a username.

## Reproducibility requirements

Record, for every experiment:

- the LeRobot commit from `git -C third_party/lerobot rev-parse HEAD`
- the policy id `lerobot/smolvla_metaworld` (or the exact Hub revision if one is pinned later)
- Python, PyTorch, and the CUDA wheel suffix (`+cu128` on the development machine)
- Meta-World and MuJoCo versions from `reports/environment_versions.md`
- the task, seed, episode count, and `scene_probe.json`
- the GPU name

`scripts/run_eval.sh` writes those fields into `run_metadata.json`.

## KV memory compression

SmolVLA stays frozen. A small encoder compresses the VLM prefix KV cache, after the prefill the action expert already uses, into a 64-D L2-normalized key. Retrieval returns a stored action chunk. That chunk is the prior for the existing flow-matching steerer. The first comparison used the `sqrt` schedule (gamma = t^0.5) and beta 1, which solved the hard push-wall scene in the oracle comparison. A follow-up on the 50-episode bank also ran gamma = t and gamma = t^2. Last-KV with gamma = t^2 is the best compressed-memory result so far (85/100). All-KV stays near 77/100 across those three schedules. There is no decoder, reconstruction loss, or policy fine-tune. Training curves and the schedule table are in `reports/kv_compression/report.md`.

Dataset roles are disjoint in episode id and in the measured object and goal positions:

| Role | Episodes | Use |
|---|---:|---|
| `compressor_train` | 200 | Gradient updates |
| `compressor_val` | 40 | Temperature choice, early stopping, checkpoint selection |
| `retrieval_test` | 40 | Offline retrieval after the checkpoint is chosen |
| `memory_pool` | 50 | Memory banks only |
| `online_eval` | 100 | Held-out reset configurations, no stored trajectory |

From the repository root, with `robot-memory` active:

```bash
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl TOKENIZERS_PARALLELISM=false PYTHONPATH=src
python scripts/check_environment.py --write-report
python scripts/run_oracle_steering.py --schedule-compare --output results/kv_compression/baseline_steering
python scripts/collect_kv_episodes.py --config configs/kv_compressor.yaml
python scripts/collect_kv_episodes.py --check data/kv_push_wall/manifest.json
python scripts/extract_kv_features.py --config configs/kv_compressor.yaml
python scripts/train_kv_compressor.py --config configs/kv_compressor.yaml --encoder both
python scripts/build_kv_memory_banks.py --config configs/kv_compressor.yaml
python scripts/eval_kv_retrieval.py --config configs/kv_compressor.yaml
python scripts/eval_kv_steering.py --config configs/kv_compressor.yaml --methods base oracle random last_kv all_kv --memory-sizes 10 --limit 20
python scripts/eval_kv_steering.py --config configs/kv_compressor.yaml --methods last_kv all_kv --memory-sizes 1 5 10 20 50 --limit 100 --force
python scripts/eval_kv_steering.py --config configs/kv_compressor.yaml --methods base oracle random --memory-sizes 10 --limit 100 --force
python scripts/eval_kv_steering.py --config configs/kv_compressor.yaml --methods last_kv all_kv --memory-sizes 50 --limit 100 --example-videos 0 --schedule sqrt
python scripts/eval_kv_steering.py --config configs/kv_compressor.yaml --methods last_kv all_kv --memory-sizes 50 --limit 100 --example-videos 0 --schedule early
python scripts/eval_kv_steering.py --config configs/kv_compressor.yaml --methods last_kv all_kv --memory-sizes 50 --limit 100 --example-videos 0 --schedule square
python scripts/report_kv_compression.py --run results/kv_compression --output reports/kv_compression
```

`python scripts/smoke_kv_pipeline.py` runs the same scripts on 2/2/1/2/1 episodes and one online configuration. Large datasets, cached features, checkpoints, memory banks, and videos stay under `data/` and `results/` and are not committed.

The rerun of the existing oracle comparison is `results/kv_compression/baseline_steering/schedule_compare/summary.json`. On seed 1004 with flow noise 3, unsteered SmolVLA, square steering, and early steering fail. `sqrt` and constant steering succeed. The first memory comparison therefore used `sqrt` with beta 1. On the 50-episode bank, gamma = t^2 then did better for Last-KV than `sqrt` did, because a retrieved chunk is a weaker prior than the same-scene expert. The oracle condition in the online comparison is still same-scene time indexing, not a lookup in `memory_pool`. Random, Last-KV, and All-KV all read the `memory_pool` banks.

## Future Research Extensions

The baseline policy stays frozen. The KV compressor, DTW contrastive loss, and retrieval steering above are the first of these extensions:

1. Extract SmolVLA hidden representations from the loaded policy during a rollout.
2. Build a memory of action chunks from those rollouts.
3. Train a contrastive retrieval compressor using action-space similarity and dynamic time warping.
4. Learn a transformation in action space between a retrieved chunk and the current chunk.
5. Steer SmolVLA's flow-matching action expert with that transformed memory.
6. Evaluate the steered policy with `scripts/run_eval.sh` on the same tasks, seeds, and frozen `lerobot/smolvla_metaworld` checkpoint used for this baseline.

Items 1, 2, 3, and 5 are the KV pipeline in this checkout. The action-space transformation in item 4 is not implemented. Online scores come from `scripts/eval_kv_steering.py`, which calls the same LeRobot rollout loop as the oracle check.
