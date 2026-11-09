# General-task compressor benchmark

One shared prefix-output compressor is trained on all 50 Meta-World tasks.
The representation is the VLM prefix output after the final RMSNorm, masked-mean pooled, then `Linear(input, 256) → GELU → Linear(256, 64)` and L2 normalization.
The primary evaluation retrieves top-1 from the current task's 300-episode bank only. `beta = 1` and `gamma(t) = t^alpha(p)`, with `alpha` taken from an independent calibration.

## Frozen roster

The 35 evaluation tasks were frozen from the stage-1 survey, the stage-2 survey, and the 100-episode push-wall baseline of 75/100. A later success rate can disagree with a tier. It does not remove the task.

- Stage-1 called 16 tasks too easy. push-wall-v3 was one of them at 9/10.
- The 100-episode push-wall baseline is 75/100, so the frozen tier is medium.
- The other 15 stage-1 easy tasks are used for compressor training and are not in the primary evaluation.
- Later measured rates are reported as disagreements. They do not drop a task.

| Tier | Tasks |
|---|---|
| medium | `hand-insert-v3`, `plate-slide-v3`, `stick-push-v3`, `sweep-into-v3`, `drawer-open-v3`, `bin-picking-v3`, `coffee-push-v3`, `disassemble-v3`, `push-v3`, `sweep-v3`, `window-open-v3`, `assembly-v3`, `door-lock-v3`, `reach-wall-v3`, `push-back-v3`, `push-wall-v3` |
| hard | `box-close-v3`, `handle-pull-v3`, `peg-insert-side-v3`, `stick-pull-v3`, `basketball-v3`, `dial-turn-v3`, `faucet-close-v3`, `hammer-v3`, `shelf-place-v3`, `coffee-pull-v3`, `peg-unplug-side-v3`, `pick-place-wall-v3`, `plate-slide-back-v3` |
| very hard | `handle-pull-side-v3`, `pick-out-of-hole-v3`, `soccer-v3`, `lever-pull-v3`, `pick-place-v3`, `reach-v3` |
| easy | `button-press-topdown-v3`, `button-press-topdown-wall-v3`, `button-press-v3`, `button-press-wall-v3`, `coffee-button-v3`, `door-close-v3`, `door-open-v3`, `door-unlock-v3`, `drawer-close-v3`, `faucet-open-v3`, `handle-press-side-v3`, `handle-press-v3`, `plate-slide-back-side-v3`, `plate-slide-side-v3`, `window-close-v3` |

## Reach success signal

Stage-1 reach-v3 was 1/10 successful. The survey notes say three unsuccessful episodes still reached a max reward of at least 9. The success signal used here is the environment success flag. Max reward is recorded beside it and is not treated as success.
`reach-v3` stays in the very-hard evaluation set. Success is the environment flag. Episodes also store max reward so a high shaped reward on a failed episode stays visible.

## Per-task results

| Task | Tier | Calibration | Exponent | Memory episodes | Memory windows | Base | Steered | Improvement | Rescued | Lost | Base steps | Steered steps | Retrieval DTW | Recall@1 |
|---|---|---:|---:|---:|---:|---|---|---:|---:|---:|---:|---:|---:|---:|

## Tier macro averages

Macro averages give each task equal weight. Pooled rates are shown beside them.

| Tier | Tasks | Macro base | Macro steered | Macro improvement | Pooled base | Pooled steered |
|---|---:|---:|---:|---:|---:|---:|

## Reproducibility

- git_commit: `d848139a52950adc6932e68b7dad7a3622a0765d`
- lerobot_commit: `2b8aeee410753fcfaa44ec259707474bf6141b62`
- policy: `lerobot/smolvla_metaworld`

Commands:

```bash
python scripts/orchestrate_general_data.py --config configs/general_task_benchmark.yaml
python scripts/train_general_compressor.py --config configs/general_task_benchmark.yaml
python scripts/build_general_memory_banks.py
python scripts/calibrate_general_steering.py
python scripts/eval_general_benchmark.py --smoke
python scripts/eval_general_benchmark.py
python scripts/report_general_benchmark.py
```

## Data plan

Existing validated splits are kept. Memory pools already above 300 are not reshuffled; the bank uses their first 300 ids.

- `assembly-v3`: collect
- `basketball-v3`: collect
- `bin-picking-v3`: extend_memory
- `box-close-v3`: collect
- `button-press-topdown-v3`: collect
- `button-press-topdown-wall-v3`: collect
- `button-press-v3`: collect
- `button-press-wall-v3`: collect
- `coffee-button-v3`: collect
- `coffee-pull-v3`: collect
- `coffee-push-v3`: collect
- `dial-turn-v3`: collect
- `disassemble-v3`: collect
- `door-close-v3`: collect
- `door-lock-v3`: collect
- `door-open-v3`: collect
- `door-unlock-v3`: collect
- `drawer-close-v3`: collect
- `drawer-open-v3`: collect
- `faucet-close-v3`: collect
- `faucet-open-v3`: collect
- `hammer-v3`: collect
- `hand-insert-v3`: collect
- `handle-press-side-v3`: collect
- `handle-press-v3`: collect
- `handle-pull-side-v3`: collect
- `handle-pull-v3`: collect
- `lever-pull-v3`: collect
- `peg-insert-side-v3`: select_existing_memory
- `peg-unplug-side-v3`: collect
- `pick-out-of-hole-v3`: collect
- `pick-place-v3`: collect
- `pick-place-wall-v3`: collect
- `plate-slide-back-side-v3`: collect
- `plate-slide-back-v3`: collect
- `plate-slide-side-v3`: collect
- `plate-slide-v3`: collect
- `push-back-v3`: collect
- `push-v3`: collect
- `push-wall-v3`: extend_memory
- `reach-v3`: collect
- `reach-wall-v3`: collect
- `shelf-place-v3`: collect
- `soccer-v3`: collect
- `stick-pull-v3`: collect
- `stick-push-v3`: collect
- `sweep-into-v3`: collect
- `sweep-v3`: collect
- `window-close-v3`: collect
- `window-open-v3`: collect

New scripted demonstrations still required: 23260.
Stored demonstrations in the existing push-wall set average about 56 MB because each one keeps the image trajectory. 23260 new demonstrations need about 1272 GB. The commands below are the run once that space is free. This report does not fill in success rates that have not been measured.

## Status

The following evaluation tasks do not have a finished paired run yet:

- `hand-insert-v3`
- `plate-slide-v3`
- `stick-push-v3`
- `sweep-into-v3`
- `drawer-open-v3`
- `bin-picking-v3`
- `coffee-push-v3`
- `disassemble-v3`
- `push-v3`
- `sweep-v3`
- `window-open-v3`
- `assembly-v3`
- `door-lock-v3`
- `reach-wall-v3`
- `push-back-v3`
- `push-wall-v3`
- `box-close-v3`
- `handle-pull-v3`
- `peg-insert-side-v3`
- `stick-pull-v3`
- `basketball-v3`
- `dial-turn-v3`
- `faucet-close-v3`
- `hammer-v3`
- `shelf-place-v3`
- `coffee-pull-v3`
- `peg-unplug-side-v3`
- `pick-place-wall-v3`
- `plate-slide-back-v3`
- `handle-pull-side-v3`
- `pick-out-of-hole-v3`
- `soccer-v3`
- `lever-pull-v3`
- `pick-place-v3`
- `reach-v3`
