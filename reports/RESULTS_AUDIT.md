# Results audit

Numbers below are recomputed from jsonl where those files exist. They are not silently rewritten in the original experiment reports.

## Protocols that match the paper default

- PCA-8 intention top-3, nested same-task memory, replan 20, frozen SmolVLA.
- PCA fit: `results/general_task_benchmark/holdout10_representation_ablation/projections/pca8.npz`, 40 train tasks, 125,386 Last-H windows, 8-D, unwhitened.

## Inconsistencies

1. **RtS rescued/lost counts.** An earlier draft of `reports/general_task_benchmark/holdout10_retrieve_then_steer.md` said "ours rescues 91, loses 129." That sentence passed the jsonl rows to `paired_counts` in the wrong order: `rescued` counts successes of the second argument. The writer now passes RtS as the baseline and intention as the method. Recomputed from jsonl, ours succeeds where RtS fails on 129 episodes and fails where RtS succeeds on 91. The report and `reports/paper/generated_macros.json` use those counts. `scripts/generate_paper_results.py` exits if the report sentence drifts.

2. **Original 50-task compressor shared-memory benchmark.** 35-task top-1 / intention numbers exist (`sync20_mask25`, `ema_intention_m50`) but use a shared 50×35 bank and a compressor trained on all 50 tasks, including eval tasks. They are preserved on disk and excluded from default paper tables, abstract, highlights, and figures.

3. **Nested vs shared memory.** PCA-8 35-task 0.573 (intention k3, nested E50) is not comparable to cross-task EMA intention 0.593 on the shared M50 bank.

4. **E100 vs E10+A100 size.** Expert E100 stores 100 demos. E10+A100 stores 10 expert demos plus 100 autonomous successes (110 episodes) and 1,685 acquisition attempts. Do not treat them as the same memory size.

5. **Siri reduced-step pilot.** Present from `c26b6069b2a06ead7b9435c9ecc7ae742458fc29` (`origin/siri-diffusion-steps-pilot-results`). 1,600 jsonl rows, 8 tasks × 25 episodes × 4 step counts × 2 arms. Protocol is learned Last-H compressor, cosine top-1, shared M50 — not PCA-8 intention. Duplicate per-episode `.json` dumps and the smoke run were not copied onto `paper-final` (jsonl + `analysis.json` are the evidence). The 28,000-rollout study is not done.

6. **3-task diagnostic vs 35-task benchmark.** Diffusion-ablation macros (Base 0.477, ours 0.430, ...) are only dial-turn, hammer, and reach. The 35-task t≤0.1-off macro is 0.539. Do not mix them.

7. **120-fold reduction.** PCA-8 vs 960-D Last-H is retrieval-key dimensionality, not whole-bank storage (action chunks remain).

8. **Working tree leftovers.** Uncommitted `ema_e50_remaining` artifacts are from a stopped EMA remaining-E50 job. They are not paper default results.

## Missing assets

- Nested PCA-8 E1/E5 (not launched; spec forbids extra size runs).
- Learned-compressor 8-D / 16-D / 32-D holdout E50 (reported as dashes).
- Full 28,000-rollout reduced-step benchmark (not run).
