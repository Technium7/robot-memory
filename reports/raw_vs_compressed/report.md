# Raw prefix versus shared compressor

Both arms retrieve top-1 by cosine from the same 300-episode task bank, with beta = 1 and gamma(t) = t^0.5 on every task.
Compressed uses the shared 64-D prefix-output compressor (`general_last_h.pt`). Raw uses the L2-normalized 960-D pooled prefix output, the compressor's own input.
Base is the unsteered run already published under `online/<task>/base.jsonl`. It does not depend on the exponent.
`Calibrated` is the published compressed run at the per-task calibrated exponent, for reference only.

| Task | Tier | Episodes | Base | Compressed | Raw | Raw − compressed | Raw-only wins | Compressed-only wins | McNemar p | Calibrated | Top cos (comp / raw) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| hand-insert-v3 | medium | 100 | 15 | 50 | 50 | +0 | 8 | 8 | 1.000 | 46 | 0.9765 / 0.9883 |
| plate-slide-v3 | medium | 100 | 47 | 93 | 94 | +1 | 1 | 0 | 1.000 | 58 | 0.9574 / 0.9868 |
| stick-push-v3 | medium | 100 | 8 | 19 | 19 | +0 | 1 | 1 | 1.000 | 8 | 0.9049 / 0.9699 |
| sweep-into-v3 | medium | 100 | 39 | 83 | 87 | +4 | 7 | 3 | 0.344 | 65 | 0.9755 / 0.9928 |
| drawer-open-v3 | medium | 100 | 54 | 69 | 66 | -3 | 4 | 7 | 0.549 | 62 | 0.9313 / 0.9841 |
| bin-picking-v3 | medium | 100 | 53 | 86 | 89 | +3 | 5 | 2 | 0.453 | 66 | 0.9843 / 0.9971 |
| coffee-push-v3 | medium | 100 | 56 | 80 | 84 | +4 | 9 | 5 | 0.424 | 75 | 0.9746 / 0.9934 |
| disassemble-v3 | medium | 100 | 61 | 91 | 92 | +1 | 1 | 0 | 1.000 | 90 | 0.9977 / 0.9974 |
| push-v3 | medium | 100 | 58 | 56 | 56 | +0 | 12 | 12 | 1.000 | 48 | 0.9768 / 0.9851 |
| sweep-v3 | medium | 100 | 63 | 97 | 97 | +0 | 2 | 2 | 1.000 | 82 | 0.9769 / 0.9950 |
| window-open-v3 | medium | 100 | 46 | 52 | 54 | +2 | 10 | 8 | 0.815 | 48 | 0.9756 / 0.9801 |
| assembly-v3 | medium | 100 | 34 | 62 | 72 | +10 | 12 | 2 | 0.013 | 63 | 0.9823 / 0.9883 |
| door-lock-v3 | medium | 100 | 60 | 86 | 83 | -3 | 5 | 8 | 0.581 | 61 | 0.9808 / 0.9968 |
| reach-wall-v3 | medium | 100 | 61 | 58 | 63 | +5 | 6 | 1 | 0.125 | 64 | 0.9845 / 0.9916 |
| push-back-v3 | medium | 100 | 49 | 57 | 63 | +6 | 18 | 12 | 0.362 | 65 | 0.9852 / 0.9949 |
| push-wall-v3 | medium | 100 | 78 | 88 | 97 | +9 | 9 | 0 | 0.004 | 82 | 0.9826 / 0.9980 |
| box-close-v3 | hard | 100 | 44 | 56 | 58 | +2 | 9 | 7 | 0.804 | 54 | 0.9780 / 0.9905 |
| handle-pull-v3 | hard | 100 | 9 | 33 | 32 | -1 | 9 | 10 | 1.000 | 34 | 0.9290 / 0.9866 |
| peg-insert-side-v3 | hard | 100 | 37 | 47 | 61 | +14 | 23 | 9 | 0.020 | 45 | 0.9606 / 0.9938 |
| stick-pull-v3 | hard | 100 | 6 | 44 | 45 | +1 | 9 | 8 | 1.000 | 54 | 0.9821 / 0.9907 |
| basketball-v3 | hard | 100 | 11 | 45 | 44 | -1 | 9 | 10 | 1.000 | 54 | 0.9540 / 0.9875 |
| dial-turn-v3 | hard | 100 | 3 | 16 | 18 | +2 | 5 | 3 | 0.727 | 18 | 0.9877 / 0.9910 |
| faucet-close-v3 | hard | 100 | 28 | 93 | 94 | +1 | 3 | 2 | 1.000 | 94 | 0.9929 / 0.9982 |
| hammer-v3 | hard | 100 | 47 | 79 | 78 | -1 | 2 | 3 | 1.000 | 56 | 0.9870 / 0.9939 |
| shelf-place-v3 | hard | 100 | 21 | 36 | 33 | -3 | 11 | 14 | 0.690 | 45 | 0.9682 / 0.9934 |
| coffee-pull-v3 | hard | 100 | 35 | 58 | 59 | +1 | 14 | 13 | 1.000 | 53 | 0.9056 / 0.9902 |
| peg-unplug-side-v3 | hard | 100 | 42 | 62 | 76 | +14 | 19 | 5 | 0.007 | 68 | 0.9677 / 0.9902 |
| pick-place-wall-v3 | hard | 100 | 12 | 33 | 38 | +5 | 11 | 6 | 0.332 | 33 | 0.9480 / 0.9832 |
| plate-slide-back-v3 | hard | 100 | 13 | 81 | 78 | -3 | 0 | 3 | 0.250 | 88 | 0.9848 / 0.9949 |
| handle-pull-side-v3 | very_hard | 100 | 0 | 1 | 0 | -1 | 0 | 1 | 1.000 | 6 | 0.9521 / 0.9918 |
| pick-out-of-hole-v3 | very_hard | 100 | 14 | 39 | 67 | +28 | 37 | 9 | 0.000 | 45 | 0.9392 / 0.9875 |
| soccer-v3 | very_hard | 100 | 2 | 17 | 17 | +0 | 10 | 10 | 1.000 | 13 | 0.9867 / 0.9782 |
| lever-pull-v3 | very_hard | 100 | 4 | 13 | 12 | -1 | 2 | 3 | 1.000 | 15 | 0.9406 / 0.9703 |
| pick-place-v3 | very_hard | 100 | 4 | 19 | 23 | +4 | 11 | 7 | 0.481 | 25 | 0.9626 / 0.9773 |
| reach-v3 | very_hard | 100 | 29 | 21 | 21 | +0 | 8 | 8 | 1.000 | 20 | 0.9896 / 0.9864 |

## Tier macro averages

Only tasks with episodes in both arms count. Each task has equal weight.

| Tier | Tasks | Macro base | Macro compressed | Macro raw | Raw-only wins | Compressed-only wins | Pooled McNemar p |
|---|---:|---:|---:|---:|---:|---:|---:|
| medium | 16 | 0.489 | 0.704 | 0.729 | 110 | 71 | 0.0046 |
| hard | 13 | 0.237 | 0.525 | 0.549 | 124 | 93 | 0.0414 |
| very_hard | 6 | 0.088 | 0.183 | 0.233 | 68 | 38 | 0.00462 |
| all | 35 | 0.327 | 0.549 | 0.577 | 302 | 202 | 9.71e-06 |

The pooled McNemar test treats episodes as independent. Noise seeds within a scene are correlated, so read it as optimistic.

Missing or partial tasks: none.

## Do the two keys retrieve the same memories?

Queries are every window of the 40 `retrieval_test` demos per task, so the true next action chunk is known.
Error is the mean per-step L2 distance between the retrieved chunk and that true chunk.
Oracle is the closest chunk in the bank chosen with hindsight. Random is the mean over all bank chunks.

| Tier | Tasks | Same memory | Error compressed | Error raw | Raw closer | Compressed closer | Oracle | Random | Tasks where raw error is lower |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| medium | 16 | 57% | 0.119 | 0.112 | 27% | 19% | 0.020 | 1.04 | 13 |
| hard | 13 | 50% | 0.226 | 0.208 | 28% | 20% | 0.038 | 1.30 | 13 |
| very_hard | 6 | 45% | 0.262 | 0.242 | 31% | 25% | 0.032 | 1.13 | 5 |
| all | 35 | 52% | 0.183 | 0.170 | 28% | 20% | 0.029 | 1.15 | 31 |
