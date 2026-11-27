# Implementation audit

The velocity mix is `(1 - w) v_theta + w (x_t - A_m) / t` with `w = lambda_m m_k t^a`. `m_k` is 1 on the first five actions and 0 afterward. `lambda_m = 0` returns the base velocity before the prior is touched. `lambda_m = 1` is the original masked schedule. The first flow velocity is passed to retrieval through `on_first_velocity` and is not evaluated again. Deployed denoising stays at 10 steps.

Offline and online five-step DTW both score four normalized command channels. Paired `dtw.paired_dtw` and the diagonal of `oracle_retrieval.dtw_distances` differ by at most 0.000e+00 on eight stored prefixes.

Unnormalized XYZ commands from 2000 stored prefixes exceed the environment clip on a fraction 0.1849 of entries. The 99th percentile absolute command is 4.293. Clipping those commands to [-1, 1] and renormalizing changes five-step DTW by mean 0.300 and max 2.348. Retrieval compares the pre-clip normalized commands on both the stored bank and the live expert prefix. Post-clip distance is a different quantity. A larger live-state DTW still comes from the rollout state, not from a unit mismatch between the two DTW implementations.

The corrected development probe already stores one-shot and full-denoise intentions on the same states. On the 32 first replans that have both, five-step direction agreement is 0.716 for the one-shot intention and 0.759 for the fully denoised intention. Across all 240 episodes the one-shot direction is 0.830 at the first replan, 0.499 at the middle replan, and 0.352 at the last replan. The matched full-denoise sample does not extend through late replans: full denoising was recorded only for the first eight replans of the first four episodes per task. The scripted expert was incomplete on 121 of 3540 replans (3.4%). A completed expert chunk is not treated as proof that the expert can solve the task from that state.

Fresh validation uses `online_eval[30:60]`. Episodes `[60:100]` stay untouched. The development screen remains `[0:30]`.
