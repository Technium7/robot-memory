# Action and end-effector smoothness

XYZ command metrics use the clipped command that Meta-World executes, `clip(a, -1, 1)`. The stored trajectory keeps the pre-clip value. A successful step autoresets the vector env before the motion callback, and simulation time runs backwards on that sample. Physical metrics drop that terminal pose. The pose after the final action is therefore unobserved, and the raw array still contains the reset. Metrics are averaged inside each episode, then across episodes in a task, then across tasks, so a long failure does not outweigh a short one. Derivatives use the runtime control interval, 0.0025 s times a frame skip of 5, which is 0.0125 s, and are not filtered. The second-order action difference is a command-space quantity. It is not the robot's physical jerk. Rescued, lost, and both-succeed strata are paired with the unsteered baseline at the same replan interval.

## all

| Arm | RMS action difference | RMS second-order difference | Mean replan discontinuity | Replan discontinuity, 95th percentile | Mean steering-mask discontinuity | Direction-reversal frequency | RMS acceleration (m/s²) | RMS jerk (m/s³) | Path length (m) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A3 | 0.3084 | 0.451 | 0.6705 | 1.069 | 0.2773 | 0.04308 | 6.541 | 369.5 | 1.024 |
| A5 | 0.3151 | 0.4631 | 0.6711 | 1.096 | 0.2702 | 0.04498 | 6.819 | 374.3 | 1.04 |
| A6 | 0.3205 | 0.4709 | 0.6571 | 1.073 | 0.2804 | 0.04179 | 6.761 | 359.8 | 1.001 |
| A8 | 0.3003 | 0.444 | 0.6013 | 0.9768 | 0.2263 | 0.0396 | 6.768 | 364.6 | 0.9786 |
| A9 | 0.2985 | 0.4411 | 0.602 | 0.9708 | 0.2296 | 0.03884 | 6.673 | 353.6 | 0.9807 |
| B20 | 0.285 | 0.4283 | 0.4918 | 0.8586 | — | 0.02906 | 6.435 | 334.8 | 0.8818 |
| O1 | 0.3238 | 0.4701 | 0.6095 | 0.9575 | 0.3677 | 0.03461 | 7.491 | 375.7 | 0.8208 |
| O2 | 0.3218 | 0.4643 | 0.661 | 1.048 | 0.352 | 0.03443 | 7.824 | 397.9 | 0.9915 |

## success

| Arm | RMS action difference | RMS second-order difference | Mean replan discontinuity | Replan discontinuity, 95th percentile | Mean steering-mask discontinuity | Direction-reversal frequency | RMS acceleration (m/s²) | RMS jerk (m/s³) | Path length (m) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A3 | 0.2543 | 0.3624 | 0.3797 | 0.6267 | 0.2 | 0.0129 | 7.389 | 402.2 | 0.4604 |
| A5 | 0.2767 | 0.4 | 0.4061 | 0.6948 | 0.2346 | 0.01755 | 7.479 | 392.6 | 0.5188 |
| A6 | 0.2936 | 0.4279 | 0.3857 | 0.6674 | 0.2698 | 0.0191 | 7.417 | 389.4 | 0.523 |
| A8 | 0.2708 | 0.3945 | 0.3422 | 0.5782 | 0.2356 | 0.01736 | 7.328 | 366.8 | 0.5126 |
| A9 | 0.2764 | 0.4039 | 0.3514 | 0.5744 | 0.252 | 0.01792 | 7.249 | 363.3 | 0.5146 |
| B20 | 0.2897 | 0.4271 | 0.3642 | 0.6495 | — | 0.02092 | 7.189 | 352 | 0.5305 |
| O1 | 0.2838 | 0.4129 | 0.3886 | 0.6929 | 0.2354 | 0.02071 | 7.468 | 376.9 | 0.5301 |
| O2 | 0.2784 | 0.4004 | 0.4353 | 0.742 | 0.2629 | 0.01851 | 7.716 | 399.8 | 0.5685 |

## failure

| Arm | RMS action difference | RMS second-order difference | Mean replan discontinuity | Replan discontinuity, 95th percentile | Mean steering-mask discontinuity | Direction-reversal frequency | RMS acceleration (m/s²) | RMS jerk (m/s³) | Path length (m) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A3 | 0.3305 | 0.4839 | 0.8214 | 1.318 | 0.3219 | 0.06013 | 5.833 | 321.3 | 1.281 |
| A5 | 0.3393 | 0.4991 | 0.8236 | 1.366 | 0.3349 | 0.06557 | 6.131 | 336.1 | 1.336 |
| A6 | 0.3457 | 0.507 | 0.8597 | 1.412 | 0.3382 | 0.06585 | 6.048 | 325.7 | 1.346 |
| A8 | 0.3101 | 0.4614 | 0.7586 | 1.256 | 0.2348 | 0.05663 | 6.045 | 342.6 | 1.302 |
| A9 | 0.3067 | 0.4565 | 0.7528 | 1.239 | 0.2344 | 0.05553 | 5.945 | 325.7 | 1.315 |
| B20 | 0.2943 | 0.4482 | 0.6503 | 1.15 | — | 0.04697 | 5.765 | 323.9 | 1.281 |
| O1 | 0.4419 | 0.6411 | 1.251 | 1.803 | 0.6721 | 0.0778 | 7.746 | 396.4 | 1.645 |
| O2 | 0.4104 | 0.5903 | 1.134 | 1.772 | 0.6037 | 0.07524 | 7.807 | 373.6 | 1.805 |

## rescued

| Arm | RMS action difference | RMS second-order difference | Mean replan discontinuity | Replan discontinuity, 95th percentile | Mean steering-mask discontinuity | Direction-reversal frequency | RMS acceleration (m/s²) | RMS jerk (m/s³) | Path length (m) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A3 | 0.2825 | 0.4049 | 0.4548 | 0.7689 | 0.22 | 0.01551 | 8.558 | 504.6 | 0.4608 |
| A5 | 0.2699 | 0.3891 | 0.4927 | 0.8673 | 0.2198 | 0.02921 | 7.721 | 435.9 | 0.4874 |
| A6 | 0.3459 | 0.5068 | 0.4157 | 0.7428 | 0.3635 | 0.03088 | 8.044 | 438.1 | 0.5756 |
| A8 | 0.2959 | 0.4377 | 0.3365 | 0.5565 | 0.2615 | 0.02747 | 7.6 | 362.3 | 0.5585 |
| A9 | 0.3286 | 0.4853 | 0.3643 | 0.6043 | 0.327 | 0.02897 | 8.066 | 409.9 | 0.5515 |
| B20 | — | — | — | — | — | — | — | — | — |
| O1 | 0.2933 | 0.4245 | 0.4008 | 0.7124 | 0.2627 | 0.0245 | 7.895 | 377.8 | 0.5706 |
| O2 | 0.2821 | 0.3975 | 0.4232 | 0.7788 | 0.2851 | 0.02091 | 8.372 | 432.2 | 0.5672 |

## lost

| Arm | RMS action difference | RMS second-order difference | Mean replan discontinuity | Replan discontinuity, 95th percentile | Mean steering-mask discontinuity | Direction-reversal frequency | RMS acceleration (m/s²) | RMS jerk (m/s³) | Path length (m) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A3 | 0.3326 | 0.4886 | 0.8117 | 1.361 | 0.3349 | 0.05674 | 5.629 | 324.2 | 1.247 |
| A5 | 0.3534 | 0.5205 | 0.8632 | 1.488 | 0.3428 | 0.06555 | 6.304 | 348.7 | 1.398 |
| A6 | 0.3751 | 0.5494 | 0.9504 | 1.602 | 0.3793 | 0.06897 | 6.297 | 345.5 | 1.384 |
| A8 | 0.3179 | 0.4755 | 0.759 | 1.277 | 0.2474 | 0.05866 | 5.972 | 322 | 1.357 |
| A9 | 0.3159 | 0.4722 | 0.7541 | 1.268 | 0.2468 | 0.05727 | 5.833 | 298.8 | 1.335 |
| B20 | — | — | — | — | — | — | — | — | — |
| O1 | 0.443 | 0.645 | 1.108 | 1.958 | 0.433 | 0.07014 | 8.417 | 443.5 | 1.846 |
| O2 | 0.3904 | 0.5686 | 1.045 | 1.837 | 0.5568 | 0.05767 | 6.97 | 315.2 | 1.663 |

## both

| Arm | RMS action difference | RMS second-order difference | Mean replan discontinuity | Replan discontinuity, 95th percentile | Mean steering-mask discontinuity | Direction-reversal frequency | RMS acceleration (m/s²) | RMS jerk (m/s³) | Path length (m) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A3 | 0.2576 | 0.3656 | 0.3519 | 0.5379 | 0.2022 | 0.01172 | 7.029 | 391.8 | 0.4468 |
| A5 | 0.2743 | 0.3937 | 0.3998 | 0.6668 | 0.2343 | 0.01582 | 7.243 | 376.3 | 0.5132 |
| A6 | 0.2809 | 0.403 | 0.3855 | 0.6514 | 0.2397 | 0.01734 | 7.204 | 371.2 | 0.5073 |
| A8 | 0.2612 | 0.3755 | 0.3728 | 0.6253 | 0.2348 | 0.01593 | 7.234 | 373.6 | 0.4987 |
| A9 | 0.2676 | 0.3876 | 0.3763 | 0.6049 | 0.2399 | 0.01599 | 7.091 | 366.3 | 0.5036 |
| B20 | — | — | — | — | — | — | — | — | — |
| O1 | 0.2828 | 0.4122 | 0.4024 | 0.744 | 0.2319 | 0.02006 | 7.305 | 378.4 | 0.5197 |
| O2 | 0.2809 | 0.407 | 0.4648 | 0.7807 | 0.2498 | 0.01994 | 7.348 | 369 | 0.5636 |

## Fixed 100-step window

Episodes shorter than 100 steps are left out of this table, so early termination does not set the average.

| Arm | RMS action difference | RMS second-order difference | Mean replan discontinuity | Replan discontinuity, 95th percentile | Mean steering-mask discontinuity | Direction-reversal frequency | RMS acceleration (m/s²) | RMS jerk (m/s³) | Path length (m) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A3 | 0.3107 | 0.4504 | 0.6401 | 1.078 | 0.2891 | 0.02999 | 7.919 | 426.5 | 0.5565 |
| A5 | 0.314 | 0.4575 | 0.5974 | 1.037 | 0.3178 | 0.03237 | 7.909 | 428.6 | 0.568 |
| A6 | 0.3122 | 0.4545 | 0.5876 | 1.036 | 0.2886 | 0.03026 | 7.658 | 405.4 | 0.57 |
| A8 | 0.3068 | 0.4482 | 0.611 | 1.054 | 0.2639 | 0.03136 | 7.806 | 411.6 | 0.555 |
| A9 | 0.3031 | 0.4415 | 0.6006 | 1.038 | 0.2593 | 0.02905 | 7.821 | 414.2 | 0.5622 |
| B20 | 0.2976 | 0.4373 | 0.5064 | 0.9275 | — | 0.02688 | 7.664 | 391.7 | 0.5756 |
| O1 | 0.3398 | 0.4905 | 0.7789 | 1.3 | 0.4046 | 0.03817 | 7.91 | 384.4 | 0.557 |
| O2 | 0.3271 | 0.4739 | 0.732 | 1.219 | 0.4171 | 0.03592 | 7.622 | 363.2 | 0.5742 |
