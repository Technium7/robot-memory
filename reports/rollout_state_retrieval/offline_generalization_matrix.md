# Offline generalization

Each cell is the validation shortlist. S0 is the published expert-state selector. Direction picks the best five-step direction feature inside the same visual top-50. The bank-source slice drops easy tasks, which were not in the published training rows.

- S1 seed 2: val recall 0.388, val DTW 0.709, tau 0.565
- S2 seed 2: val recall 0.228, val DTW 1.539, tau 1.023
- S2H seed 2: val recall 0.216, val DTW 0.622, tau 0.424
- S3 seed 1: val recall 0.295, val DTW 1.075, tau 0.729

## expert_cached

- direction: DTW 0.768 (oracle 0.554, excess 0.215), exact 16.4%, near 33.3%, spearman 0.439, expert direction 0.797, n=432
  - bank-source tasks: DTW 0.768 (oracle 0.554, excess 0.215), exact 16.4%, near 33.3%, spearman 0.439, expert direction 0.797, n=432
- S0: DTW 0.612 (oracle 0.554, excess 0.058), exact 37.3%, near 67.4%, spearman 0.645, expert direction 0.729, n=432
  - bank-source tasks: DTW 0.612 (oracle 0.554, excess 0.058), exact 37.3%, near 67.4%, spearman 0.645, expert direction 0.729, n=432
- S1: DTW 0.616 (oracle 0.554, excess 0.062), exact 37.5%, near 66.9%, spearman 0.665, expert direction 0.698, n=432
  - bank-source tasks: DTW 0.616 (oracle 0.554, excess 0.062), exact 37.5%, near 66.9%, spearman 0.665, expert direction 0.698, n=432
- S2: DTW 0.616 (oracle 0.554, excess 0.062), exact 34.0%, near 64.6%, spearman 0.665, expert direction 0.739, n=432
  - bank-source tasks: DTW 0.616 (oracle 0.554, excess 0.062), exact 34.0%, near 64.6%, spearman 0.665, expert direction 0.739, n=432
- S2H: DTW 0.636 (oracle 0.554, excess 0.082), exact 28.5%, near 56.9%, spearman 0.510, expert direction 0.625, n=432
  - bank-source tasks: DTW 0.636 (oracle 0.554, excess 0.082), exact 28.5%, near 56.9%, spearman 0.510, expert direction 0.625, n=432
- S3: DTW 0.617 (oracle 0.554, excess 0.064), exact 29.9%, near 65.5%, spearman 0.686, expert direction 0.739, n=432
  - bank-source tasks: DTW 0.617 (oracle 0.554, excess 0.064), exact 29.9%, near 65.5%, spearman 0.686, expert direction 0.739, n=432

## expert_oneshot

- direction: DTW 0.872 (oracle 0.650, excess 0.222), exact 16.5%, near 35.3%, spearman 0.442, expert direction 0.820, n=672
  - bank-source tasks: DTW 0.772 (oracle 0.554, excess 0.218), exact 17.4%, near 34.0%, spearman 0.439, expert direction 0.793, n=432
- S0: DTW 0.714 (oracle 0.650, excess 0.064), exact 38.1%, near 67.0%, spearman 0.664, expert direction 0.764, n=672
  - bank-source tasks: DTW 0.616 (oracle 0.554, excess 0.063), exact 36.1%, near 63.9%, spearman 0.621, expert direction 0.725, n=432
- S1: DTW 0.709 (oracle 0.650, excess 0.060), exact 38.8%, near 68.2%, spearman 0.700, expert direction 0.752, n=672
  - bank-source tasks: DTW 0.616 (oracle 0.554, excess 0.062), exact 36.1%, near 64.4%, spearman 0.662, expert direction 0.703, n=432
- S2: DTW 0.717 (oracle 0.650, excess 0.067), exact 34.8%, near 65.0%, spearman 0.687, expert direction 0.772, n=672
  - bank-source tasks: DTW 0.619 (oracle 0.554, excess 0.066), exact 31.7%, near 62.3%, spearman 0.656, expert direction 0.735, n=432
- S2H: DTW 0.733 (oracle 0.650, excess 0.083), exact 29.6%, near 60.9%, spearman 0.569, expert direction 0.687, n=672
  - bank-source tasks: DTW 0.638 (oracle 0.554, excess 0.084), exact 28.2%, near 57.6%, spearman 0.526, expert direction 0.623, n=432
- S3: DTW 0.715 (oracle 0.650, excess 0.065), exact 33.6%, near 64.1%, spearman 0.705, expert direction 0.776, n=672
  - bank-source tasks: DTW 0.620 (oracle 0.554, excess 0.066), exact 30.6%, near 60.9%, spearman 0.664, expert direction 0.741, n=432

## unsteered

- direction: DTW 1.607 (oracle 1.314, excess 0.294), exact 14.1%, near 38.8%, spearman 0.204, expert direction 0.365, n=624
  - bank-source tasks: DTW 1.644 (oracle 1.337, excess 0.307), exact 12.5%, near 38.2%, spearman 0.128, expert direction 0.233, n=424
- S0: DTW 1.537 (oracle 1.314, excess 0.223), exact 23.1%, near 54.2%, spearman 0.295, expert direction 0.311, n=624
  - bank-source tasks: DTW 1.588 (oracle 1.337, excess 0.251), exact 18.2%, near 50.5%, spearman 0.196, expert direction 0.178, n=424
- S1: DTW 1.536 (oracle 1.314, excess 0.222), exact 25.0%, near 54.8%, spearman 0.316, expert direction 0.308, n=624
  - bank-source tasks: DTW 1.591 (oracle 1.337, excess 0.254), exact 19.3%, near 50.5%, spearman 0.224, expert direction 0.170, n=424
- S2: DTW 1.539 (oracle 1.314, excess 0.226), exact 22.8%, near 52.6%, spearman 0.296, expert direction 0.331, n=624
  - bank-source tasks: DTW 1.591 (oracle 1.337, excess 0.254), exact 17.9%, near 49.1%, spearman 0.203, expert direction 0.203, n=424
- S2H: DTW 1.554 (oracle 1.314, excess 0.240), exact 18.4%, near 47.9%, spearman 0.262, expert direction 0.322, n=624
  - bank-source tasks: DTW 1.591 (oracle 1.337, excess 0.254), exact 14.4%, near 45.5%, spearman 0.172, expert direction 0.207, n=424
- S3: DTW 1.534 (oracle 1.314, excess 0.221), exact 20.5%, near 53.7%, spearman 0.320, expert direction 0.334, n=624
  - bank-source tasks: DTW 1.588 (oracle 1.337, excess 0.251), exact 15.1%, near 48.8%, spearman 0.221, expert direction 0.209, n=424

## unsteered_high

- direction: DTW 0.643 (oracle 0.442, excess 0.200), exact 12.5%, near 26.7%, spearman 0.109, expert direction 0.258, n=176
  - bank-source tasks: DTW 0.640 (oracle 0.429, excess 0.211), exact 10.7%, near 23.9%, spearman 0.083, expert direction 0.262, n=159
- S0: DTW 0.626 (oracle 0.442, excess 0.184), exact 17.0%, near 39.2%, spearman 0.122, expert direction 0.118, n=176
  - bank-source tasks: DTW 0.614 (oracle 0.429, excess 0.185), exact 13.8%, near 37.7%, spearman 0.141, expert direction 0.128, n=159
- S1: DTW 0.625 (oracle 0.442, excess 0.182), exact 21.6%, near 41.5%, spearman 0.150, expert direction 0.095, n=176
  - bank-source tasks: DTW 0.613 (oracle 0.429, excess 0.184), exact 18.9%, near 39.6%, spearman 0.168, expert direction 0.103, n=159
- S2: DTW 0.626 (oracle 0.442, excess 0.183), exact 12.5%, near 37.5%, spearman 0.177, expert direction 0.167, n=176
  - bank-source tasks: DTW 0.613 (oracle 0.429, excess 0.183), exact 9.4%, near 36.5%, spearman 0.204, expert direction 0.171, n=159
- S2H: DTW 0.622 (oracle 0.442, excess 0.180), exact 21.6%, near 43.2%, spearman 0.165, expert direction 0.141, n=176
  - bank-source tasks: DTW 0.607 (oracle 0.429, excess 0.178), exact 20.8%, near 44.0%, spearman 0.194, expert direction 0.174, n=159
- S3: DTW 0.625 (oracle 0.442, excess 0.183), exact 12.5%, near 38.6%, spearman 0.175, expert direction 0.173, n=176
  - bank-source tasks: DTW 0.612 (oracle 0.429, excess 0.183), exact 11.3%, near 37.7%, spearman 0.172, expert direction 0.179, n=159

## steered

- direction: DTW 2.044 (oracle 1.758, excess 0.286), exact 9.8%, near 44.4%, spearman 0.078, expert direction 0.166, n=1649
  - bank-source tasks: DTW 2.044 (oracle 1.758, excess 0.286), exact 9.8%, near 44.4%, spearman 0.078, expert direction 0.166, n=1649
- S0: DTW 2.012 (oracle 1.758, excess 0.254), exact 12.7%, near 49.4%, spearman 0.079, expert direction 0.108, n=1649
  - bank-source tasks: DTW 2.012 (oracle 1.758, excess 0.254), exact 12.7%, near 49.4%, spearman 0.079, expert direction 0.108, n=1649
- S1: DTW 2.007 (oracle 1.758, excess 0.248), exact 13.6%, near 51.4%, spearman 0.112, expert direction 0.110, n=1649
  - bank-source tasks: DTW 2.007 (oracle 1.758, excess 0.248), exact 13.6%, near 51.4%, spearman 0.112, expert direction 0.110, n=1649
- S2: DTW 2.010 (oracle 1.758, excess 0.252), exact 11.9%, near 49.2%, spearman 0.098, expert direction 0.131, n=1649
  - bank-source tasks: DTW 2.010 (oracle 1.758, excess 0.252), exact 11.9%, near 49.2%, spearman 0.098, expert direction 0.131, n=1649
- S2H: DTW 2.004 (oracle 1.758, excess 0.246), exact 11.5%, near 52.0%, spearman 0.062, expert direction 0.147, n=1649
  - bank-source tasks: DTW 2.004 (oracle 1.758, excess 0.246), exact 11.5%, near 52.0%, spearman 0.062, expert direction 0.147, n=1649
- S3: DTW 2.006 (oracle 1.758, excess 0.248), exact 11.6%, near 49.9%, spearman 0.111, expert direction 0.124, n=1649
  - bank-source tasks: DTW 2.006 (oracle 1.758, excess 0.248), exact 11.6%, near 49.9%, spearman 0.111, expert direction 0.124, n=1649

On the published windows the one-shot and the cached full prediction differ by mean squared error 0.0108 over 1080 queries.
