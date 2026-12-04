# Adaptive and similarity-constrained shortlists

Adaptive size is `min(50, max(1, ceil(rho * N_w)))`. The similarity shortlist keeps windows within `delta` of the best prefix cosine, always keeps that best window, and caps the list at 50. Both then use the same five-step direction reranking, prefix 5, and memory weight 0.5.

Prefix cosines are tightly concentrated, so the logged shortlist size is the measurement that says whether a threshold actually filtered the bank. A dash means the cell is unfinished.

## Adaptive fraction

| Method | rho | N=1 | N=5 | N=20 |
|---|---:|---:|---:|---:|
| KA_0p01 | 0.01 | 53.8% | 54.6% | 59.6% |
| KA_0p05 | 0.05 | 53.3% | 57.1% | 57.9% |
| KA_0p1 | 0.1 | 55.0% | 58.3% | 59.6% |
| KA_0p2 | 0.2 | 49.2% | 56.7% | 58.3% |

## Similarity band

| Method | delta | N=1 | N=5 | N=20 |
|---|---:|---:|---:|---:|
| KS_0p005 | 0.005 | 55.0% | 52.9% | 58.3% |
| KS_0p01 | 0.01 | 55.4% | 53.3% | 55.4% |
| KS_0p02 | 0.02 | 56.2% | 53.3% | 55.4% |
| KS_0p05 | 0.05 | 57.9% | 59.2% | 57.5% |

## Logged shortlist sizes

Uncapped size is the number of windows inside the similarity band before the cap of 50. Adaptive methods have no separate cap count; their shortlist is the formula.

| Method | N | Eligible | Shortlist | Uncapped | Fraction |
|---|---:|---:|---:|---:|---:|
| KA_0p01 | 1 | 17.2 | 1.0 | 1.0 | 8.3% |
| KA_0p01 | 5 | 85.4 | 1.2 | 1.0 | 2.0% |
| KA_0p01 | 20 | 315.9 | 3.9 | 3.0 | 1.4% |
| KA_0p05 | 1 | 17.1 | 1.2 | 1.0 | 8.3% |
| KA_0p05 | 5 | 83.2 | 4.5 | 3.0 | 5.9% |
| KA_0p05 | 20 | 305.7 | 15.9 | 11.0 | 5.2% |
| KA_0p1 | 1 | 16.9 | 2.0 | 2.0 | 16.7% |
| KA_0p1 | 5 | 83.4 | 8.8 | 6.0 | 11.8% |
| KA_0p1 | 20 | 306.5 | 31.1 | 22.0 | 10.4% |
| KA_0p2 | 1 | 17.0 | 3.8 | 3.0 | 25.0% |
| KA_0p2 | 5 | 83.9 | 17.4 | 11.0 | 21.6% |
| KA_0p2 | 20 | 308.8 | 46.7 | 43.0 | 20.4% |
| KS_0p005 | 1 | 17.2 | 1.4 | 1.0 | 8.3% |
| KS_0p005 | 5 | 85.8 | 2.8 | 1.0 | 2.0% |
| KS_0p005 | 20 | 305.5 | 5.3 | 2.1 | 1.0% |
| KS_0p01 | 1 | 17.2 | 1.8 | 1.0 | 8.7% |
| KS_0p01 | 5 | 84.8 | 4.9 | 1.4 | 2.7% |
| KS_0p01 | 20 | 309.7 | 11.0 | 3.8 | 1.8% |
| KS_0p02 | 1 | 17.4 | 2.7 | 1.0 | 8.7% |
| KS_0p02 | 5 | 84.7 | 8.8 | 2.0 | 3.8% |
| KS_0p02 | 20 | 311.3 | 22.6 | 9.4 | 4.4% |
| KS_0p05 | 1 | 17.3 | 4.7 | 2.3 | 19.0% |
| KS_0p05 | 5 | 84.8 | 19.4 | 7.8 | 15.3% |
| KS_0p05 | 20 | 314.4 | 41.1 | 27.7 | 13.1% |
