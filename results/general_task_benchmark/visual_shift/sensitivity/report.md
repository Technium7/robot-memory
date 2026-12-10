# Visual and physical sensitivity

Ten held-out tasks, about 200 frames from successful `retrieval_test` trajectories. PCA-8 and PCA-64 are the published fits. 960-D is the unnormalized pooled prefix. Cosine uses the L2-normalized vector. Euclidean distance is before that normalization. Memory is the nested expert-50 bank. Action differences are the mean absolute difference over the first 20 steps, split into xyz and gripper, after undoing action normalization. A free-joint object is moved in the joint and in the render. A slide or hinge object is translated in the render only, because a forward pass teleports some of those bodies.

| Representation | Condition | Cosine | Euclidean | Top-1 | Top-3 | Top-10 | Rank | Retrieved xyz | Retrieved gripper | Generated xyz | Generated gripper |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| pca8 | object_cyan | 0.9124 | 1.8828 | 0.084 | 0.132 | 0.218 | 37.0 | 0.2347 | 0.0000 | 0.1857 | 0.0192 |
| pca8 | object_magenta | 0.9093 | 1.8585 | 0.093 | 0.139 | 0.226 | 36.0 | 0.2151 | 0.0000 | 0.1734 | 0.0200 |
| pca8 | object_orange | 0.9269 | 1.8155 | 0.092 | 0.140 | 0.239 | 30.0 | 0.2091 | 0.0000 | 0.1964 | 0.0276 |
| pca8 | background | 0.9642 | 1.2575 | 0.091 | 0.171 | 0.298 | 19.0 | 0.1608 | 0.0000 | 0.0998 | 0.0153 |
| pca8 | lighting | 0.9913 | 0.6930 | 0.202 | 0.331 | 0.490 | 5.0 | 0.0819 | 0.0000 | 0.0544 | 0.0086 |
| pca8 | physical_5mm | 0.9992 | 0.1831 | 0.559 | 0.680 | 0.779 | 1.0 | 0.0000 | 0.0000 | 0.0165 | 0.0025 |
| pca8 | physical_10mm | 0.9976 | 0.3155 | 0.361 | 0.514 | 0.645 | 2.0 | 0.0267 | 0.0000 | 0.0294 | 0.0040 |
| pca8 | physical_20mm | 0.9935 | 0.5347 | 0.220 | 0.350 | 0.494 | 5.0 | 0.0835 | 0.0000 | 0.0499 | 0.0064 |
| pca8 | physical_40mm | 0.9813 | 0.8757 | 0.131 | 0.213 | 0.337 | 16.0 | 0.1551 | 0.0000 | 0.0926 | 0.0100 |
| pca64 | object_cyan | 0.8627 | 3.4517 | 0.112 | 0.178 | 0.275 | 19.0 | 0.1958 | 0.0000 | 0.1857 | 0.0192 |
| pca64 | object_magenta | 0.8649 | 3.3306 | 0.104 | 0.176 | 0.280 | 20.0 | 0.1597 | 0.0000 | 0.1734 | 0.0200 |
| pca64 | object_orange | 0.8613 | 3.4565 | 0.139 | 0.220 | 0.325 | 15.0 | 0.1304 | 0.0000 | 0.1964 | 0.0276 |
| pca64 | background | 0.9430 | 2.3805 | 0.160 | 0.272 | 0.415 | 8.0 | 0.1121 | 0.0000 | 0.0998 | 0.0153 |
| pca64 | lighting | 0.9828 | 1.3240 | 0.321 | 0.454 | 0.609 | 3.0 | 0.0251 | 0.0000 | 0.0544 | 0.0086 |
| pca64 | physical_5mm | 0.9986 | 0.3567 | 0.665 | 0.750 | 0.842 | 1.0 | 0.0000 | 0.0000 | 0.0165 | 0.0025 |
| pca64 | physical_10mm | 0.9960 | 0.6026 | 0.500 | 0.613 | 0.730 | 1.5 | 0.0000 | 0.0000 | 0.0294 | 0.0040 |
| pca64 | physical_20mm | 0.9905 | 0.9217 | 0.329 | 0.445 | 0.594 | 3.0 | 0.0284 | 0.0000 | 0.0499 | 0.0064 |
| pca64 | physical_40mm | 0.9768 | 1.5014 | 0.171 | 0.281 | 0.430 | 7.0 | 0.1171 | 0.0000 | 0.0926 | 0.0100 |
| full960 | object_cyan | 0.9814 | 4.6072 | 0.128 | 0.201 | 0.309 | 15.5 | 0.1420 | 0.0000 | 0.1857 | 0.0192 |
| full960 | object_magenta | 0.9803 | 4.7321 | 0.129 | 0.198 | 0.307 | 15.0 | 0.1396 | 0.0000 | 0.1734 | 0.0200 |
| full960 | object_orange | 0.9806 | 4.7027 | 0.185 | 0.250 | 0.360 | 10.5 | 0.1130 | 0.0000 | 0.1964 | 0.0276 |
| full960 | background | 0.9894 | 3.4801 | 0.189 | 0.313 | 0.462 | 6.0 | 0.0789 | 0.0000 | 0.0998 | 0.0153 |
| full960 | lighting | 0.9967 | 1.9481 | 0.390 | 0.529 | 0.664 | 2.0 | 0.0067 | 0.0000 | 0.0544 | 0.0086 |
| full960 | physical_5mm | 0.9997 | 0.5505 | 0.706 | 0.788 | 0.856 | 1.0 | 0.0000 | 0.0000 | 0.0165 | 0.0025 |
| full960 | physical_10mm | 0.9993 | 0.9178 | 0.541 | 0.655 | 0.754 | 1.0 | 0.0000 | 0.0000 | 0.0294 | 0.0040 |
| full960 | physical_20mm | 0.9983 | 1.3783 | 0.376 | 0.498 | 0.627 | 2.0 | 0.0182 | 0.0000 | 0.0499 | 0.0064 |
| full960 | physical_40mm | 0.9959 | 2.1327 | 0.214 | 0.327 | 0.462 | 6.0 | 0.1121 | 0.0000 | 0.0926 | 0.0100 |

Object-color rows: 5988 of 6000. A missing row is a frame where that color did not change the policy camera, so it was not scored. Physical moves were still scored on those frames.

## Visual-to-physical Euclidean ratio

| Representation | Displacement | Median ratio | Frames |
|---|---:|---:|---:|
| pca8 | 5 mm | 8.789 | 2000 |
| pca8 | 10 mm | 5.213 | 2000 |
| pca8 | 20 mm | 3.135 | 2000 |
| pca8 | 40 mm | 1.794 | 2000 |
| pca64 | 5 mm | 8.679 | 2000 |
| pca64 | 10 mm | 5.348 | 2000 |
| pca64 | 20 mm | 3.430 | 2000 |
| pca64 | 40 mm | 2.033 | 2000 |
| full960 | 5 mm | 7.744 | 2000 |
| full960 | 10 mm | 4.871 | 2000 |
| full960 | 20 mm | 3.184 | 2000 |
| full960 | 40 mm | 1.943 | 2000 |

