# Training

Both models were trained on the 42 source tasks. The eight diagnostic tasks contributed no queries, no gradients, and no selector candidates. Ten episodes per source task were held out of the gradient steps. Checkpoint selection used those held-out source episodes. Online-eval episodes were not used.

The query action during training is the cached VLA prediction on the demonstration state, recovered as expert minus residual. It is not a rollout-state intention. The memory action is the stored expert command. The online bank still contains the diagnostic-task memories, so retrieval is memory-held-out.

## Asymmetric compressor

The query tower reads the 960-dimensional VLM prefix and 16 predicted actions. The memory tower has separate weights and reads the prefix plus the first five expert actions. Both towers are 960 to 256 to 128 for the scene, a flattened action tower to 128, and a fusion tower to a 64-dimensional L2-normalized embedding. The loss is the cross-encoder contrastive loss on five-step expert DTW, with same-task and same-episode pairs removed. The action-distance temperature is the median training DTW, 1.944. The embedding temperature is 0.2.

Held-out cross-task retrieval DTW fell from 1.292 to 0.754 by epoch 15. That checkpoint is `results/oracle_distilled_selector/asymmetric/checkpoint.pt`. The memory bank re-encodes every published window, including the diagnostic tasks the encoder did not train on.

## Oracle-distilled selector

For each source-task query, the frozen cross-task compressor supplies its visual top-50. The scorer is an 8-to-64-to-1 network. Its inputs are the frozen cosine, five-step direction, an indicator that the direction is defined, time-aligned L2, displacement error, gripper error, and the two stationary flags. The target is a softmax over negative five-step expert DTW inside that shortlist.

On the held-out source queries, the scorer selects the shortlist oracle on 37.3% of windows. Its mean selected DTW is 0.612. Ranking the same shortlist by direction gives 0.768. The offline gain is on demonstration states from tasks the model trained on.
