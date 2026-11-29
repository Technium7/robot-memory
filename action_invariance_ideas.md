1. Analytical Invariance (No Pretraining Needed)

Because Meta-World's action space is low-dimensional and strictly Cartesian, you can achieve exact SO(2) (planar rotation around the z-axis) or SO(3) invariance mathematically before passing actions into a standard MLP or Transformer:
• Object-Centric / Ego-Centric Frames. Transform the end-effector delta \((\Delta x, \Delta y, \Delta z)\) into the local coordinate frame of the target object or the gripper's current heading. Once expressed in a canonical local frame, the action vector is inherently invariant to global workspace rotations.
• Invariant Geometric Features. If you are encoding state-action pairs (s, a) for a critic or world model, encode the scalar magnitude \(\Vert{}(\Delta x, \Delta y)\Vert{}_2\), the vertical delta Δ z, the gripper action, and the dot/cross products between the action vector \((\Delta x, \Delta y)\) and the vector pointing from the gripper to the target object.

2. Equivariant Policy & Encoder Architectures

In robotic manipulation, pure rotation invariance on an action encoder destroys directional information—if the scene rotates by 90°, the robot's action must also rotate by 90° (SO(2) equivariance), whereas value functions or latent task embeddings should remain invariant.
• Equivariant Diffusion Policy (EquiDiff). Uses escnn (Steerable CNNs) to decompose 6-DoF/4-DoF control into irreducible representations of SO(2). You can extract its equivariant state-action backbone and pretrain it via behavior cloning across Meta-World's MT50 tasks.
• EquiBot. Uses SIM(3)-equivariant architectures (Vector Neurons) to process 3D point clouds and output equivariant velocity/delta actions. Its Vector Neuron MLP layers can serve as a drop-in equivariant action encoder.
• EquiVLA. Integrates rotationally equivariant projectors into pretrained Vision-Language-Action backbones so that spatial transformations in the visual input map directly to rotated action chunks.

3. Self-Supervised Pretraining on Meta-World Data

If you specifically need a pretrained latent action encoder (e.g., for latent world models, offline RL, or cross-embodiment transfer), you can pretrain one quickly using scripted policies already built into the Meta-World repository (metaworld/policies/):
• Data Generation. Roll out the built-in scripted experts across MT10 or MT50 to collect transitions \((o_t, a_t, o_{t+1})\). Apply random SO(2) rotations around the workspace center to the observations and action vectors during data loading.
• Inverse Dynamics Pretraining (LAPO-style). Train an encoder \(E(o_t, o_{t+1}) \rightarrow z_a\) to predict a latent action \(z_{a}\) from consecutive observations, paired with a forward dynamics decoder. By applying identical random SO(2) rotations to \(o_{t}\) and \(o_{t+1}\) while enforcing a contrastive or cosine-similarity loss on \(z_{a}\), the encoder learns a rotation-invariant latent act