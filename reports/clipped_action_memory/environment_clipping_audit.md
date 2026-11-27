# Environment clipping audit

Meta-World is `/home/pqe-gandalf/miniforge3/envs/robot-memory/lib/python3.12/site-packages/metaworld/__init__.py` and Gymnasium is 1.4.0. The Sawyer action box is [-1.0, -1.0, -1.0, -1.0] to [1.0, 1.0, 1.0, 1.0]. `action_scale` is 0.01. Mocap workspace limits are [-0.5, 0.4, 0.05] to [0.5, 1.0, 0.5].

XYZ displacement commands are clipped inside `set_xyz_action` before they are scaled. The resulting mocap target is clipped again to the workspace. Gripper actuators are control-limited to [-1, 1]. The LeRobot wrapper does not clip. Passing an out-of-range command into `step` does not modify that array.

Stored commands therefore use `np.clip` on the four action-space dimensions. They do not use the workspace-limited mocap position.
