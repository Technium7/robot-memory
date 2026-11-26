# Geometric alignment of retrieved actions

Retrieved XYZ commands are displacements. The alignment tested here is one scale and one rotation per chunk,

`a_tilde_k = s R a_k`,

applied in environment command space and then normalized with the frozen policy statistics. The gripper command is copied. The rotation maps the retrieved chunk's net XYZ displacement onto the reference chunk's net XYZ displacement. The scale is the ratio of those two lengths, kept inside `[0.25, 4]`.

A chunk is left unchanged when either net displacement is below `1e-3` command units, or when the scale would leave that interval. The diagnostic records the scale, the angle, and the fraction of XYZ commands outside `[-1, 1]` before the environment clips them.

Modes are `none`, `scale`, `rotation`, and `both`. The reference can be the expert chunk, for an oracle diagnostic, or the VLA's own predicted chunk. Reversals are measured rather than hard-coded: a rotation near 180 degrees is a result, not a default for opposite-direction twins.

Unit tests cover a 90-degree scale-2 alignment, a stationary rejection, and a scale that is out of bounds.

Online, the reference is the expert chunk at the live state, retrieval is the cross-task oracle, the mask is the first 10 steps, and replanning stays every 50 steps. Eight tasks, 30 paired episodes, compared with the 33.8% frozen VLA.

| Alignment | Macro | Bootstrap 95% | Rescued | Lost |
|---|---:|---:|---:|---:|
| None (oracle `K = 10`) | 60.8% | 55.4–66.3% | 91 | 26 |
| Scale only | 59.2% | 53.8–65.0% | 90 | 29 |
| Rotation only | 63.3% | 57.9–69.2% | 94 | 23 |
| Rotation and scale | 64.2% | 58.3–70.0% | 91 | 18 |

Rotation-and-scale is the strongest of the four on stick-push (27/30) and matches the unaligned oracle on pick-place-wall (27/30). Coffee-push moves from 16/30 with no alignment to 20/30. Peg-insert-side moves from 4/30 to 11/30, which is still below the 12/30 base. The macro intervals overlap the unaligned oracle, so alignment does not by itself explain the transfer. It does remove most of the peg-insert loss that the raw short oracle had.
