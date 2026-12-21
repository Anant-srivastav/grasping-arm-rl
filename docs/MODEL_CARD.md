---
# Hugging Face model card (draft). Not uploaded. Pick the license before publishing:
# the repository has no LICENSE file yet; the Panda model it depends on is Apache-2.0.
license: mit
library_name: pytorch
tags:
  - robotics
  - reinforcement-learning
  - imitation-learning
  - dagger
  - mujoco
  - franka-panda
pipeline_tag: robotics
---

# Grasping camera student (Franka Panda, MuJoCo)

A small convolutional policy that picks up a cube with a simulated Franka Panda arm, from a 64x64 RGB-D camera image and the arm's own joint state. It was trained with DAgger from a scripted teacher that sees the cube's exact position.

> **Built with an AI coding agent (Claude).** Anant Srivastav chose the project and directed the work; the agent wrote most of the code and ran the training.

## Model

| Item | Value |
|---|---|
| Input | 64x64 RGB-D image (fixed 3/4 camera) + 22 arm-state numbers (joints, joint speeds, gripper width and command, hand position, IK target offset). No object position |
| Architecture | Conv encoder → spatial softmax (image keypoints), concatenated with normalised arm state → MLP |
| Output | 4 numbers in [-1, 1] at 20 Hz: fingertip move (x, y, z, up to 3 cm) and gripper open/close |
| Training | DAgger, 8 iterations, 25k labelled frames, teacher share β halved each iteration; MSE on the move + logistic loss on the gripper sign |
| Size / compute | Trains in about 30 minutes on a laptop CPU |
| Checkpoint | `runs/dagger_s0/latest.pt` (last iteration, 7) |

## Results

500 fixed test episodes (seed 12345), cube position randomized on the table, clean camera:

| Policy | Success (95% CI) |
|---|---|
| Scripted teacher | 96.6% (94.6-97.9%) |
| **This student** | **96.2% (94.1-97.6%)** |

All failures are timeouts (3.8%), none drops. The teacher's own timeouts were traced to cubes slipping in Menagerie's gripper (about 1 N per finger), which likely explains most of the student's.

## Intended use

Research and teaching: a small, reproducible example of teacher-student distillation for manipulation on CPU. Use the code in the repository to reproduce or extend it.

## Limits

- **Simulation only**, never run on a real robot. It is not safe to deploy on hardware.
- **One setting:** one 4 cm cube, fixed camera, plain lighting, no clutter. It will fail under other cameras, objects or scenes. A version trained on randomized scenes (sizes, masses, colours, lighting, camera pose) is in progress.
- **One training seed.** Results across 3 seeds and with camera noise are pending.
- The checkpoint was chosen as the last iteration, not the best on validation, because an earlier selection used test episodes (see the repository's lessons).

## How to reproduce

```bash
uv run python -m scripts.train_dagger --run runs/dagger_s0 --iters 8
```

The script tests its validation-selected checkpoint on the 500 test episodes (`test.json`). The 96.2% above is `latest.pt` tested the same way (`evaluate(..., pass_env=True)` with `StudentPolicy` from `scripts/train_dagger.py`); `scripts/eval_policy.py` loads only state-based policies.
