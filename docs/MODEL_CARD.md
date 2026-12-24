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

A small convolutional policy that picks up a cube with a simulated Franka Panda arm, from a 64x64 RGB-D camera image and the arm's own joint state. It was trained with DAgger from a PPO teacher that sees the cube's exact position, on scenes with randomized cube size, mass, friction, colour, lighting and camera pose. Half of its training images came from a noisy camera, so it works with and without camera noise.

> **Built with an AI coding agent (Claude).** Anant Srivastav chose the project and directed the work; the agent wrote most of the code and ran the training.

## Model

| Item | Value |
|---|---|
| Input | 64x64 RGB-D image (3/4 view camera, pose jittered per episode) + 22 arm-state numbers (joints, joint speeds, gripper width and command, hand position, IK target offset). No object position |
| Architecture | Conv encoder → spatial softmax (image keypoints), concatenated with normalised arm state → MLP |
| Output | 4 numbers in [-1, 1] at 20 Hz: fingertip move (x, y, z, up to 3 cm) and gripper open/close |
| Teacher | PPO policy on the privileged state, trained 20M steps on randomized scenes; 100% (99.2-100%) on the test episodes |
| Training | DAgger, 10 iterations (200 teacher episodes, then 60 per iteration, about 30k labelled frames), teacher share β halved each iteration; half the parallel envs render with the noisy camera (`--noise-mix 0.5`); MSE on the move + logistic loss on the gripper sign |
| Compute | About 2 hours on a shared laptop CPU |
| Checkpoint | `runs/dagger_m2_ppo_mix_s0/best.pt` (picked on validation episodes, half clean and half noisy; validation was at 100% from iteration 6 on) |

## Results

500 fixed test episodes (seed 12345), randomized scenes (cube 3-5 cm, 20-300 g, friction 0.5-1.2, colour, lighting, camera pose):

| Policy | Clean camera | Noisy camera (never trained on) |
|---|---|---|
| PPO teacher (sees the cube's position) | 100% (99.2-100%) | - |
| **This student (50/50 clean/noisy training)** | **100% (99.2-100%)** | **99.6% (98.6-99.9%)** |
| Same recipe, clean camera only | 99.4% (98.3-99.8%) | 94.0% (91.6-95.8%) |
| Same recipe, noisy camera only | 99.6% (98.6-99.9%) | 98.6% (97.1-99.3%) |
| Clean-only student taught by a scripted controller | 98.2% (96.6-99.1%) | 74.0% (70.0-77.7%) |

Noisy camera: 1 cm Gaussian depth jitter, 5% dead depth pixels, RGB grain (σ = 8 of 255). The clean-only version was also tested on held-out conditions it never trained on (cylinders 93.2%, 2.5-3 cm cubes 94.0%, 5-6 cm cubes 98.4%, a shove on the table 79.4%); this checkpoint has not been tested on those. On cubes turned by up to 45 degrees, also never trained on, this checkpoint scores 91.4% (88.6-93.6%) with a clean camera.

## Intended use

Research and teaching: a small, reproducible example of teacher-student distillation for manipulation on CPU. Use the code in the repository to reproduce or extend it.

## Limits

- **Simulation only**, never run on a real robot. It is not safe to deploy on hardware.
- **One object, one table:** cubes only, one at a time, no clutter, camera pose moved only slightly. It will fail on other objects, scenes or camera placements.
- **One seed for this recipe.** The clean-only recipe was run on two seeds (99.4% and 99.0% clean).
- **Weak against shoves:** a cube pushed on the table before the grasp is a known failure of its PPO teacher; a student from a shove-trained teacher does better there (86.0% against 79.4%) but worse on cylinders and small cubes, so it is not a replacement.
- **Cubes turned close to 45 degrees** are harder: this policy cannot turn its wrist.

## How to reproduce

```bash
uv run python -m scripts.train_ppo --run runs/ppo_m2_cs_s0 --cfg '{"rand": true}' --continue-success
uv run python -m scripts.train_dagger --run runs/dagger_m2_ppo_mix_s0 --iters 10 --eps-first 200 \
    --eps-per-iter 60 --teacher runs/ppo_m2_cs_s0/best.pt --cfg '{"rand": true}' \
    --depth-noise 0.01 --dropout 0.05 --rgb-noise 8 --noise-mix 0.5
uv run python -m scripts.eval_student runs/dagger_m2_ppo_mix_s0/best.pt --cfg '{"rand": true}' \
    --noise '{"depth": 0.01, "dropout": 0.05, "rgb": 8.0}'
```

`train_dagger` writes the clean test result to `test.json`; `eval_student` tests any saved student, with or without camera noise.
