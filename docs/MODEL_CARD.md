---
license: mit
library_name: pytorch
tags:
  - robotics
  - reinforcement-learning
  - imitation-learning
  - dagger
  - ppo
  - mujoco
  - franka-panda
pipeline_tag: robotics
---

# Grasping camera student (Franka Panda, MuJoCo)

A small policy (111k parameters) that picks up a cube with a **simulated** Franka Panda arm, using a 64x64 colour-and-depth image and the arm's own joint state. It never sees the cube's position. It was trained with DAgger from a PPO teacher that does.

![Four episodes in a row with the noisy camera; the inset is what the student sees](https://huggingface.co/ANANT786/grasping-arm-camera-student/resolve/main/demo.gif)

*Four episodes in a row with the noisy camera. The inset is the student's 64x64 view.*

> **Built with an AI coding agent (Claude).** Anant Srivastav chose the project and directed the work; the agent wrote most of the code and ran the training.

**Code:** [github.com/Anant-srivastav/grasping-arm-rl](https://github.com/Anant-srivastav/grasping-arm-rl) · **Report, with what failed and why:** [docs/REPORT.md](https://github.com/Anant-srivastav/grasping-arm-rl/blob/main/docs/REPORT.md)

## Files

| File | What it is |
|---|---|
| `student.safetensors` | The camera student |
| `teacher.safetensors` | The PPO teacher (actor and critic). It needs the cube's exact position |
| `example.py` | Downloads the student and tests it in simulation |

## Results

500 fixed test episodes on randomized scenes: cubes of 3-5 cm and 20-300 g, friction 0.5-1.2, random colour, lighting and camera position. Success means the cube is held 10 cm above its start for 1 second. Brackets are 95% confidence intervals.

| Policy | Clean camera | Noisy camera |
|---|---|---|
| PPO teacher (sees the cube's position) | 100% (99.2-100%) | no camera |
| **This student (trained on half clean, half noisy images)** | **100% (99.2-100%)** | **99.6% (98.6-99.9%)** |
| Same recipe, trained on clean images only | 99.4% (98.3-99.8%) | 94.0% (91.6-95.8%) |
| Same recipe, trained on noisy images only | 99.6% (98.6-99.9%) | 98.6% (97.1-99.3%) |
| Clean images only, taught by a hand-written controller | 98.2% (96.6-99.1%) | 74.0% (70.0-77.7%) |

Noisy camera: 1 cm depth jitter, 5% dead depth pixels, and colour grain. Only this student's weights are published here; the other rows are for comparison.

On cubes turned by up to 45 degrees, which it never trained on, this student scores 91.4% (88.6-93.6%) with a clean camera.

## Use it

```bash
git clone https://github.com/Anant-srivastav/grasping-arm-rl && cd grasping-arm-rl
curl -LO https://huggingface.co/ANANT786/grasping-arm-camera-student/resolve/main/example.py
uv run --with safetensors --with huggingface_hub python example.py           # 100 episodes, clean camera
uv run --with safetensors --with huggingface_hub python example.py --noisy
```

Add `--episodes 500` to repeat the full test above.

## Model

| Item | Value |
|---|---|
| Input | 64x64 colour-and-depth image, plus 22 arm-state numbers (joints, joint speeds, gripper width and command, hand position, target offset) |
| Network | Three convolutions, spatial softmax (32 image keypoints), then a 2-layer MLP |
| Output | 4 numbers in [-1, 1] at 20 Hz: hand movement in x, y, z (up to 3 cm) and gripper open/close |
| Teacher | PPO on randomized scenes. The checkpoint, picked on separate validation episodes, comes from step 230,400 of a 20M-step run |
| Training | DAgger, 10 iterations, about 30k labelled frames. The checkpoint was picked on separate validation episodes |

## Limits

- **Simulation only.** It has never run on a real robot and is not safe to use on one.
- **One cube, one table**, no clutter, and only small camera movements. Expect it to fail on other scenes.
- **One training seed for this recipe.** The version trained on clean images was run with two seeds (99.4% and 99.0% clean).
- **Pushes are a known weak spot.** The clean-image version fell to 79.4% when the cube was shoved on the table before the grasp. This student was not tested on that, or on cylinders and unseen cube sizes.
- **It cannot turn its wrist.** A version with a turning wrist did worse on rotated cubes (66.2%), because it never learned to read the cube's angle from the image.

## Licence

MIT for the code and weights. The Panda robot model in the GitHub repository comes from MuJoCo Menagerie (Apache-2.0).
