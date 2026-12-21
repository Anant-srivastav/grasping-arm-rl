# Learning to grasp on a laptop CPU: demonstrations, RL and a camera student

*Draft report (M5). Numbers marked **pending** come from runs still in progress; `scripts/make_figures.py` rebuilds every figure from the run logs.*

> **Built with an AI coding agent (Claude).** I chose the project, set the questions and direct the work; the agent wrote most of the code and ran the experiments. Every number below comes from a script and seed in this repository.

## 1. Question

For grasping on a laptop CPU, how do demonstrations (imitation learning) and reinforcement learning compare, and what does it take to go from a policy that sees the object's exact position to one that sees only a camera image?

## 2. Setup

| Item | Choice |
|---|---|
| Robot | Franka Panda with its parallel gripper (MuJoCo Menagerie), MuJoCo 4.2 |
| Action | 4 numbers at 20 Hz: move the fingertip point up to 3 cm in x, y, z, and open/close. Damped least-squares IK turns this into joint targets |
| Teacher observation | 32 numbers: joints, joint speeds, gripper width and command, hand and cube positions, cube speed, lift height, IK target offset |
| Student observation | 64x64 RGB-D image from a fixed camera + the arm's own state (22 numbers); never the cube's position |
| Success | Cube 10 cm above its start, between the closed fingertips, held for 1 s (6 s episodes) |
| Evaluation | 500 fixed test episodes (seed 12345), success with a 95% Wilson interval. Checkpoints are picked on separate validation episodes (seed 54321) |
| Compute | One laptop CPU (14 cores, shared with other jobs), PyTorch on CPU |

The scripted controller that records the demos succeeds in 97.8% of test episodes (96.1-98.8%). The camera student's teacher is a stateless version of it, so it can label any state the student reaches: 96.6% (94.6-97.9%).

## 3. Results

### 3.1 Behavior cloning works, but its result depends on the seed

![BC success vs number of demos](fig/bc_demos.png)

| Demos (env steps to collect) | Seed 0 | Seed 1 | Seed 2 |
|---|---|---|---|
| 50 (~2.7k) | 68.2% | - | - |
| 100 (~5.8k) | 84.0% | - | - |
| 200 (~10.8k) | 97.8% | 99.8% | 68.6% |
| 400 (~21.6k) | 53.6% | 98.4% | 85.4% |

From about 200 demos BC can match the scripted controller, yet the same data gives 54-100% depending on the training seed, with nearly identical validation losses. Offline imitation error does not predict closed-loop success: small mistakes lead to states the demos never covered.

### 3.2 Demos vs RL at equal environment steps — **pending**

BC (5 seeds), PPO from scratch and BC+PPO (3 seeds each, 10M env steps). Runner: `scripts/compare_m3.py`.

![Validation success vs env steps](fig/m3_curves.png)

Two fixes were needed before this comparison was fair:

- **Fine-tuning step size.** A cloned policy (98.5% on validation) fell to about 75% within 10 iterations of PPO fine-tuning. The adaptive learning rate's floor (1e-5) was too high for an action std of 0.1, and the actor's first updates ran at the critic's warm-up rate (3e-4). Lowering the floor to 1e-7 and starting the actor at 1e-6 kept it at 96-99.5%.

![Fine-tuning learning rate](fig/finetune_lr.png)

- **Reward hacking** (section 3.4) affects every PPO run, so both PPO methods train with episodes that continue past success.

### 3.3 A camera student matches its teacher

DAgger from the scripted teacher into the RGB-D student (seed 0, clean camera, 8 iterations, 25k labelled frames):

| Policy | Test success (500 episodes, 95% CI) |
|---|---|
| Teacher (sees the cube's position) | 96.6% (94.6-97.9%) |
| Student after iteration 0 (plain cloning) | 83% (100-episode check) |
| **Student, last iteration** | **96.2% (94.1-97.6%)** |

![DAgger success per iteration](fig/dagger_iters.png)

One DAgger round took the student from 83% to 98%. The student uses the image: the same network given blank images has a clearly higher held-out error (0.039 vs 0.027).

**BC vs DAgger with a noisy camera — pending.** Same data budget, clean and noisy camera (1 cm depth jitter, 5% dead depth pixels, RGB grain), and clean-trained models re-tested on the noisy camera, 3 seeds. Runner: `scripts/compare_noise.py`.

![BC vs DAgger, clean and noisy camera](fig/noise_cmp.png)

### 3.4 Domain randomization, and what it exposed

Each episode can draw a new cube size (3-5 cm), mass (20-300 g), friction (0.5-1.2), colour, lighting and a slightly moved camera.

**The simulated gripper was too weak.** With Menagerie's gripper the scripted expert fell from 96.6% to 28.4% when only the mass was randomized: the hand squeezes a 4 cm cube with about 1 N per finger and drops anything over about 120 g. A stiffness sweep picked 2000 N/m (19.5 N per finger); stiffer fingers sink into the cube and squeeze it out.

![Gripper stiffness sweep](fig/stiffness.png)

With the stronger gripper the expert succeeds in **100% (99.2-100%)** of fully randomized test episodes (18.2% with the original gripper).

**PPO learned to avoid succeeding.** Success ended the episode with a one-off +10, while holding the cube lifted pays up to 3.5 per step. PPO found it more rewarding never to finish the 1 s hold: it lifts the cube to 23-27 cm and dips it back under the 10 cm line just before the hold timer reaches success (final checkpoint on 20 scenes: longest hold 14-17 of the 20 steps needed, 6-7 crossings per episode, all 20 timed out). Meanwhile training return rose from 132 to 349 while training success fell from 10% to 1-7%. The best checkpoint scored 22.2% (18.8-26.0%) on the test set, with 76.6% timeouts. Training episodes now continue past success; evaluation is unchanged.

![Return rises while success falls](fig/reward_hacking.png)

**With the fix (run in progress):** validation success reaches 100% by 0.23M env steps and stays at 90-100% (one dip to 61%) over the first 1.3M steps. The test-set number comes when the run ends.

**Camera student on randomized scenes (run in progress):** much harder. Validation success climbs from 0% to a peak of 72% at iteration 4, then sits at 43-56% (100-episode checks, about ±10 points). The randomized teacher scores 100%, so the gap is the student's: varied sizes, colours, lighting and camera pose from a 64x64 image with a few thousand frames per iteration.

## 4. Lessons

The README lists 15, each from a real bug or result. The ones that matter beyond this project:

1. **Offline error does not predict closed-loop success** (3.1). Report closed-loop success over several seeds.
2. **Never choose a checkpoint with test episodes.** An early DAgger run picked its "best" iteration on part of the test set (99.2%); the last iteration, chosen blind, scored 96.2%.
3. **Check what the hardware can do before randomizing it** (3.4).
4. **If return rises while success falls, read the reward** (3.4).
5. **A tiny run proves the loop, not the method.** DAgger with 24 episodes per iteration gave 0%; with 160 teacher episodes the student reached 98%.

## 5. Limits (read before quoting any number)

- **Simulation only.** No real robot. The gripper was made 20x stiffer than Menagerie's model to hold realistic weights; that matches the real hand's force range, but contact physics in MuJoCo are still an approximation.
- **One object shape.** Cubes only; cylinders, yaw and unseen sizes are planned but not done.
- **The teacher is scripted, not learned**, for the camera student so far. A PPO teacher on randomized scenes is still training.
- **Single seed** for the main DAgger result (96.2%). The noisy-camera comparison adds 3 seeds.
- **Easy camera setting.** One cube, fixed camera, no clutter: plain BC from images already works here. DAgger's advantage has to be shown where BC breaks (noise, randomization, fewer demos).
- **CPU budget.** Runs are short by RL standards (10-20M steps), so PPO-from-scratch results show what is reachable on a laptop, not the method's limit.

## 6. Reproduce

```bash
uv run python -m unittest discover -s tests                 # 22 tests
uv run python -m scripts.eval_policy scripted               # scripted baseline
uv run python -m scripts.compare_m3                         # demos vs RL (many hours)
uv run python -m scripts.compare_noise                      # BC vs DAgger, noisy camera
uv run --with matplotlib python -m scripts.make_figures     # figures from the run logs
```
