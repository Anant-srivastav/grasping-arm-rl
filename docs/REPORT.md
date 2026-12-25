# Learning to grasp on a laptop CPU: demonstrations, RL and a camera student

*Test results behind these numbers are saved in [docs/results/](results/README.md); `scripts/make_figures.py` rebuilds every figure from the run logs.*

> **Built with an AI coding agent (Claude).** I chose the project, set the questions and direct the work; the agent wrote most of the code and ran the experiments. The experiments run from scripts and fixed seeds in this repository.

## Summary

- **Behavior cloning** from about 200 scripted demos can match the scripted controller (~98%), but the same data gives 54-100% depending on the training seed (3.1).
- **A camera student matches its teacher.** On fixed scenes, DAgger from a scripted teacher reaches 96.2% against the teacher's 96.6% (3.3). On randomized scenes, a student taught by the PPO network reaches **99.4%** against the teacher's 100%, and keeps **94.0%** with a noisy camera it never trained on (3.5).
- **Which teacher matters more than how much data.** The same student, on the same randomized scenes, scored 72.8%, 98.2% or 99.4% depending only on the teacher; a second seed gave 86.8% for the smooth scripted teacher and 99.0% for the PPO teacher (3.5).
- **PPO hacked its reward** on randomized scenes (22.2% test success while return rose); a training-only change fixed it, and the fixed PPO teacher scores **100%** (3.4).
- **Demos vs RL** (plain task): PPO from scratch reaches 100% on validation within 1M env steps (99.6% pooled on test); BC from 200 demos uses about 20-90x fewer steps but one seed in five lands near 68% (91.5% pooled); BC+PPO lifts that seed to 99.4% almost immediately and pools to 99.8% (3.2).
- **BC vs DAgger on fixed scenes** ties at 97-99% over 3 seeds, with or without camera noise (3.3). On randomized scenes they still tie on a clean camera (99.4% each), but DAgger keeps 94.0% under unseen camera noise against BC's 87.0% (3.5, one seed).
- **Rotated cubes:** a teacher with a turning wrist scores 99.6%. Its camera student did not work: 38.0% with a bug in the training loss, 66.2% once fixed, 45.0% with a smoother teacher. The best student without a wrist scores 91.4% (3.7).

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

The scripted controller that records the demos succeeds in 97.8% of test episodes (96.1-98.8%). The camera student's teacher is a stateless version of it, so it can label any state the student reaches: 96.6% (94.6-97.9%). On randomized scenes (3.5) the teacher can instead be the trained PPO network, which labels any state from the same privileged observation.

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

### 3.2 Demos vs RL at equal environment steps

Plain task, BC on 200 demos (5 seeds), PPO from scratch and BC+PPO (3 seeds each, 10M env steps). Runner: `scripts/compare_m3.py`.

| Method | Env steps | Test success per seed | Pooled (95% CI) | Mean episode length |
|---|---|---|---|---|
| BC, 200 demos | ~10.8k (the demos) | 97.8, 99.8, 68.6, 97.2, 94.2% | 91.5% (90.4-92.5%) | 47-49 steps |
| PPO from scratch | 10M | 100, 100, 98.8% | 99.6% (99.1-99.8%) | 37-40 steps |
| BC + PPO | 10M + demos | 100, 100, 99.4% | 99.8% (99.4-99.9%) | 46-57 steps |

- **PPO from scratch** reaches 100% on validation by 1M env steps on every seed (mean best: 57% by 0.25M, 70% by 0.5M). On this task RL needs minutes, not hours.
- **BC** needs about 20-90x fewer env steps but is a seed lottery: one seed in five lands at 68.6%.
- **BC + PPO** removes the lottery. From the weak BC seed (66.2% on validation), it was at 100% on validation by its first check, 0.05M env steps in, and finished at 99.4% on test. At 0.25M env steps BC+PPO's mean best validation is 99%, PPO's 57%.
- **Speed:** PPO's policies finish in 37-38 steps; BC+PPO keeps the demonstrator's slower pace (46-57), so fine-tuning fixed success, not speed.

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

**BC vs DAgger with a noisy camera (fixed scenes, 3 seeds, equal data).** Runner: `scripts/compare_noise.py`.

| Training camera → test camera | BC (per seed) | DAgger (per seed) |
|---|---|---|
| clean → clean | 97.7% (97.2, 98.6, 97.2) | 97.4% (99.2, 99.6, 93.4) |
| noisy → noisy | 98.9% (99.4, 99.8, 97.6) | 98.0% (99.0, 99.4, 95.6) |
| clean → noisy (never trained on noise) | 98.3% (98.2, 99.2, 97.4) | 97.7% (99.2, 99.6, 94.4) |

On fixed scenes the two methods tie (seed spread exceeds the gap) and camera noise costs nothing, even to models never trained on it. On randomized scenes (3.5) the same noise cost 5-24 points. So noise training only matters once the scene varies; for BC vs DAgger there, see 3.5.

![BC vs DAgger, clean and noisy camera](fig/noise_cmp.png)

### 3.4 Domain randomization, and what it exposed

Each episode can draw a new cube size (3-5 cm), mass (20-300 g), friction (0.5-1.2), colour, lighting and a slightly moved camera.

**The simulated gripper was too weak.** With Menagerie's gripper the scripted expert fell from 96.6% to 28.4% when only the mass was randomized: the hand squeezes a 4 cm cube with about 1 N per finger and drops anything over about 120 g. A stiffness sweep picked 2000 N/m (19.5 N per finger); stiffer fingers sink into the cube and squeeze it out.

![Gripper stiffness sweep](fig/stiffness.png)

With the stronger gripper the expert succeeds in **100% (99.2-100%)** of fully randomized test episodes (18.2% with the original gripper).

**PPO learned to avoid succeeding.** Success ended the episode with a one-off +10, while holding the cube lifted pays up to 3.5 per step. PPO found it more rewarding never to finish the 1 s hold: it lifts the cube to 23-27 cm and dips it back under the 10 cm line just before the hold timer reaches success (final checkpoint on 20 scenes: longest hold 14-17 of the 20 steps needed, 6-7 crossings per episode, all 20 timed out). Meanwhile training return rose from 132 to 349 while training success fell from 10% to 1-7%. The best checkpoint scored 22.2% (18.8-26.0%) on the test set, with 76.6% timeouts. Training episodes now continue past success; evaluation is unchanged.

![Return rises while success falls](fig/reward_hacking.png)

**With the fix:** validation success reached 100% at 0.23M env steps and stayed there or close over 20M steps (74% of later checks at 99% or more, mean 98.0%, worst 60.5%). The best checkpoint scores **100% (99.2-100%)** on the randomized test episodes, mean 38 steps, no drops or timeouts.

### 3.5 Camera student on randomized scenes: the teacher decides

The same DAgger student (10 iterations, 200 teacher episodes then 60 per iteration, 30-35k frames, seed 0) was trained on randomized scenes from three teachers. Each teacher succeeds in 100% of randomized test episodes; only their labels differ.

| Teacher | Clean camera | Noisy camera, never trained on | Last iteration, clean |
|---|---|---|---|
| Scripted, 8 mm switch | 72.8% (68.7-76.5%) | 57.8% (53.4-62.1%) | not tested |
| Scripted, smooth approach | 98.2% (96.6-99.1%) | 74.0% (70.0-77.7%) | 82.8% (79.2-85.9%) |
| **PPO network (3.4)** | **99.4% (98.3-99.8%)** | **94.0% (91.6-95.8%)** | **99.4% (98.3-99.8%)** |

500 test episodes each; clean and noisy columns use the checkpoint picked on validation episodes. Every failure in the table is a timeout: no student ever dropped the cube.

![Three teachers: validation per iteration, test clean vs noisy](fig/teachers.png)

**Training with the noisy camera** (seed 0): the PPO-taught student reaches 99.6% clean and 98.6% noisy, closing the noise gap at no clean cost. Training on a 50/50 mix of clean and noisy images did slightly better still: **100% clean, 99.6% noisy**, the best student in the project. The smooth-scripted student trained on noisy images gets 95.0% noisy but drops to 90.6% clean, and the 50/50 mix does not help it (88.8% noisy, 85.2% clean).

**BC vs DAgger on randomized scenes** (PPO teacher, same number of episodes, clean training camera, seed 0). Clean camera: 99.4% each. Unseen noise: BC 87.0% (83.8-89.7%), DAgger 94.0% (91.6-95.8%). BC also trained less steadily: its validation fell from 97% to 75% between two iterations, while DAgger's stayed at 96-99% from the fourth on. One seed each.

![The PPO-taught camera student on four randomized scenes in a row, not selected](student_ppo_rand.gif)

The four episodes above are the first four on render seed 0, none skipped; the corner shows the student's own 64x64 RGB and depth input.

With the noisy camera (corner: grainy colour, jittered depth with dead pixels), the same student picked up the cube in the first nine episodes on that seed, then failed the tenth:

| Noisy camera, first four episodes | Noisy camera, the first failure (episode 10) |
|---|---|
| ![](student_ppo_noisy.gif) | ![](student_ppo_noisy_fail.gif) |

In the failure, a small teal cube sits close to the robot's base, low-contrast against the blue floor and partly behind the arm. The hand stops beside it and never closes on it until the time limit. That matches the test numbers, where every failure is a timeout; one example does not show it is the main cause.

**The first student looked like it was overfitting, but it wasn't.** Its validation success peaked at 72% and then fell while training loss kept dropping. On a fixed dataset with held-out episodes, held-out loss stayed about three times the training loss from the first epoch, and random-shift augmentation barely helped. Splitting the error by action found it: nearly all of it was the vertical move, and 98% of that was during the approach with the gripper open. The scripted teacher went straight down when within 8 mm of the cube horizontally and back up otherwise. A 64x64 image from a moving camera cannot place the cube to 8 mm (a pixel is about 1 cm), so near the threshold the label is unpredictable from what the student sees. A teacher that lowers the hand gradually as it lines up (`expert_smooth`) cut held-out loss from 0.18-0.22 to 0.12-0.14 on the very same states, and the student from 72.8% to 98.2%.

**The PPO teacher was better still, and stable.** The smooth-scripted student peaked at iteration 3 (97% on validation) and then fell back to 73-87%; its last iteration scored only 82.8% on test. The PPO-taught student improved or held every iteration (3, 58, 93, 96, 97, 98, 99, 99, 99, 99%), so its last iteration is as good as its best. It also lost only 5 points to camera noise, against 24 for the smooth-scripted student. A likely reason, not yet tested: a network's actions change smoothly with the state everywhere, including the off-course states the student drives into, while the scripted rules still switch at a few thresholds. **Seed 1 confirms the ranking:** PPO-taught 99.0% clean and 90.6% noisy with the same steady climb (validation 4, 13, 88, 95, 99, 99, 100, 100, 99, 100%); smooth-scripted 86.8% clean and 60.2% noisy, again peaking and falling back. The scripted-taught student also varies much more between seeds (86.8-98.2% clean).

### 3.6 Held-out tests: new shapes, unseen sizes, shoves

Tested only, never trained on: upright cylinders, cubes smaller (2.5-3 cm) and larger (5-6 cm) than the 3-5 cm training range, and a single sideways shove per episode, either on the table before the grasp or while the object is held.

| 500 test episodes, randomized scenes | Scripted teacher (smooth) | PPO teacher | Student, PPO teacher | Student, smooth scripted teacher |
|---|---|---|---|---|
| Training conditions (3-5 cm cubes) | 100% | 100% | 99.4% | 98.2% |
| Cylinders | 100% | 100% | 93.2% (90.6-95.1%) | 84.8% (81.4-87.7%) |
| Small cubes, 2.5-3 cm | 99.4% | 100% | 94.0% (91.6-95.8%) | 92.0% (89.3-94.1%) |
| Large cubes, 5-6 cm | 100% | 100% | 98.4% (96.9-99.2%) | 89.8% (86.8-92.2%) |
| Shove on the table (0.7-1.2 m/s, step 5-15) | 99.8% | **91.8%** (89.1-93.9%) | **79.4%** (75.6-82.7%) | 84.6% (81.2-87.5%) |
| Shove while held (1-2 m/s, at 5 cm) | 100% | 98.4% | 90.2% (87.3-92.5%) | 90.8% (87.9-93.0%) |

The teachers barely notice new shapes and sizes; the camera students lose 2-15 points, and the PPO-taught student less than the scripted-taught one. Shoves on the table are the real weakness, and it begins with the PPO teacher (91.8% vs the scripted teacher's 99.8%): in its failures the gripper stays closed about twice as long, consistent with closing where the cube was and never retrying, a recovery it had no reason to learn when the cube never moved on its own. Its student loses more (79.4%). Fine-tuning the PPO teacher with random shoves made it worse (77.0% on table shoves and 93.8% on plain scenes at the end of 5M steps), with the adaptive learning rate climbing much as in the BC fine-tuning of 3.2. PPO trained from scratch with shoves in half its training episodes does fix it: its final checkpoint scores 98.0% on table shoves and 98.8% held, with 100% on plain scenes and 99-100% on the new shapes and sizes. Its validation-selected checkpoint did not (93.0%): validation, with mostly mild shoves, saturated at 100% by 0.92M steps and kept that early checkpoint. The 98.0% is the last checkpoint, tested after the selected one failed, so it is a single-run result; a validation set built from the hard case is the proper fix.

**A student from that teacher is a trade, not a fix.** Trained with shoves in half the episodes and the noisy camera, it scores 86.0% (82.7-88.8%) on table shoves, up from 79.4%, and 98.4% on plain scenes with either camera. But it drops to 85.8% on held shoves, 84.2% on small cubes, 96.0% on large ones and 73.4% (69.4-77.1%) on cylinders, from 90.2%, 94.0%, 98.4% and 93.2%. Its teacher handles all of these (98.8-100%), so the loss is in the distillation. The two students also differ in training camera, so the drop cannot be pinned on the shoves alone.

### 3.7 Rotated cubes and a turning wrist

Cubes turned by up to 45 degrees either way. Without a wrist the jaws square up most cubes as they close, but not near 45 degrees. A 5th action that turns the hand fixes that:

| Teacher, 500 test episodes, rotated cubes | Overall | Cubes turned 36-45° |
|---|---|---|
| Scripted teacher, no wrist | 96.2% (94.1-97.6%) | 81.6% |
| PPO teacher, no wrist | 93.8% (91.3-95.6%) | 74.8% |
| Scripted teacher, wrist | 99.8% (98.9-100%) | 99.0% |
| PPO teacher, wrist, first version, final checkpoint | 96.0% (93.9-97.4%) | 98.1% |
| PPO teacher, wrist, second version, final checkpoint | 98.0% (96.4-98.9%) | 96.2% |
| **PPO teacher, wrist, second version, picked on validation** | 99.6% (98.6-99.9%) | 99.0% |

The first PPO teacher with a wrist swung the hand straight to its limit even for barely turned cubes and stalled there (96.0% at its final checkpoint), because the reward never paid for lining up. Scaling the reaching reward by hand alignment, and a 50 degree limit instead of 60, fixed most of it. The no-wrist PPO teacher never trained on rotated cubes, so its row mixes no wrist with no practice.

**No camera student with a wrist worked.** On the same test, with a clean camera:

| Camera student, rotated cubes | Picked on validation | Last iteration |
|---|---|---|
| Wrist, loss bug | 38.0% (33.9-42.3%) | 21.4% (18.0-25.2%) |
| Wrist, bug fixed, PPO teacher | 66.2% (61.9-70.2%) | 69.4% (65.2-73.3%) |
| Wrist, bug fixed, smooth scripted teacher | 45.0% (40.7-49.4%) | 6.8% (4.9-9.4%) |
| **No wrist, never trained on rotated cubes** | **91.4% (88.6-93.6%)** | not tested |

The first run had a bug: the imitation loss skipped the new 5th output, whose saved weights are bit-identical to their random start. Fixing it helped but was not enough. The PPO teacher's jerky turning looked like the cause, so the student was retrained with the smooth scripted teacher, and did worse. Comparing turns explains it better: the scripted-taught student picks the turn direction at chance level (46-54% agreement with its teacher) and barely turns, so it does not read the cube's angle from the image. That teacher only goes all the way down once lined up, so the student learns to hover: 80 of its 107 timeouts in 200 episodes end with the hand open and more than 2 cm above the cube. Whether the 64x64 image lacks the angle or the network cannot extract it was not tested. One seed each.

## 4. Lessons

The README lists 19, each from a real bug or result. The ones that matter beyond this project:

1. **Offline error does not predict closed-loop success** (3.1). Report closed-loop success over several seeds.
2. **Never choose a checkpoint with test episodes.** An early DAgger run picked its "best" iteration on part of the test set (99.2%); the last iteration, chosen blind, scored 96.2%.
3. **Check what the hardware can do before randomizing it** (3.4).
4. **If return rises while success falls, read the reward** (3.4).
5. **A teacher must be imitable, not just correct** (3.5). A 100%-successful teacher whose decisions hinge on details the student cannot see caps the student; the error looked like overfitting until it was split by action and phase.
6. **A validation set that saturates cannot choose a checkpoint** (3.6). At 100%, the first checkpoint to get there wins, however much later training improves on the hard cases; validate on the condition you care about.
7. **A tiny run proves the loop, not the method.** DAgger with 24 episodes per iteration gave 0%; with 160 teacher episodes the student reached 98%.
8. **When you add an output, check that the loss sees it** (3.7). Training loss fell normally while one output was never trained; only the closed-loop score showed it.
9. **Check that the student can see it before teaching it** (3.7). The wrist needs the cube's angle, and the student never read it from the image.

## 5. Limits (read before quoting any number)

- **Simulation only.** No real robot. The gripper was made 20x stiffer than Menagerie's model to hold realistic weights; that matches the real hand's force range, but contact physics in MuJoCo are still an approximation.
- **Trained on cubes only.** Cylinders and unseen sizes are tested (3.6), not trained. Rotated cubes are solved for the teacher only; no camera student with a wrist beat the one without (3.7).
- **Few seeds** for the camera-student results: one for the fixed-scene result (3.3), two per teacher for the randomized-scene comparison (3.5), one for the held-out tests (3.6), for BC vs DAgger on randomized scenes (3.5) and for the wrist (3.7). The noisy-camera comparison on fixed scenes adds 3 seeds.
- **Noise training.** The noisy-camera numbers in the 3.5 table are for students that never saw noise. Trained on the noisy camera, the smooth-scripted student traded clean for noisy (98.2% → 90.6% clean, 74.0% → 95.0% noisy), while the PPO-taught student lost nothing (99.6% clean, 98.6% noisy). One seed each.
- **BC vs DAgger is only partly settled.** Three seeds on fixed scenes show a tie (3.3); the gap under noise on randomized scenes (3.5) rests on one seed.
- **CPU budget.** Runs are short by RL standards (10-20M steps), so PPO-from-scratch results show what is reachable on a laptop, not the method's limit.

## 6. Reproduce

```bash
uv run python -m unittest discover -s tests                 # 42 tests
uv run python -m scripts.eval_policy scripted               # scripted baseline
uv run python -m scripts.compare_m3                         # demos vs RL (many hours)
uv run python -m scripts.compare_noise                      # BC vs DAgger, noisy camera
uv run python -m scripts.train_ppo --run runs/ppo_m2_cs_s0 --cfg '{"rand": true}' --continue-success
uv run python -m scripts.train_dagger --run runs/dagger_m2_ppo_s0 --iters 10 --eps-first 200 \
    --eps-per-iter 60 --teacher runs/ppo_m2_cs_s0/best.pt --cfg '{"rand": true}'
uv run python -m scripts.eval_student runs/dagger_m2_ppo_s0/best.pt --cfg '{"rand": true}' \
    --noise '{"depth": 0.01, "dropout": 0.05, "rgb": 8.0}'   # student under camera noise
uv run python -m scripts.eval_teachers                      # teachers on held-out scenes, by cube angle
uv run python -m scripts.collect_results                    # gather runs/ into docs/results/tests.json
uv run --with matplotlib python -m scripts.make_figures --m4 runs   # figures from the run logs
```
