# Grasping arm RL

A simulated Franka Panda arm learns to pick up objects in MuJoCo on a laptop CPU. The project compares learning from demonstrations with reinforcement learning, then distils a camera-only student from a privileged teacher. It follows on from [go1-locomotion-rl](https://github.com/Anant-srivastav/go1-locomotion-rl).

> **Built with an AI coding agent (Claude).** I chose the project and direct the work; the agent wrote most of the code.

Plan and milestones: [PLAN.md](PLAN.md). Write-up: [docs/REPORT.md](docs/REPORT.md); model on Hugging Face: [grasping-arm-camera-student](https://huggingface.co/ANANT786/grasping-arm-camera-student) ([model card](docs/MODEL_CARD.md)). Every saved test result: [docs/results/](docs/results/README.md).

**Status:** finished. One thing did not work: a camera student with a turning wrist, even after a loss bug was fixed and it was retrained with two different teachers ([below](#rotated-cubes-and-a-turning-wrist)).

**Main result:** on randomized scenes, a camera-only student taught by a PPO teacher picks up the cube in **99.4%** of 500 test episodes (teacher: 100%), and **94.0%** with a noisy camera it never trained on. Trained on half clean, half noisy images it reaches **100%** and **99.6%**. The same student taught by a hand-written controller scored 72.8% at first; [report, section 3.5](docs/REPORT.md#35-camera-student-on-randomized-scenes-the-teacher-decides).

![Three teachers](docs/fig/teachers.png)

| Scripted expert, randomized scenes | Camera student (PPO teacher), randomized scenes, 4 episodes in a row | PPO reward hack: never finishes the hold |
|---|---|---|
| ![](docs/expert_rand.gif) | ![](docs/student_ppo_rand.gif) | ![](docs/ppo_hover.gif) |

## M0: environment and scripted grasp (done)

| Check | Result | How to reproduce |
|---|---|---|
| Scripted grasp, no noise | 98.5% success (400 episodes) | `uv run python -m scripts.smoke --episodes 400 --no-camera` |
| Scripted grasp, noisy approach (demo setting) | 98.0% success (401 episodes) | add `--noise 0.3` |
| Scripted grasp, fixed 500-episode test set | 97.8% (96.1-98.8%) | `uv run python -m scripts.eval_policy scripted` |
| Simulation speed | ~2,400 control steps/s, one process | same smoke command |
| 64x64 depth camera | ~500-570 frames/s | `uv run python -m scripts.smoke` |

Success means the cube is 10 cm above its start, between the fingertips with the gripper closed on it, for 1 s. The test suite (42 tests, `uv run python -m unittest discover -s tests`) includes "random actions never count as success".

## M2: domain randomization (done)

Each episode draws a new cube size, mass, friction and colour, new lighting, and a slightly moved camera (`RAND_FULL` in `grasp/env.py`). Turn it on with `cfg={"rand": True}`, or name a subset: `{"rand": {"colour": True}}`. Off by default: a check confirmed the code reproduces the earlier version exactly (300 steps x 4 copies, every observation and reward identical).

![16 randomized episodes from the student's camera](docs/m2_randomized_views.png)

**The gripper had to change.** First try with Menagerie's gripper, privileged expert, 500 test episodes:

| Randomized | Expert success |
|---|---|
| nothing | 96.6% |
| colour / light / camera (each alone) | 95.6-96.8% (no physical change, as expected) |
| friction 0.5-1.2 | 96.0% |
| size, 3-5 cm cubes | 78.4% |
| mass, 20-200 g | **28.4%** |

Heavy cubes were grasped but slid out when lifted (0% over 120 g), and small cubes slipped. Menagerie's Panda hand is a soft position controller (100 N/m on the finger tendon): it squeezes a 4 cm cube with about **1 N per finger**, and smaller cubes with less. The real Franka Hand grips with up to 70 N.

**Stronger gripper (`STRONG_GRIP`, used automatically with randomization).** Measured on 4 cm cubes, expert at full lift speed:

| Finger stiffness | Squeeze per finger | 100 g | 300 g | 500 g | 3 cm cube, 200 g |
|---|---|---|---|---|---|
| 100 N/m (Menagerie) | 1.0 N | 2% | 0% | 0% | 0% |
| 500 N/m | 4.9 N | 100% | 94% | 10% | 67% |
| 1000 N/m | 9.8 N | 100% | 100% | 96% | 100% |
| **2000 N/m (chosen)** | **19.5 N** | 100% | 100% | 100% | 100% |
| 4000 N/m | 37.8 N | 92% | 62% | 100% | 29% |

4000 N/m is too stiff: the fingers sink 2 mm into the cube and squeeze it out. At 2000 N/m (force limit 140 N, the real hand's peak) the expert held 3 cm cubes up to 750 g on a slippery surface (96%). The weight range is 20-300 g, a wide margin. The finger damping scales with the stiffness, so closing takes about as long as before.

| Expert, 500 test episodes, full randomization (3-5 cm, 20-300 g, friction 0.5-1.2, colour, light, camera) | Success (95% CI) |
|---|---|
| Menagerie gripper | 18.2% (15.1-21.8%) |
| **Stronger gripper** | **100% (99.2-100%)** |
| Stronger gripper, no randomization | 100% (99.2-100%) |

This also explains the 3.4% timeouts of the M0-M4 teacher: cubes slipping out of the weak grip during the lift. Those milestones keep the original gripper, so their results stand; the slower teacher lift tried first (`cfg["expert_lift"]`) is kept as an option but is no longer needed.

The DAgger script takes the same config: `--cfg '{"rand": true}'`.

### Camera student on randomized scenes: the teacher was unlearnable, not the student overfitting

First DAgger run (`--cfg '{"rand": true}'`, 10 iterations, 48k frames): validation success peaked at 72% (iteration 4), then sat at 43-59% while training loss kept falling. Its best iteration scored **72.8% (68.7-76.5%)** on the 500 test episodes; the teacher scores 100%.

It looked like overfitting, so I measured it. On a fixed dataset (18k frames) with a held-out set of separate episodes, training loss halved while held-out loss stayed near 0.20, three times higher, from the first epoch. Random-shift augmentation (DrQ) helped only a little (best held-out 0.184 vs 0.192). Splitting the held-out error by action showed where it was: **the vertical move carried almost all of it, and 98% of that was during the approach with the gripper open**. Closing and lifting were learned fine.

The teacher's approach rule was the cause: within 8 mm of the cube horizontally it went straight down, otherwise back up to 8 cm above. Once the camera moves, a 64x64 image cannot place the cube to 8 mm (a pixel is about 1 cm there), so near the threshold the student cannot tell up from down, and it dithers until timeout. `expert_smooth` lowers the hand gradually as it lines up (fully down within 5 mm, 8 cm up beyond 2 cm). The teacher still scores 100% (99.2-100%) on randomized test episodes. On the same held-out states, only the labels changed:

| Teacher labels | Held-out loss (epochs 3-30) |
|---|---|
| Original (8 mm switch) | 0.184-0.219 |
| **Smooth approach** | **0.122-0.136** |

Rerun with the smooth teacher (`runs/dagger_m2_smooth_s0`): **98.2% (96.6-99.1%)**, up from 72.8%.

### PPO teacher on randomized scenes: reward hacking found

The first PPO run on randomized scenes (1.77M steps) learned to avoid succeeding. Success ended the episode with +10 once, but holding the cube lifted pays up to 3.5 every step, so a policy earned more by never completing the 1 s hold. It lifts the cube to 23-27 cm and dips it back under the 10 cm line just before the hold would count: the final checkpoint, on 20 scenes, held at most 14-17 steps (success needs 20), with 6-7 crossings of the line per episode, and every episode timed out ([video](docs/ppo_hover.gif)). Training return rose from 132 to 349 while training success fell from 10% to 1-7%. The run was stopped; its best checkpoint (picked on the validation seed) scored **22.2% (18.8-26.0%)** on the 500 test episodes, with 76.6% timeouts.

Fix: `--continue-success` keeps training episodes going after success, so holding above the line keeps paying, and the +10 is paid once. Evaluation still ends at success, so test numbers stay comparable. Run: `runs/ppo_m2_cs_s0`, 20M steps. Validation success reached 100% at 0.23M steps and stayed there or near it: 74% of the later checks scored at least 99%, the mean was 98.0%, and the worst was 60.5%. The best checkpoint scored **100% (99.2-100%)** on the 500 test episodes, with no drops or timeouts and a mean of 38 steps per episode, against 22.2% before the fix.

### Held-out tests: cylinders, unseen sizes, shoves

None of these were seen in training. They are opt-in test conditions (`cfg["rand_extra"]` for cylinders and size ranges, `cfg["shove"]` for pushes), so every trained policy keeps the scenes it learned on. Cylinders stand upright with diameter = height, so the same grasp check applies. A table shove adds a random sideways velocity once, before the grasp (it slides the cube about 3-9 cm); a held shove pushes the object once when it is grasped and 5 cm up.

| 500 test episodes, randomized scenes | Scripted teacher (smooth) | PPO teacher | Student, PPO teacher | Student, smooth scripted teacher |
|---|---|---|---|---|
| Training conditions (3-5 cm cubes) | 100% | 100% | 99.4% | 98.2% |
| Cylinders | 100% | 100% | 93.2% (90.6-95.1%) | 84.8% (81.4-87.7%) |
| Small cubes, 2.5-3 cm | 99.4% | 100% | 94.0% (91.6-95.8%) | 92.0% (89.3-94.1%) |
| Large cubes, 5-6 cm | 100% | 100% | 98.4% (96.9-99.2%) | 89.8% (86.8-92.2%) |
| Shove on the table (0.7-1.2 m/s, step 5-15) | 99.8% | **91.8%** (89.1-93.9%) | **79.4%** (75.6-82.7%) | 84.6% (81.2-87.5%) |
| Shove while held (1-2 m/s, at 5 cm) | 100% | 98.4% | 90.2% (87.3-92.5%) | 90.8% (87.9-93.0%) |

- **The teachers transfer almost perfectly** to the new shapes and sizes, since they see the object's exact position.
- **The camera students lose 2-15 points on new shapes and sizes.** The PPO-taught student holds up better on every one of them (93-98% vs 85-92%). Cylinders were the only condition where objects ended up out of reach (2-3.6% of episodes: a knocked cylinder rolls).
- **Shoves on the table are the weak spot, and it starts with the PPO teacher.** The scripted teacher has an explicit "missed: open and go back above it" rule and scores 99.8%. The PPO teacher never saw the cube move on its own during training: its failures come mostly from early shoves (steps 6-8), and in failed episodes the gripper stays shut about twice as long (60 vs 29 steps), as if closing where the cube used to be and not retrying. Its student inherits that and loses more (79.4%). **A first fix failed.** Fine-tuning the PPO teacher for 5M steps with random shoves in half the training episodes (`runs/ppo_m2_shove_s0`, from the 100% checkpoint, action std 0.1, learning rate starting at 3e-5) made it worse, not better: validation under shoves drifted from about 100% to about 90%, and the final checkpoint scored 77.0% on table shoves and 93.8% on plain scenes (from 91.8% and 100%). The adaptive learning rate climbed to about 2e-4 within a few iterations, the same kind of damage as the BC fine-tuning in M3. The checkpoint picked on validation is essentially the starting policy (90.0% on table shoves). **Training from scratch with shoves works** (`runs/ppo_m2_shovefs_s0`, 10M steps, a shove in half the training episodes at a random step 3-60, 0.3-1.5 m/s). Its final checkpoint:

| PPO teacher, 500 test episodes | Table shove | Held shove | Plain | Cylinders | 2.5-3 cm | 5-6 cm |
|---|---|---|---|---|---|---|
| Original (no shoves in training) | 91.8% | 98.4% | 100% | 100% | 100% | 100% |
| **Shoves in training, final checkpoint** | **98.0% (96.4-98.9%)** | **98.8%** | 100% | 99.4% | 99.0% | 100% |

**But checkpoint selection failed here, and how this number was chosen matters.** Validation used the training shoves (half the episodes, mostly mild), reached 100% at 0.92M steps, and stayed at 98-100% for most of the run, so the "best" checkpoint was that early one and was never replaced. It scored only 93.0% on table shoves (95.6% held). I then tested the final checkpoint, which is the rule the earlier DAgger runs used when selection was not trusted; but it was tested after seeing the selected one fail, so treat 98.0% as one run's last-checkpoint result, not a selected one. The fix for future runs is a validation set that contains the hard case (strong table shoves every episode), so it does not saturate.

### Rotated cubes and a turning wrist

So far every cube was square to the gripper. `cfg["yaw"]` turns each one by up to 45 degrees either way. Without a wrist the closing jaws square up most cubes by themselves, until the turn gets close to 45 degrees. `cfg["wrist"]` adds a 5th action that turns the hand (up to 10 degrees per step). The teacher also sees the cube's angle relative to the hand; the student sees only its own hand angle.

| 500 test episodes, rotated cubes | Overall | 0-9° | 9-18° | 18-27° | 27-36° | 36-45° |
|---|---|---|---|---|---|---|
| Scripted teacher, no wrist | 96.2% (94.1-97.6%) | 100% | 100% | 100% | 100% | 81.6% |
| PPO teacher, no wrist | 93.8% (91.3-95.6%) | 100% | 100% | 100% | 97.1% | 74.8% |
| Scripted teacher, wrist | 99.8% (98.9-100%) | 100% | 100% | 100% | 100% | 99.0% |
| PPO teacher, wrist, first version, final checkpoint | 96.0% (93.9-97.4%) | 97.6% | 91.4% | 95.0% | 98.1% | 98.1% |
| PPO teacher, wrist, second version, final checkpoint | 98.0% (96.4-98.9%) | 97.7% | 97.0% | 100% | 99.1% | 96.2% |
| **PPO teacher, wrist, second version, picked on validation** | 99.6% (98.6-99.9%) | 100% | 99.0% | 100% | 100% | 99.0% |

- **The first wrist teacher (`runs/ppo_m2_wrist_s0`) fixed the hard angles but stalled on the easy ones.** Traces of failed episodes showed it swinging the hand straight to the 60 degree limit, even for a cube turned 6 degrees, and sticking there. The reward never paid for lining up. The second (`runs/ppo_m2_wrist2_s0`) scales the reaching reward by how well the hand is lined up and limits the wrist to 50 degrees.
- **Its checkpoint picked on validation scores 99.6%; the final one 98.0%.** The student below was taught by the final one, a rule fixed before testing.
- The no-wrist PPO teacher never trained on rotated cubes, so its row mixes two differences: no wrist, and no practice.

**The first wrist camera student failed because of a bug.** The imitation loss compared the three movement outputs and the gripper, and skipped the new 5th one. The turn output was never trained: its weights in the saved network (`runs/dagger_m2_wrist_mix_s0`) are bit-identical to their random starting values. The loss now covers every output, a test checks that each one gets a gradient, and 4-action students are unaffected (same loss, checked).

**Fixing the bug was not enough.** Retrained the same way, with half clean and half noisy images (`runs/dagger_m2_wrist_mix2_s0`), the student improved a lot but still lost clearly to the student without a wrist:

| Camera student, 500 test episodes, rotated cubes | Clean camera | Noisy camera |
|---|---|---|
| Wrist, with the loss bug, picked on validation | 38.0% (33.9-42.3%) | 29.2% (25.4-33.3%) |
| Wrist, with the loss bug, last iteration | 21.4% (18.0-25.2%) | 23.8% (20.3-27.7%) |
| Wrist, bug fixed, PPO teacher, picked on validation | 66.2% (61.9-70.2%) | 63.2% (58.9-67.3%) |
| Wrist, bug fixed, PPO teacher, last iteration | 69.4% (65.2-73.3%) | 63.4% (59.1-67.5%) |
| Wrist, bug fixed, smooth scripted teacher, picked on validation | 45.0% (40.7-49.4%) | 42.4% (38.1-46.8%) |
| Wrist, bug fixed, smooth scripted teacher, last iteration | 6.8% (4.9-9.4%) | 6.0% (4.2-8.4%) |
| Without a wrist, never trained on rotated cubes (`runs/dagger_m2_ppo_mix_s0`) | **91.4% (88.6-93.6%)** | not tested |

**First guess: the PPO teacher is too jerky to copy. Tested, and not the main problem.** That teacher turns the wrist at close to full speed (0.88-0.94 of the maximum on average) even when nearly lined up, and its turn command jumps by more than 0.5 (on a -1 to 1 scale) on 46% of steps, against 7% for the scripted wrist teacher (`scripts/teacher_smoothness.py`). So the student was retrained with the smooth scripted teacher, which scores 99.8% itself (`runs/dagger_m2_wrist_smooth_mix_s0`). It did worse: 45.0%, falling to 6.8% by the last iteration.

**What the failures show: the student does not read the cube's angle from the image.** `scripts/diagnose_wrist.py` replays test episodes and compares the student's turn with the teacher's:

| Student | Turns the same way as its teacher | Average turn, student vs teacher (cubes 9-45° out of line) | How it times out |
|---|---|---|---|
| PPO teacher, picked on validation (500 episodes) | 66-75% | 0.55-0.59 vs 0.89-0.94 | hand typically 4 cm to the side, 16° out of line |
| Smooth scripted teacher, picked on validation (200 episodes) | 46-54%, chance | 0.10-0.14 vs 0.99-1.00 | 80 of 107 still open and more than 2 cm above the cube |
| Smooth scripted teacher, last iteration (200 episodes) | 47-52%, chance | 0.13-0.18 vs 0.99-1.00 | 175 of 179 still open and more than 2 cm above the cube |

With the scripted teacher the student barely turns, and picks the direction no better than a coin flip. That teacher also only goes all the way down once the hand is lined up, so a student that cannot line up learns to hover. That fits the collapse: each round of DAgger adds more hovering examples. Not tested: whether the 64x64 image lacks the angle, or this small network cannot extract it. A direct check would be to train the same network to predict only the cube's angle.

**Use the no-wrist student on rotated cubes.** The closing jaws square up most cubes without anyone seeing the angle. One seed for each wrist student.

## M4: camera student with DAgger (done on fixed and randomized scenes)

**Result (seed 0, clean camera, 8 iterations, 25k labelled frames):** the camera student matches its privileged teacher.

| Policy | Sees | Test success (500 episodes, 95% CI) |
|---|---|---|
| Teacher (stateless expert) | exact cube position | 96.6% (94.6-97.9%) |
| Student after iteration 0 (plain cloning, 7k frames) | camera + arm state | 83% on 100 episodes (74-89%) |
| **Student, last iteration** (not selected) | camera + arm state | **96.2% (94.1-97.6%)** |
| Student, "best" iteration (2) | camera + arm state | 99.2% (98.0-99.7%), *optimistic: see below* |

Per-iteration success on 100 episodes: 83, 98, 100, 93, 92, 93, 96, 95%. One DAgger round took the student from 83% to 98%; after that it stays in the low-to-high 90s, which is within the noise of 100-episode checks.

**Caveat, found and fixed:** in this run the "best" iteration was picked with episodes that were also part of the 500-episode test set, so 99.2% is slightly optimistic. Training now picks checkpoints on separate validation episodes (`VAL_SEED`), in both DAgger and PPO. The honest number for this run is the last iteration's **96.2%**.

### Student from the M2 PPO teacher

The plan's M4 is DAgger from the M2 teacher. The M2 PPO network now scores 100% on randomized scenes, so `--teacher runs/ppo_m2_cs_s0/best.pt` makes it the labeller in place of the scripted expert (its mean action, clipped to [-1, 1]). Run: `runs/dagger_m2_ppo_s0`, randomized scenes, the same settings as the smooth-scripted-teacher rerun (10 iterations, 200 + 60 episodes per iteration), so the two teachers compare directly.

**Result:** the best iteration (6, picked on validation episodes) scored **99.4% (98.3-99.8%)** on the 500 randomized test episodes, mean 38 steps, 0.6% timeouts. That matches the 100% teacher within the interval.

| Teacher (randomized scenes, seed 0) | Student test success | Validation success per iteration |
|---|---|---|
| Scripted, 8 mm switch | 72.8% (68.7-76.5%) | peaked at 72%, then 43-59% |
| Scripted, smooth approach | 98.2% (96.6-99.1%) | 0, 69, 82, 97, 92, 84, 73, 87, 77, 76% |
| **PPO network** | **99.4% (98.3-99.8%)** | 3, 58, 93, 96, 97, 98, 99, 99, 99, 99% |

The PPO-taught student also kept improving: every DAgger round helped or held, where the smooth-scripted student peaked at iteration 3 and fell back. A likely reason: the PPO network's actions are a smooth function of the state everywhere, including the off-course states the student drives into, while the scripted teacher's rules still change abruptly at a few thresholds.

**Seed 1 confirms it** (same settings, new training seed):

| Teacher | Seed 0: clean / noisy camera | Seed 1: clean / noisy camera | Seed 1 validation per iteration |
|---|---|---|---|
| Scripted, smooth approach | 98.2% / 74.0% | 86.8% (83.6-89.5%) / 60.2% (55.8-64.4%) | 0, 17, 69, 67, 72, 89, 82, 79, 81, 79% |
| **PPO network** | **99.4% / 94.0%** | **99.0% (97.7-99.6%) / 90.6% (87.7-92.9%)** | 4, 13, 88, 95, 99, 99, 100, 100, 99, 100% |

The PPO-taught student is the better and steadier one on both seeds; the smooth-scripted student also varies much more between seeds (86.8-98.2% clean).

On 100 randomized episodes each, both teachers succeed every time. The PPO network changes its up/down action less from step to step than the smooth scripted teacher (5% vs 11% of steps jump by more than 0.5), but it changes its sideways action a little more.

`scripts/eval_student.py` tests a saved student on the 500-episode test set, with optional camera noise (`--noise`). The first M2 student scored 70% on a 50-episode check with it, in line with its 72.8% on 500. Tested with the noisy camera it never saw in training (1 cm depth jitter, 5% dead depth pixels, RGB grain), that student fell from **72.8% to 57.8% (53.4-62.1%)** on the 500 test episodes; every failure was a timeout, none dropped the cube. The student from the smooth scripted teacher (98.2% clean, on branch `m2-randomization`) fell to **74.0% (70.0-77.7%)** with the same noise, again all timeouts. Camera noise it never trained on costs both students 15-24 points; training with noise is the next thing to try. The PPO-teacher student held up much better: **94.0% (91.6-95.8%)** with the same unseen noise, and its last iteration also scored 99.4% clean, so its result does not depend on picking a checkpoint.

| Student (randomized scenes) | Clean camera | Noisy camera, never trained on | Last iteration, clean |
|---|---|---|---|
| Scripted teacher, 8 mm switch | 72.8% | 57.8% (53.4-62.1%) | not tested |
| Scripted teacher, smooth approach | 98.2% | 74.0% (70.0-77.7%) | 82.8% (79.2-85.9%) |
| **PPO teacher** | **99.4%** | **94.0% (91.6-95.8%)** | **99.4% (98.3-99.8%)** |

All failures in every row are timeouts: noise makes a student unsure on the approach, it never drops the cube. **Training with noise** (smooth scripted teacher, `runs/dagger_m2_smooth_noisy_s0`, same settings plus the noisy camera in every training frame): noisy-camera success rose from 74.0% to **95.0% (92.7-96.6%)**, but clean-camera success fell from 98.2% to 90.6% (87.7-92.9%). A student trained only on noisy images treats clean ones as unfamiliar. The same training with the PPO teacher (`runs/dagger_m2_ppo_noisy_s0`) had no such cost: **98.6% (97.1-99.3%) on the noisy camera and 99.6% (98.6-99.9%) on the clean one** (validation per iteration 1, 76, 94, 94, 95, 97, 98, 99, 99, 98%).

| Student (seed 0, randomized scenes) | Trained on | Clean camera | Noisy camera |
|---|---|---|---|
| Smooth scripted teacher | clean | 98.2% | 74.0% |
| Smooth scripted teacher | noisy | 90.6% | 95.0% |
| PPO teacher | clean | 99.4% | 94.0% |
| **PPO teacher** | **noisy** | **99.6%** | **98.6%** |
| Smooth scripted teacher | 50/50 clean and noisy | 85.2% (81.8-88.0%) | 88.8% (85.7-91.3%) |
| **PPO teacher** | **50/50 clean and noisy** | **100% (99.2-100%)** | **99.6% (98.6-99.9%)** |

With the PPO teacher, training on the noisy camera is free. A 50/50 clean/noisy mix (`--noise-mix 0.5`, `runs/dagger_m2_ppo_mix_s0`) is the best student: 100% clean and 99.6% noisy.

**The mix does not rescue the smooth scripted teacher** (`runs/dagger_m2_smooth_mix_s0`): 88.8% (85.7-91.3%) on the noisy camera, below the 95.0% from noisy-only training, and 87.2% (84.0-89.8%) when half the test scenes use each camera. Validation peaked at 85% and fell back to 76%, the same pattern as this teacher's other students. On the clean camera alone it scores 85.2% (81.8-88.0%), down from 98.2% for the student trained on clean images.

### BC vs DAgger on randomized scenes: the gap appears under noise

Same PPO teacher, same number of episodes, clean training camera, seed 0. BC is the same loop with the teacher always driving (`--beta-decay 1.0`, `runs/bc_m2_ppo_s0`).

| Method | Frames | Clean camera | Noisy camera, never trained on | Validation per iteration |
|---|---|---|---|---|
| BC | 29,304 | 99.4% (98.3-99.8%) | **87.0% (83.8-89.7%)** | 3, 3, 69, 90, 70, 94, 95, 97, 75, 95% |
| DAgger | 30,104 | 99.4% (98.3-99.8%) | **94.0% (91.6-95.8%)** | 3, 58, 93, 96, 97, 98, 99, 99, 99, 99% |

On the clean camera they tie, even with varied scenes. DAgger keeps 7 points more when the camera turns noisy, and it trains more steadily: BC's validation fell from 97% to 75% between two iterations, so its result depends on picking a good checkpoint. One seed each, so this is a lead, not a settled result.

### Student from the shove-trained teacher: a trade, not a fix

DAgger from the shove-trained PPO teacher (`runs/ppo_m2_shovefs_s0/latest.pt`), with shoves in half the training episodes and the noisy camera in every frame (`runs/dagger_m2_shoveppo_noisy_s0`). Tested on a clean camera except where noted:

| Student, 500 test episodes | Plain | Plain, noisy camera | Table shove | Held shove | Cylinders | 2.5-3 cm | 5-6 cm |
|---|---|---|---|---|---|---|---|
| From the original PPO teacher | 99.4% | 94.0% | 79.4% (75.6-82.7%) | 90.2% (87.3-92.5%) | 93.2% (90.6-95.1%) | 94.0% (91.6-95.8%) | 98.4% (96.9-99.2%) |
| From the shove-trained teacher | 98.4% (96.9-99.2%) | 98.4% (96.9-99.2%) | **86.0% (82.7-88.8%)** | 85.8% (82.5-88.6%) | **73.4% (69.4-77.1%)** | 84.2% (80.7-87.1%) | 96.0% (93.9-97.4%) |

Table shoves improved by about 7 points, but the student got worse at new shapes and sizes, most of all cylinders (down 20 points, with 10.8% of them knocked out of reach). Its teacher scores 98.0% on table shoves and 99.4% on cylinders, so the loss is in the distillation, not the teacher. The two students also differ in training camera (clean vs noisy), so the drop cannot be pinned on the shoves alone. One seed.

### Noisy-camera comparison on fixed scenes: BC is enough here

`scripts/compare_noise.py` (`runs/cmp`, main branch): plain BC vs DAgger at equal data (BC is the same loop with the teacher always driving), fixed scenes (one 4 cm red cube, fixed camera), 3 seeds, 500 test episodes per seed.

| Training camera → test camera | BC (per seed) | DAgger (per seed) |
|---|---|---|
| clean → clean | 97.7% (97.2, 98.6, 97.2) | 97.4% (99.2, 99.6, 93.4) |
| noisy → noisy | 98.9% (99.4, 99.8, 97.6) | 98.0% (99.0, 99.4, 95.6) |
| clean → noisy (never trained on noise) | 98.3% (98.2, 99.2, 97.4) | 97.7% (99.2, 99.6, 94.4) |

**A null result, and a useful one.** On fixed scenes BC matches DAgger at equal data (every cell 97-99%, mean; the seed spread is larger than the method gap), and camera noise costs nothing, even untrained. On randomized scenes the same noise cost the students 5-24 points (above). So the case for DAgger and for noise training only shows up once the scene varies; this setting was too easy to separate the methods, as the report's limits already warned.

### Setup notes

- **Teacher:** a stateless version of the scripted controller (`grasp/expert.py`), so it can label any state the student reaches. 96.6% on the test set (95% CI 94.6-97.9%), and it recovered in 50/50 deliberately bad starts (gripper shut on nothing, arm pushed off course). A trained PPO teacher can replace it.
- **Camera:** 64x64 RGB-D from a fixed 3/4 view (`grasp/camera.py`). Depth alone was tried first: the 4 cm cube was a faint 3-pixel bump on the floor.
- **Student:** convolutions, a spatial softmax (image keypoints), plus the arm's own state; it never sees the cube's position (a test checks this).
- **Does it see?** Trained on 160 teacher episodes, the student reaches **98% in closed loop** (50 episodes). An identical network given blank images has a clearly higher held-out error (0.039 vs 0.027), so it uses the camera.
- **DAgger loop works end to end** (render, label, aggregate, retrain, evaluate, save). A first 3-iteration test with only 24 episodes per iteration gave 0%: too little data, not a bug. Defaults are now 150 teacher episodes first, 50 per later iteration, 30 epochs.
- **Honest caveat:** in this easy setting (one cube, fixed camera, no noise) plain BC from images already works. DAgger's advantage has to be shown where BC breaks: camera noise (`--depth-noise`, `--dropout`), randomized objects (M2), or fewer demos.
- **Cost:** about 2 minutes per DAgger iteration here (rendering is most of it), so an 8-iteration run is roughly 20-30 minutes.

```bash
nice -n 10 uv run python -m scripts.train_dagger --run runs/dagger_s0 --iters 8
```

## M3: demos vs RL (done)

All on the fixed 500-episode test set. Collecting 400 demos takes about 10 s (98.3% of scripted attempts succeed; 21,648 env steps).

| Demos (env steps to collect) | Seed 0 | Seed 1 | Seed 2 |
|---|---|---|---|
| 50 (~2.7k) | 68.2% | - | - |
| 100 (~5.8k) | 84.0% | - | - |
| 200 (~10.8k) | 97.8% | 99.8% | 68.6% |
| 400 (~21.6k) | 53.6% | 98.4% | 85.4% |

**What this already shows:** BC can match the scripted controller from about 200 demos, but **the same data gives 54-100% depending on the training seed**, while the validation losses are almost the same. Offline imitation error does not predict closed-loop success, because small mistakes take the arm to states the demos never visited. That is the problem DAgger solves (M4). The final comparison should use 5 BC seeds; BC is cheap.

**BC then PPO** (`train_ppo --init runs/bc_200_s0/bc.pt --critic-warmup 10 --bc-coef 1.0`): works end to end, keeps 97% during critic warm-up, and raises training success from 60% to about 80%. Test success still swings (56-89% in a 60k-step check).

**Step size fixed (branch `m3-compare`).** Two causes, tested with three 60-iteration runs from the same BC policy (validation success every 10 iterations; 98.5% before fine-tuning):

| Setting | KL | Validation success after fine-tuning starts |
|---|---|---|
| lr floor 1e-5 (old) | 0.02-0.03 | 74, 85, 74, 67, 77% |
| lr floor 1e-7 | ~0.01 (on target) | 73, 76, 77, 77, 75% |
| lr floor 1e-7, actor starts at lr 1e-6 | ~0.01 | **99.5, 98, 90, 98, 96%** |

Adam moves every weight by about the learning rate in a consistent direction, so at std 0.1 even 1e-5 shifted the action mean enough to exceed the KL target: the floor needed to go lower (`--min-lr`). But most of the damage came in the first actor iterations, at the critic's warm-up rate of 3e-4, before the adaptive rate came down. `--finetune-lr` starts the actor low.

### Full comparison (plain task, 500 test episodes per seed)

`scripts/compare_m3.py`: BC (200 demos, 5 seeds), PPO from scratch and BC+PPO (10M env steps, `--continue-success`, checkpoints picked on the validation seed), all tested on the 500 test episodes.

| Method | Env steps | Test success per seed | Pooled (95% CI) | Mean episode length |
|---|---|---|---|---|
| BC, 200 demos | ~10.8k (the demos) | 97.8, 99.8, 68.6, 97.2, 94.2% | 91.5% (90.4-92.5%) | 47-49 steps |
| PPO from scratch | 10M | 100, 100, 98.8% | 99.6% (99.1-99.8%) | 37-40 steps |
| BC + PPO | 10M + demos | 100, 100, 99.4% | 99.8% (99.4-99.9%) | 46-57 steps |

Best validation success reached within each budget (200-episode checks, mean over 3 seeds; the best check so far, so slightly optimistic):

| Method | 0.25M | 0.5M | 1M | 10M |
|---|---|---|---|---|
| PPO from scratch | 57% | 70% | 100% | 100% |
| BC + PPO | 99% | 100% | 100% | 100% |

**What it shows:**

- **On this task RL is not expensive.** PPO from scratch reaches 100% on validation by 1M env steps on every seed (by 0.5M on two of three), a few minutes of laptop time, and scores 98.8-100% on test.
- **BC uses about 20-90x fewer env steps** (10.8k of demos, against 0.2-0.6M for PPO to pass 80% and up to 1M to reach 100%), but its result depends on the seed: four seeds are at 94-100% and one is at 68.6%.
- **BC + PPO fixes BC's bad seeds, fast, and is ahead early.** At 0.25M env steps its best validation is 99% against PPO's 57% (mean of 3 seeds). BC seed 2 scores 66.2% on validation and 68.6% on test. Started from it, BC+PPO was at 100% on validation by the first check (0.05M env steps, about 15 actor updates after the critic warm-up) and finished at 99.4% (98.3-99.8%) on test. The good BC seeds stay at 99-100% throughout. So the demos supply most of the skill, and a little RL removes the seed lottery.
- **The PPO policies finish faster** (37-38 steps against 47-49 for BC). BC+PPO keeps some of the demonstrator's slower pace (46-57 steps): fine-tuning improved success, not speed.

```bash
uv run python -m scripts.collect_demos --episodes 400 --out demos/demos_400.npz
uv run python -m scripts.train_bc --n-demos 200 --seed 0 --run runs/bc_200_s0
nice -n 10 uv run python -m scripts.train_ppo --run runs/bcppo_s0 --init runs/bc_200_s0/bc.pt \
    --critic-warmup 10 --bc-coef 1.0 --total-steps 5e6
```

## M1: PPO lifts a cube from state (done)

PPO from scratch on the plain task (one 4 cm cube, position randomized on the table), run as part of the M3 comparison (`runs/m3/ppo_s*`, 10M env steps each, episodes continue past success during training):

| Seed | First validation check at 80% or more | Test success (500 episodes) |
|---|---|---|
| 0 | 0.26M env steps (99.5%) | **100% (99.2-100%)**, mean 37 steps |
| 1 | 0.20M env steps (92.0%) | **100% (99.2-100%)**, mean 38 steps |
| 2 | 0.61M env steps (100%) | **98.8% (97.4-99.4%)**, mean 40 steps |

The plan's target was over 80%. All three seeds pass it within 0.2-0.6M env steps (a few minutes of training at 3,000-4,800 steps/s on this shared CPU), and all beat the scripted controller's 97.8%. Validation success after that is not perfectly flat: seed 0 dipped to 44% at 1.8M steps and seed 1 to 56.5% at 7.3M, each recovering within a few checks (seed 2 stayed at 95% or more after 1M) ([figure](docs/fig/m3_curves.png)), which is why checkpoints are picked on validation episodes.

```bash
nice -n 10 uv run python -m scripts.train_ppo --run runs/ppo_s0 --seed 0 --total-steps 10e6 --continue-success
uv run python -m scripts.eval_policy runs/ppo_s0/best.pt --out runs/ppo_s0/test.json
```

## Environment

- **Robot:** Franka Panda with its gripper, from [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie) (Apache-2.0, commit 526cc49), in `third_party/`.
- **Action:** 4 numbers in [-1, 1] at 20 Hz: move the fingertip point up to 3 cm in x, y, z, and open or close. Damped least-squares IK turns this into joint targets and keeps the hand pointing down.
- **Observation (teacher):** 32 numbers: joints, joint speeds, gripper width, hand and cube positions, cube speed, lift height, gripper command (+1/-1), and the IK target's offset from the hand.

## Lessons (each one was a real bug or a real result)

1. **Contacts flicker.** Finger-cube contacts come and go between physics substeps, so "both fingers touching" broke the 1 s hold. "Grasped" is now geometric: gripper closed, fingers stopped at the cube's width, cube between the fingertips.
2. **Moving relative to the hand causes drift.** The arm lags its target under load, so adding each move to the current hand position drifted about 5 cm during a lift. Moves are now added to the previous target, capped near the hand: 0.2 cm drift.
3. **Never chase a lagging point.** The scripted controller aimed at the hand (or the cube it was carrying) and dragged the arm backwards into the workspace edge. While closing and lifting it now holds x and y still.
4. **The cube slips down the finger pads** but stays held, so the "between the fingertips" test allows 4.5 cm below the fingertip point.
5. **Update the observation normaliser after the PPO step, not before.** Changing it between acting and learning changes the network's inputs, which PPO reads as a huge policy change: the KL spiked and the adaptive learning rate fell to 1e-5 in three iterations.
6. **Stagger episode starts.** All environments started together and ended together, so most training iterations saw no finished episodes.
7. **Let the policy see what the expert sees.** The scripted controller steers the IK target, which the observation did not include. Its offset from the hand is now observed.
8. **An on/off action is not a number to average.** BC with squared error on the gripper output values near 0 at the close decision; the cloned gripper wobbled open and dropped the cube (400 demos: 8.4%). A logistic loss on the gripper's sign, and observing the command actually sent (+1/-1) instead of the raw number: 53.6-98.4%.
9. **Freeze the normaliser of a cloned policy.** Fine-tuning kept updating the input scaling, which degraded the BC policy (98% to 85%) while its weights were frozen.
10. **Exploration noise can erase what was cloned.** Std 0.3 dropped training success to 7-21% and PPO then learned from failures; std 0.1 plus a fading BC loss on the demos (DAPG) keeps it near 80%.
11. **A tiny DAgger test proves the loop, not the method.** 24 episodes per iteration gave 0%; 160 teacher episodes gave 98%. Check data volume before suspecting the algorithm.
12. **Never choose a model with test episodes.** The per-iteration check used the first 100 of the 500 test episodes, so the "best" DAgger iteration scored 99.2%, while the last iteration, chosen blind, scored 96.2%. Checkpoints are now picked on a separate validation seed.
13. **Check what the hardware can do before randomizing it.** Mass up to 200 g looked like a fair range, but the simulated gripper squeezed with 1 N per finger and dropped anything over about 120 g: the teacher fell to 28%, and a student would have learned from failures. Measuring squeeze force against stiffness picked a gripper that holds 750 g.
14. **If return rises while success falls, read the reward.** A one-off success bonus that also ends the episode is worth less than a few seconds of a per-step shaping reward, so PPO learned to drop the cube back under the line just before the hold timer reached success. Training-only episodes that continue past success removed the incentive.
15. **Fine-tune at the rate you mean.** A cloned policy kept 98% while only the critic trained, then lost 25 points in 10 iterations, because the actor's first updates ran at the critic's learning rate. Starting the actor at 1e-6 kept it at 96-99%.
16. **A teacher must be imitable, not just correct.** The scripted teacher was 100% successful but switched direction at an 8 mm threshold the camera student could not perceive. The student's error looked like overfitting; splitting it by action and phase found the real cause.
17. **A validation set that saturates cannot choose a checkpoint.** The shove-trained PPO teacher hit 100% on its (mostly mild) validation shoves at 0.92M steps, so that early checkpoint was kept; it scored 93.0% on hard table shoves, the final one 98.0%. Validate on the hard case.
18. **When you add an output, check that the loss sees it.** The wrist student's 5th action was missing from the imitation loss. Training loss fell normally and only the closed-loop score (38%) showed something was wrong. A one-line test that every output gets a gradient would have caught it before a 4-hour run.
19. **Check that the student can see it before teaching it.** Two retrainings went into a wrist that needs the cube's angle. Comparing the student's turn direction with the teacher's (chance level) showed the angle never got through. Predicting the angle from the image alone would have been a cheaper first test.

## License

[MIT](LICENSE) for the code in this repository. The Franka Panda model in `third_party/franka_emika_panda` comes from MuJoCo Menagerie and keeps its own [Apache-2.0 license](third_party/franka_emika_panda/LICENSE).
