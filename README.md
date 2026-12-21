# Grasping arm RL (work in progress)

A simulated Franka Panda arm learns to pick up objects in MuJoCo on a laptop CPU. The project compares learning from demonstrations with reinforcement learning, then distils a camera-only student from a privileged teacher. It follows on from [go1-locomotion-rl](https://github.com/Anant-srivastav/go1-locomotion-rl).

> **Built with an AI coding agent (Claude).** I chose the project and direct the work; the agent wrote most of the code.

Plan and milestones: [PLAN.md](PLAN.md).

## Status: M0 done (environment + scripted grasp)

| Check | Result | How to reproduce |
|---|---|---|
| Scripted grasp, no noise | 98.5% success (400 episodes) | `uv run python -m scripts.smoke --episodes 400 --no-camera` |
| Scripted grasp, noisy approach (demo setting) | 98.0% success (401 episodes) | add `--noise 0.3` |
| Simulation speed | ~2,400 control steps/s, one process | same command |
| 64x64 depth camera | ~500-570 frames/s | `uv run python -m scripts.smoke` |
| Tests | 5 pass, including "random actions never count as success" | `uv run python -m unittest -v` |

Success means the cube is 10 cm above its start, between the fingertips with the gripper closed on it, for 1 s.

## M2: domain randomization (code done, on branch `m2-randomization`)

Each episode draws a new cube size, mass, friction and colour, new lighting, and a slightly moved camera (`RAND_FULL` in `grasp/env.py`). Turn it on with `cfg={"rand": True}`, or name a subset: `{"rand": {"colour": True}}`. Off by default: a check confirmed the code reproduces the earlier version exactly (300 steps x 4 copies, every observation and reward identical).

![16 randomized episodes from the student's camera](docs/m2_randomized_views.png)

**The gripper sets the limits.** First try with wide ranges, privileged expert, 500 test episodes:

| Randomized | Expert success |
|---|---|
| nothing | 96.6% |
| colour / light / camera (each alone) | 95.6-96.8% (no physical change, as expected) |
| friction 0.5-1.2 | 96.0% |
| size, 3-5 cm cubes | 78.4% |
| mass, 20-200 g | **28.4%** |

Heavy cubes were grasped but slid out when lifted (100% success under 50 g, 0% over 120 g); small cubes were lifted but slipped (20% for cubes under 3.5 cm). The reason is the gripper model: Menagerie's Panda hand is a soft position controller (100 N/m on the finger tendon), so it squeezes a 4 cm cube with about 2 N, and smaller cubes with less. (The real Franka Hand grips with up to 70 N.) Lifting at a quarter of the speed fixed it up to about 100 g (88%); nothing held 150 g.

So the ranges are now 3.5-5 cm cubes and 20-80 g, and the expert has an opt-in slow lift (`cfg["expert_lift"] = 0.25`, off by default so earlier results stand):

| Expert, 500 test episodes | Success (95% CI) |
|---|---|
| Full randomization, full-speed lift | 84.4% (81.0-87.3%) |
| **Full randomization, 1/4-speed lift** | **100% (99.2-100%)** |
| No randomization, 1/4-speed lift | 100% (99.2-100%) |

The last row also explains the 3.4% timeouts of the M0-M4 teacher: cubes slipping during a fast lift.

**Decision left open:** keep Menagerie's gripper and these narrow ranges, or raise the gripper's force towards the real hand's and test heavier objects. The second changes the robot model, so it should be a deliberate choice.

The DAgger script takes the same config: `--cfg '{"rand": true, "expert_lift": 0.25}'`.

## M4: camera student with DAgger (first full run done)

**Result (seed 0, clean camera, 8 iterations, 25k labelled frames):** the camera student matches its privileged teacher.

| Policy | Sees | Test success (500 episodes, 95% CI) |
|---|---|---|
| Teacher (stateless expert) | exact cube position | 96.6% (94.6-97.9%) |
| Student after iteration 0 (plain cloning, 7k frames) | camera + arm state | 83% on 100 episodes (74-89%) |
| **Student, last iteration** (not selected) | camera + arm state | **96.2% (94.1-97.6%)** |
| Student, "best" iteration (2) | camera + arm state | 99.2% (98.0-99.7%), *optimistic: see below* |

Per-iteration success on 100 episodes: 83, 98, 100, 93, 92, 93, 96, 95%. One DAgger round took the student from 83% to 98%; after that it stays in the low-to-high 90s, which is within the noise of 100-episode checks.

**Caveat, found and fixed:** in this run the "best" iteration was picked with episodes that were also part of the 500-episode test set, so 99.2% is slightly optimistic. Training now picks checkpoints on separate validation episodes (`VAL_SEED`), in both DAgger and PPO. The honest number for this run is the last iteration's **96.2%**.

### Noisy-camera comparison (built, not yet run)

`scripts/compare_noise.py` compares plain BC with DAgger at equal data (BC is the same loop with the teacher always driving), with a clean camera, a noisy one (1 cm depth jitter, 5% dead depth pixels, RGB grain), and clean-trained models tested on the noisy camera. A tiny dry run passed through every cell. The full grid is 12 trainings + 6 re-tests over 3 seeds, about 7-8 hours of CPU.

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

## M3: demos and behavior cloning (code ready, first numbers)

All on the fixed 500-episode test set. Collecting 400 demos takes about 10 s (98.3% of scripted attempts succeed; 21,648 env steps).

| Demos (env steps to collect) | Seed 0 | Seed 1 | Seed 2 |
|---|---|---|---|
| 50 (~2.7k) | 68.2% | - | - |
| 100 (~5.8k) | 84.0% | - | - |
| 200 (~10.8k) | 97.8% | 99.8% | 68.6% |
| 400 (~21.6k) | 53.6% | 98.4% | 85.4% |

**What this already shows:** BC can match the scripted controller from about 200 demos, but **the same data gives 54-100% depending on the training seed**, while the validation losses are almost the same. Offline imitation error does not predict closed-loop success, because small mistakes take the arm to states the demos never visited. That is the problem DAgger solves (M4). The final comparison should use 5 BC seeds; BC is cheap.

**BC then PPO** (`train_ppo --init runs/bc_200_s0/bc.pt --critic-warmup 10 --bc-coef 1.0`): works end to end, keeps 97% during critic warm-up, and raises training success from 60% to about 80%. Test success still swings (56-89% in a 60k-step check). **Open issue:** with exploration std 0.1 the KL stays at 0.02-0.03 even at the minimum learning rate, so fine-tuning steps are too big. Try a lower lr floor or a KL target scaled to the std in the real M3 runs.

```bash
uv run python -m scripts.collect_demos --episodes 400 --out demos/demos_400.npz
uv run python -m scripts.train_bc --n-demos 200 --seed 0 --run runs/bc_200_s0
nice -n 10 uv run python -m scripts.train_ppo --run runs/bcppo_s0 --init runs/bc_200_s0/bc.pt \
    --critic-warmup 10 --bc-coef 1.0 --total-steps 5e6
```

## M1: PPO code ready, training not started

| Item | State |
|---|---|
| Scripted baseline on the fixed 500-episode test set | **97.8%** (95% CI 96.1-98.8%) - `uv run python -m scripts.eval_policy scripted` |
| PPO + observation normaliser + parallel workers | Written; 9 tests pass |
| Pipeline check (61k steps, 4 workers) | Runs, saves, resumes, evaluates; episode return 0.6 -> 95 (learns to reach). No lifting yet, as expected that early |
| Speed | ~6,000 steps/s with 4 workers |

To train (after the OpenVINO build and quantization runs finish; `nice` keeps it polite to other jobs):

```bash
nice -n 10 uv run python -m scripts.train_ppo --run runs/ppo_s0 --seed 0 --total-steps 20e6
uv run python -m scripts.eval_policy runs/ppo_s0/best.pt --out runs/ppo_s0/test.json
```

Repeat with `--seed 1` and `--seed 2`: the plan reports every method over 3 seeds.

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
13. **Check what the hardware can do before randomizing it.** Mass up to 200 g looked like a fair range; the simulated gripper drops anything over about 120 g, so the teacher fell to 28% and a student trained on that data would learn from failures.
