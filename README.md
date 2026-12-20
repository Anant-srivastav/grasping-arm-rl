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
- **Observation (teacher):** 29 numbers: joints, joint speeds, gripper width, hand and cube positions, cube speed, lift height, gripper command.

## Lessons from M0 (each one was a real bug)

1. **Contacts flicker.** Finger-cube contacts come and go between physics substeps, so "both fingers touching" broke the 1 s hold. "Grasped" is now geometric: gripper closed, fingers stopped at the cube's width, cube between the fingertips.
2. **Moving relative to the hand causes drift.** The arm lags its target under load, so adding each move to the current hand position drifted about 5 cm during a lift. Moves are now added to the previous target, capped near the hand: 0.2 cm drift.
3. **Never chase a lagging point.** The scripted controller aimed at the hand (or the cube it was carrying) and dragged the arm backwards into the workspace edge. While closing and lifting it now holds x and y still.
4. **The cube slips down the finger pads** but stays held, so the "between the fingertips" test allows 4.5 cm below the fingertip point.
5. **Update the observation normaliser after the PPO step, not before.** Changing it between acting and learning changes the network's inputs, which PPO reads as a huge policy change: the KL spiked and the adaptive learning rate fell to 1e-5 in three iterations.
6. **Stagger episode starts.** All environments started together and ended together, so most training iterations saw no finished episodes.
