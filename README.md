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

## Environment

- **Robot:** Franka Panda with its gripper, from [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie) (Apache-2.0, commit 526cc49), in `third_party/`.
- **Action:** 4 numbers in [-1, 1] at 20 Hz: move the fingertip point up to 3 cm in x, y, z, and open or close. Damped least-squares IK turns this into joint targets and keeps the hand pointing down.
- **Observation (teacher):** 29 numbers: joints, joint speeds, gripper width, hand and cube positions, cube speed, lift height, gripper command.

## Lessons from M0 (each one was a real bug)

1. **Contacts flicker.** Finger-cube contacts come and go between physics substeps, so "both fingers touching" broke the 1 s hold. "Grasped" is now geometric: gripper closed, fingers stopped at the cube's width, cube between the fingertips.
2. **Moving relative to the hand causes drift.** The arm lags its target under load, so adding each move to the current hand position drifted about 5 cm during a lift. Moves are now added to the previous target, capped near the hand: 0.2 cm drift.
3. **Never chase a lagging point.** The scripted controller aimed at the hand (or the cube it was carrying) and dragged the arm backwards into the workspace edge. While closing and lifting it now holds x and y still.
4. **The cube slips down the finger pads** but stays held, so the "between the fingertips" test allows 4.5 cm below the fingertip point.
