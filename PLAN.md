# Grasping arm: plan

A simulated **Franka Panda** arm learns to pick up objects in **MuJoCo**, first with privileged state and reinforcement learning, then from a camera through teacher-student distillation. It extends the Go1 project (locomotion) to manipulation, using the same PPO + DAgger ideas.

> Built with an AI coding agent (Claude). The README must say so plainly, as the Go1 repo should.

## The question the project answers

**For grasping on a laptop CPU, how do demonstrations (imitation learning) and reinforcement learning compare, and what does it take to go from "sees the object's exact position" to "sees only a camera image"?**

The result should fit one line, for example: "Behavior cloning from 200 scripted demos reaches X% success, PPO needs Y M steps for the same, and BC-then-PPO gets Z% with K times less data."

## Setup (fixed early, so results compare)

| Item | Choice | Why |
|---|---|---|
| Robot | Franka Panda + its parallel gripper (MuJoCo Menagerie, Apache-2.0) | The standard research arm; good, tested model |
| Control | 20 Hz end-effector moves (dx, dy, dz, gripper), converted to joint targets by damped least-squares IK; top-down grasp, yaw added in M2 | Joint-space RL on 7 joints wastes most of the budget on a laptop |
| Observation (teacher) | Joint angles and velocities, gripper opening and command, hand position, IK target offset, object position and velocity | Privileged, as with the Go1 teacher |
| Observation (student) | Same without object state, plus a 64x64 RGB-D image from a fixed camera (depth alone showed the 4 cm cube as a faint 3-pixel bump) | What a real arm would have |
| Success | Object lifted 10 cm above its start and held for 1 s | Matches common benchmarks |
| Evaluation | 500 episodes on fixed seeds, success rate with a 95% interval; 3 training seeds per method | Lessons from the paper review: seeds and intervals from the start |

## Milestones

| # | Milestone | Done when | Compute |
|---|---|---|---|
| M0 | Environment + scripted grasp | A hand-written controller lifts a cube in >90% of 200 episodes; tests pass | Minutes |
| M1 | PPO lifts one cube from state | >80% success; learning curve saved | ~1-3 h CPU |
| M2 | Randomization | Random cube size, mass, friction, colour, lighting and camera pose per episode (code done; uses a 20x stiffer gripper, since Menagerie's dropped cubes over ~100 g, see README). Cylinders, unseen sizes, shoves and rotated cubes are tested too. The camera student with a turning wrist did not work, even retrained after a loss bug | ~3-6 h CPU |
| M3 | Demos vs RL | BC from scripted demos, PPO, and BC+PPO compared at equal environment steps, 3 seeds each | ~6-10 h CPU |
| M4 | Camera student | DAgger from the M2 teacher into a depth-image student; success with and without camera noise | ~10+ h CPU (rendering is the cost) |
| M5 | Write-up | README, report with figures and honest limits, video, Hugging Face model card | Small |

Training (M1 onward) waits until the OpenVINO build and quantization runs have finished, so they don't slow each other down.

## Risks and how to handle them

- **Grasp physics in MuJoCo is touchy** (objects slip or pop). M0's scripted grasp proves the physics before any learning. Tune friction, `condim`, and gripper force there.
- **Reward hacking** (pushing or flicking the cube up). Success requires a 1 s hold with both fingers touching the object.
- **CPU rendering for M4 is slow.** Measure frames per second in M0 to decide image size and how many workers to use.
- **Claims drift**, like the Go1 stairs number. Every number in the README links to the script and seed that produced it.

## What you should own

This is the part that makes it yours. Read and explain these, without AI, before talking about the project:

1. The IK step (`grasp/ik.py`): what the Jacobian is and why damping is needed.
2. The reward terms and why each exists.
3. Why BC fails on states the demos never visit, and how DAgger fixes it (the same idea as your Go1 student).
