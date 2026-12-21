"""A privileged expert that labels ANY state (for DAgger).

DAgger asks the teacher what to do in the states the student reaches, which the teacher itself
may never visit (cube pushed away, gripper shut on nothing). The scripted controller keeps a phase
in memory, so it cannot label such states. This expert decides from the current state alone, with
the same moves and thresholds. A trained PPO teacher can replace it: any function (env, i) -> action.
"""
import numpy as np

from grasp.env import LIFT_HEIGHT, MAX_MOVE, MAX_ROT


def expert_action(env, i):
    tcp, obj, tgt = env.tcp_pos(i), env.obj_pos(i), env.target[i]
    d = env.data[i]
    width = d.qpos[7] + d.qpos[8]
    rel = obj - tcp
    near = np.linalg.norm(rel[:2]) < 0.02 and -0.045 < rel[2] < 0.02
    closed_cmd = env.grip[i] < 0
    h = env.half[i]
    on_cube = 2 * h - 0.01 < width < 2 * h + 0.01
    lift_speed = None
    phi = env.rel_yaw(i) if env.wrist else 0.0             # wrist mode: cube yaw relative to the hand
    turn = np.clip(phi / MAX_ROT, -1, 1)                   # turn the hand to match it while approaching
    yaw_off = np.clip((abs(phi) - np.radians(3)) / np.radians(10), 0, 1)   # 0 when lined up
    if closed_cmd and (near or width < 2 * h + 0.01):     # closing or holding: keep the wrist still
        turn = 0.0
    if closed_cmd and near and on_cube:                    # holding: go straight up
        goal, grip = tgt.copy(), -1.0
        goal[2] = env.z0[i] + LIFT_HEIGHT + 0.05
        lift_speed = env.cfg.get("expert_lift", 1.0)       # M2: < 1 lifts slower, so heavy or small cubes don't slip
    elif closed_cmd and near and width >= 2 * h + 0.01:   # still closing: hold still
        goal, grip = tgt.copy(), -1.0
    elif np.linalg.norm(tcp - (obj + [0, 0, 0.005])) < 0.01 and yaw_off == 0:   # at the grasp point: close
        goal, grip = tgt.copy(), -1.0
    elif env.cfg.get("expert_smooth"):
        # M2 camera student: go down while centring, the height above the cube shrinking as the
        # hand lines up (fully down within 5 mm, 8 cm up beyond 2 cm). The default rule below
        # switches between "straight down" and "back up" at 8 mm, finer than a 64x64 image can
        # place the cube once the camera moves, so a student cannot learn which way to go.
        above = 0.08 * max(np.clip((np.linalg.norm(rel[:2]) - 0.005) / 0.015, 0, 1), yaw_off)
        goal, grip = obj + [0, 0, 0.005 + above], 1.0
    elif np.linalg.norm(rel[:2]) < 0.008 and tcp[2] < obj[2] + 0.095 and yaw_off == 0:   # above it: go down
        goal, grip = obj + [0, 0, 0.005], 1.0
    else:                                                  # anything else (incl. a missed grasp): open, go above
        goal, grip = obj + [0, 0, 0.08], 1.0
    a = np.append(np.clip((goal - tgt) / MAX_MOVE, -1, 1), grip)
    if lift_speed is not None:
        a[2] = min(a[2], lift_speed)
    return np.append(a, turn) if env.wrist else a
