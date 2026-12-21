"""Franka Panda cube-lifting environment (MuJoCo, CPU), batched like the Go1 project.

Action (4 numbers in [-1, 1]): move the gripper's centre point (TCP) by up to MAX_MOVE metres
in x, y, z this control step, and open (+1) or close (-1) the gripper. Damped least-squares IK
turns the TCP target into joint targets for the arm's position actuators; the hand stays
pointing straight down.
"""
from pathlib import Path

import colorsys
import copy

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
SCENE = ROOT / "third_party" / "franka_emika_panda" / "scene.xml"

CTRL_DT = 0.05            # 20 Hz control
MAX_MOVE = 0.03           # metres per control step
MAX_STEPS = 120           # 6 s episodes
LIFT_HEIGHT = 0.10        # success: object 10 cm above its start...
HOLD_STEPS = 20           # ...held for 1 s while both fingers touch it
TCP_OFFSET = 0.1034       # hand frame origin to the point between the fingertips
READY_TCP = np.array([0.5, 0.0, 0.25])
WORKSPACE_LO = np.array([0.30, -0.30, 0.005])
WORKSPACE_HI = np.array([0.75, 0.30, 0.45])
OBJ_X, OBJ_Y = (0.42, 0.62), (-0.15, 0.15)

# M2 domain randomization, drawn again at every episode reset. cfg["rand"] = True uses all of these;
# a dict with some of the keys randomizes only those (the rest stay at the defaults above).
RAND_FULL = {
    # These ranges need STRONG_GRIP (used automatically with randomization): Menagerie's gripper
    # squeezes with about 1 N per finger and drops cubes over ~100 g. With STRONG_GRIP the expert
    # held 3 cm cubes up to 750 g on a slippery surface (96%), so 300 g leaves a wide margin.
    "size": (0.015, 0.025),       # cube half-size in metres: 3-5 cm cubes (default 4 cm)
    "mass": (0.02, 0.30),         # kg (default 0.05)
    "friction": (0.5, 1.2),       # sliding friction (default 1.0)
    "colour": True,               # random saturated colour (default red)
    "light": (0.4, 1.0),          # brightness scale, plus up to 0.3 m of light position jitter
    "camera": (0.02, 2.0),        # camera position jitter (m) and rotation jitter (degrees)
}
# Optional keys, not in RAND_FULL, so every trained policy keeps the scenes it was trained on:
#   "cylinder": p     - with probability p the object is an upright cylinder (radius = height/2 =
#                       the drawn half-size), so the grasp width stays 2 x half-size
# Shoves (test only): cfg["shove"] = {"speed": [lo, hi]} (m/s, random horizontal direction) plus
#   "at": [first, last] - once per episode at a random control step in that range (object on the table)
#   "held": true        - once per episode, the first step the object is grasped and 5 cm up
#   "p": 0.5            - optional: only this fraction of episodes gets a shove (for training)
# Unseen sizes: cfg["rand_extra"] overrides RAND_FULL keys, e.g. {"size": [0.0125, 0.015]} (2.5-3 cm).
# M2 gripper: 20x stiffer fingers, about 20 N per finger on a 4 cm cube (the real Franka Hand: up to
# 70 N continuous). 4000 N/m was tried and is too stiff: the fingers sink 2 mm into the cube and
# squeeze it out. The force limit is the real hand's peak of 140 N.
STRONG_GRIP = {"grip_kp": 2000.0, "grip_force": 140.0}

N_ACT = 4
OBS_DIM = 7 + 7 + 1 + 3 + 3 + 3 + 3 + 1 + 1 + 3   # = 32, see _obs()
# Indices of the teacher observation the camera student may also see: joints (7), joint speeds (7),
# gripper width (1), hand position (3), gripper command (1), IK target offset (3), and with the
# wrist its commanded hand yaw (index 32). Left out: cube position, offset, speed, lift, cube yaw.
PROPRIO_IDX = list(range(0, 18)) + list(range(28, 32))

# M2 wrist (opt-in, cfg["wrist"] = True): a 5th action turns the hand about the vertical by up to
# MAX_ROT per step, within +-WRIST_LIM of the ready pose. Two observations are added: the commanded
# hand yaw and the cube's yaw relative to the hand, folded into [-45, 45) degrees (a cube looks the
# same every 90 degrees). Rotated cubes (cfg["yaw"]) near 45 degrees defeat a fixed top-down grasp.
MAX_ROT = np.radians(10)
WRIST_LIM = np.radians(50)   # the folded cube angle never needs more than 45


def dims(cfg=None):
    """(observation size, action size) for an env config."""
    w = bool((cfg or {}).get("wrist"))
    return OBS_DIM + 2 * w, N_ACT + w


def proprio_idx(cfg=None):
    return PROPRIO_IDX + ([OBS_DIM] if (cfg or {}).get("wrist") else [])


def wrap90(a):
    """Fold an angle into [-45, 45) degrees, in radians."""
    return (a + np.pi / 4) % (np.pi / 2) - np.pi / 4


def rot_z(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def build_model(half_size=0.02, mass=0.05, friction=1.0, grip_kp=100.0, grip_force=100.0):
    """Panda scene + a TCP site + one free cube + the student's fixed depth camera (M4).

    grip_kp, grip_force: stiffness (N/m) and force limit (N) of the finger actuator. Menagerie's
    defaults (100 N/m, 100 N) squeeze a 4 cm cube with only about 2 N, so heavy cubes slip (M2).
    The damping is scaled with the stiffness, so the fingers close in about the same time."""
    spec = mujoco.MjSpec.from_file(str(SCENE))
    if grip_kp != 100.0 or grip_force != 100.0:
        act = spec.actuator("actuator8")
        act.gainprm[0] = grip_kp * 0.04 / 255          # ctrl 0-255 maps to a 0-0.04 m finger target
        act.biasprm[1], act.biasprm[2] = -grip_kp, -grip_kp / 10
        act.forcerange = [-grip_force, grip_force]
    spec.delete(spec.key("home"))                 # its qpos no longer fits once the cube exists
    spec.body("hand").add_site(name="tcp", pos=[0, 0, TCP_OFFSET], size=[0.005] * 3)
    obj = spec.worldbody.add_body(name="obj", pos=[0.5, 0, half_size])
    obj.add_freejoint(name="obj_free")
    obj.add_geom(name="obj_geom", type=mujoco.mjtGeom.mjGEOM_BOX, size=[half_size] * 3,
                 mass=mass, friction=[friction, 0.005, 0.0001], condim=4,
                 rgba=[0.85, 0.25, 0.2, 1])
    from grasp.camera import CAM_LOOK_AT, CAM_POS, FOVY, look_at_xyaxes
    spec.worldbody.add_camera(name="student", pos=CAM_POS.tolist(),
                              xyaxes=look_at_xyaxes(CAM_POS, CAM_LOOK_AT).tolist(), fovy=FOVY)
    return spec.compile()


class Kin:
    """Name lookups and the IK step, shared by every environment copy."""

    HOME_Q = np.array([0, 0, 0, -1.57079, 0, 1.57079, -0.7853])

    def __init__(self, model):
        self.m = model
        self.tcp = model.site("tcp").id
        self.obj_body = model.body("obj").id
        self.obj_geom = model.geom("obj_geom").id
        self.obj_qadr = model.jnt_qposadr[model.joint("obj_free").id]
        self.obj_vadr = model.jnt_dofadr[model.joint("obj_free").id]
        fingers = {model.body("left_finger").id: 0, model.body("right_finger").id: 1}
        self.finger_of_geom = {g: fingers[model.geom_bodyid[g]] for g in range(model.ngeom)
                               if model.geom_bodyid[g] in fingers and model.geom_contype[g]}
        self.lo, self.hi = model.jnt_range[:7, 0], model.jnt_range[:7, 1]
        self.down = None          # target TCP orientation, set from the ready pose
        self.ready_q = self._solve_ready()

    def ik_step(self, d, target, damping=0.05, down=None):
        """One damped least-squares step: joint change that moves the TCP toward target
        (position) and keeps the hand's orientation at down (default self.down)."""
        down = self.down if down is None else down
        jp, jr = np.zeros((3, self.m.nv)), np.zeros((3, self.m.nv))
        mujoco.mj_jacSite(self.m, d, jp, jr, self.tcp)
        R = d.site_xmat[self.tcp].reshape(3, 3)
        err_pos = target - d.site_xpos[self.tcp]
        err_rot = 0.5 * sum(np.cross(R[:, i], down[:, i]) for i in range(3))
        J = np.vstack([jp[:, :7], jr[:, :7]])
        e = np.concatenate([err_pos, err_rot])
        return J.T @ np.linalg.solve(J @ J.T + damping ** 2 * np.eye(6), e)

    def _solve_ready(self):
        d = mujoco.MjData(self.m)
        d.qpos[:7] = self.HOME_Q
        mujoco.mj_kinematics(self.m, d)
        self.down = d.site_xmat[self.tcp].reshape(3, 3).copy()
        for _ in range(200):
            mujoco.mj_kinematics(self.m, d)
            mujoco.mj_comPos(self.m, d)
            d.qpos[:7] = np.clip(d.qpos[:7] + self.ik_step(d, READY_TCP), self.lo, self.hi)
        mujoco.mj_kinematics(self.m, d)
        assert np.linalg.norm(d.site_xpos[self.tcp] - READY_TCP) < 1e-3, "ready-pose IK failed"
        return d.qpos[:7].copy()


class GraspBatch:
    """n independent copies of the task, stepped in a Python loop (one process)."""

    def __init__(self, n, seed=0, cfg=None):
        self.cfg = dict(cfg or {})
        model_cfg = dict(self.cfg.get("model", {}))
        if self.cfg.get("rand"):                         # randomized cubes need the stronger gripper,
            model_cfg = {**STRONG_GRIP, **model_cfg}     # unless the config sets the grip itself
        self.m = build_model(**model_cfg)
        self.kin = Kin(self.m)
        self.n_sub = round(CTRL_DT / self.m.opt.timestep)
        self.rng = np.random.default_rng(seed)
        self.n = n
        rand = self.cfg.get("rand")
        self.rand = dict(RAND_FULL) if rand is True else dict(rand or {})
        self.rand.update(self.cfg.get("rand_extra", {}))     # held-out test conditions (M2)
        # Randomized physics needs one model per copy (masses and sizes live in the model).
        # Without randomization every copy shares self.m, exactly as before.
        self.models = [copy.deepcopy(self.m) for _ in range(n)] if self.rand else [self.m] * n
        self.data = [mujoco.MjData(self.m) for _ in range(n)]
        self.half = np.full(n, self.m.geom_size[self.kin.obj_geom][2])
        self.t = np.zeros(n, int)
        self.hold = np.zeros(n, int)
        self.won = np.zeros(n, bool)      # continue_success mode: succeeded earlier this episode
        self.shove_t = np.full(n, -1)     # step of this episode's shove (-1: none, or not yet known)
        self.shoved = np.zeros(n, bool)
        self.z0 = np.zeros(n)
        self.target = np.zeros((n, 3))
        self.grip = np.ones(n)
        self.wrist = bool(self.cfg.get("wrist"))
        self.obs_dim, self.n_act = dims(self.cfg)
        self.proprio_idx = proprio_idx(self.cfg)
        self.wyaw = np.zeros(n)           # commanded hand yaw (wrist mode)
        self.obs = np.zeros((n, self.obs_dim), np.float32)
        for i in range(n):
            self._reset(i)
            self.obs[i] = self._obs(i)
        if self.cfg.get("desync"):        # training: stagger first episodes so resets don't line up
            self.t[:] = self.rng.integers(0, MAX_STEPS, n)

    # --- state helpers -------------------------------------------------------
    def tcp_pos(self, i):
        return self.data[i].site_xpos[self.kin.tcp].copy()

    def obj_pos(self, i):
        return self.data[i].xpos[self.kin.obj_body].copy()

    def obj_yaw(self, i):
        R = self.data[i].xmat[self.kin.obj_body].reshape(3, 3)
        return np.arctan2(R[1, 0], R[0, 0])

    def rel_yaw(self, i):
        """Cube yaw relative to the commanded hand yaw, folded into [-45, 45) degrees."""
        return wrap90(self.obj_yaw(i) - self.wyaw[i])

    def is_grasped(self, i):
        """Gripper commanded closed, fingers stopped at about the object's width (not fully shut),
        and the object between the fingertips. Contact points flicker between physics substeps,
        so this geometric test is used for reward and success; contacts stay a diagnostic."""
        d = self.data[i]
        width = d.qpos[7] + d.qpos[8]
        rel = self.obj_pos(i) - self.tcp_pos(i)
        near = np.linalg.norm(rel[:2]) < 0.02 and -0.045 < rel[2] < 0.02   # may slip down the pads
        h = self.half[i]
        return bool(self.grip[i] < 0 and near and 2 * h - 0.01 < width < 2 * h + 0.01)

    def finger_contacts(self, i):
        """(left touches object, right touches object)."""
        d, k, touch = self.data[i], self.kin, [False, False]
        for c in d.contact[:d.ncon]:
            for a, b in ((c.geom1, c.geom2), (c.geom2, c.geom1)):
                if b == k.obj_geom and a in k.finger_of_geom:
                    touch[k.finger_of_geom[a]] = True
        return touch

    # --- reset / step --------------------------------------------------------
    def _randomize(self, i):
        """Draw this copy's object, lighting and camera for the next episode (M2)."""
        m, base, k, r, R = self.models[i], self.m, self.kin, self.rng, self.rand
        g, b = k.obj_geom, k.obj_body
        h = r.uniform(*R["size"]) if "size" in R else base.geom_size[g][0]
        mass = r.uniform(*R["mass"]) if "mass" in R else base.body_mass[b]
        cyl = r.random() < R.get("cylinder", 0.0)
        m.geom_type[g] = mujoco.mjtGeom.mjGEOM_CYLINDER if cyl else mujoco.mjtGeom.mjGEOM_BOX
        m.geom_size[g] = h                                 # cylinder: radius h, half-height h
        m.geom_rbound[g] = h * np.sqrt(3)                  # collision broad-phase bounds follow the size
        m.geom_aabb[g] = [0, 0, 0, h, h, h]
        m.body_mass[b] = mass
        if cyl:                                            # solid cylinder, height 2h
            m.body_inertia[b] = [7 / 12 * mass * h * h] * 2 + [0.5 * mass * h * h]
        else:
            m.body_inertia[b] = 2 / 3 * mass * h * h       # solid cube
        if "friction" in R:
            m.geom_friction[g, 0] = r.uniform(*R["friction"])
        if R.get("colour"):
            m.geom_rgba[g, :3] = colorsys.hsv_to_rgb(r.random(), r.uniform(0.6, 1), r.uniform(0.5, 1))
        if "light" in R:
            m.light_diffuse[:] = base.light_diffuse * r.uniform(*R["light"])
            m.light_pos[:] = base.light_pos + r.uniform(-0.3, 0.3, base.light_pos.shape)
        if "camera" in R:
            c = m.camera("student").id
            dpos, deg = R["camera"]
            m.cam_pos[c] = base.cam_pos[c] + r.uniform(-dpos, dpos, 3)
            axis = r.normal(size=3)
            dq = np.zeros(4)
            mujoco.mju_axisAngle2Quat(dq, axis / np.linalg.norm(axis), np.radians(r.uniform(-deg, deg)))
            mujoco.mju_mulQuat(m.cam_quat[c], dq, base.cam_quat[c].copy())
        mujoco.mj_setConst(m, self.data[i])                # refresh constants that depend on mass
        self.half[i] = h

    def _reset(self, i):
        d, k, r = self.data[i], self.kin, self.rng
        if self.rand:
            self._randomize(i)
        mujoco.mj_resetData(self.models[i], d)
        d.qpos[:7] = k.ready_q + r.normal(0, 0.02, 7)
        d.qpos[7:9] = 0.04
        q = k.obj_qadr
        d.qpos[q:q + 3] = [r.uniform(*OBJ_X), r.uniform(*OBJ_Y), self.half[i]]
        yaw = r.uniform(-np.pi / 4, np.pi / 4) if self.cfg.get("yaw") else 0.0
        d.qpos[q + 3:q + 7] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
        d.ctrl[:7], d.ctrl[7] = d.qpos[:7], 255
        mujoco.mj_forward(self.models[i], d)
        self.target[i] = self.tcp_pos(i)
        self.grip[i] = 1.0
        self.wyaw[i] = 0.0
        self.z0[i] = self.half[i]
        self.t[i] = self.hold[i] = 0
        self.won[i] = False
        sh = self.cfg.get("shove")
        self.shoved[i] = bool(sh and "p" in sh and r.random() >= sh["p"])   # True: no shove this episode
        self.shove_t[i] = r.integers(sh["at"][0], sh["at"][1] + 1) if sh and "at" in sh else -1

    def _apply(self, i, a):
        d, k = self.data[i], self.kin
        # Move the previous target, not the current TCP: under load the arm lags its target, and
        # re-basing on the TCP every step turns that lag into a steady drift. The target is kept
        # within 2 moves of the TCP so it cannot run away while the arm is blocked.
        tcp = self.tcp_pos(i)
        tgt = np.clip(self.target[i] + MAX_MOVE * a[:3], tcp - 2 * MAX_MOVE, tcp + 2 * MAX_MOVE)
        self.target[i] = np.clip(tgt, WORKSPACE_LO, WORKSPACE_HI)
        self.grip[i] = 1.0 if a[3] > 0 else -1.0   # the command actually sent, not the raw number
        down = None
        if self.wrist:
            self.wyaw[i] = np.clip(self.wyaw[i] + MAX_ROT * a[4], -WRIST_LIM, WRIST_LIM)
            down = rot_z(self.wyaw[i]) @ k.down
        mujoco.mj_comPos(self.models[i], d)
        d.ctrl[:7] = np.clip(d.qpos[:7] + k.ik_step(d, self.target[i], down=down), k.lo, k.hi)
        d.ctrl[7] = 255.0 if a[3] > 0 else 0.0
        mujoco.mj_step(self.models[i], d, nstep=self.n_sub)

    def _shove(self, i):
        """Push the object sideways once per episode (test only): add a horizontal velocity."""
        sh = self.cfg["shove"]
        if self.shoved[i]:
            return
        if "at" in sh:
            due = self.t[i] == self.shove_t[i]
        else:   # "held": the first step it is grasped and lifted 5 cm
            due = self.is_grasped(i) and self.obj_pos(i)[2] - self.z0[i] > 0.05
        if due:
            ang = self.rng.uniform(0, 2 * np.pi)
            v = self.rng.uniform(*sh["speed"])
            a = self.kin.obj_vadr
            self.data[i].qvel[a:a + 2] += v * np.array([np.cos(ang), np.sin(ang)])
            self.shoved[i] = True

    def _reward(self, i):
        tcp, obj = self.tcp_pos(i), self.obj_pos(i)
        grasped = self.is_grasped(i)
        lift = obj[2] - self.z0[i]
        reach = 1 - np.tanh(10 * np.linalg.norm(tcp - obj))
        if self.wrist and not grasped:   # wrist mode: reaching pays fully only with the hand lined up
            reach *= 1 - 0.5 * abs(self.rel_yaw(i)) / (np.pi / 4)
        r = reach + 0.5 * grasped + (2.0 * min(max(lift, 0) / LIFT_HEIGHT, 1) if grasped else 0.0)
        self.hold[i] = self.hold[i] + 1 if (grasped and lift >= LIFT_HEIGHT) else 0
        success = self.hold[i] >= HOLD_STEPS
        lost = abs(obj[0] - 0.5) > 0.4 or abs(obj[1]) > 0.4 or obj[2] < -0.05
        if self.hold[i] == HOLD_STEPS:   # paid once, even when success does not end the episode
            r += 10.0
        return r, success, lost, dict(grasped=grasped, lift=lift, contacts=self.finger_contacts(i))

    def step(self, actions):
        """actions [n, 4] in [-1, 1]. Returns obs, rew, done, timeout, infos; done envs reset."""
        actions = np.clip(np.asarray(actions, dtype=np.float64), -1, 1)
        rew = np.zeros(self.n, np.float32)
        done = np.zeros(self.n, bool)
        tout = np.zeros(self.n, bool)
        infos = []
        for i in range(self.n):
            self._apply(i, actions[i])
            self.t[i] += 1
            if self.cfg.get("shove"):
                self._shove(i)
            r, success, lost, info = self._reward(i)
            rew[i] = r
            if self.cfg.get("continue_success"):
                # Training only: success no longer ends the episode. When it did, a policy could
                # earn more by hovering just under the lift line (3.5 per step) than by finishing
                # (+10 once, then nothing). Now holding above the line keeps paying.
                self.won[i] = self.won[i] or success
                end = lost or self.t[i] >= MAX_STEPS
                success = bool(end and self.won[i] and not lost)
                tout[i] = end and not (success or lost)
                done[i] = end
            else:
                tout[i] = self.t[i] >= MAX_STEPS and not (success or lost)
                done[i] = success or lost or tout[i]
            info.update(success=success, lost=lost)
            if done[i]:
                self._reset(i)
            self.obs[i] = self._obs(i)
            infos.append(info)
        return self.obs.copy(), rew, done, tout, infos

    def _obs(self, i):
        d, k = self.data[i], self.kin
        tcp, obj = self.tcp_pos(i), self.obj_pos(i)
        width = d.qpos[7] + d.qpos[8]
        parts = [
            d.qpos[:7], 0.1 * d.qvel[:7], [width / 0.08],
            tcp, obj, obj - tcp, d.qvel[k.obj_vadr:k.obj_vadr + 3],
            [obj[2] - self.z0[i]], [self.grip[i]],
            self.target[i] - tcp,   # the IK target the actions move; the arm lags it under load
        ]
        if self.wrist:              # hand yaw (the arm's own state), cube yaw relative to it (privileged)
            parts.append([self.wyaw[i] / WRIST_LIM, self.rel_yaw(i) / (np.pi / 4)])
        return np.concatenate(parts).astype(np.float32)


def scripted_action(env, i, phase, noise=0.0, rng=None):
    """Hand-written grasp: above -> down -> close -> lift. Returns (action, new_phase).
    phase is the controller's own memory (0..3) plus a step counter for closing (phase 2.x).
    While closing and lifting, x and y stay at the current target: aiming at the object or the
    TCP while carrying it makes the arm drift sideways."""
    tcp, obj = env.tcp_pos(i), env.obj_pos(i)
    above = obj + [0, 0, 0.08]
    if phase == 0:
        goal, grip = above, 1.0
        if np.linalg.norm((tcp - above)[:2]) < 0.008 and abs(tcp[2] - above[2]) < 0.015:
            phase = 1
    elif phase == 1:
        goal, grip = obj + [0, 0, 0.005], 1.0
        if np.linalg.norm(tcp - goal) < 0.01:
            phase = 2.0
    elif phase < 3:                                   # close for 8 steps without moving
        goal, grip = env.target[i].copy(), -1.0       # hold the target still
        phase = round(phase + 0.125, 3)
        if phase >= 3:
            phase = 3
    else:
        goal = env.target[i].copy()                   # straight up: never chase the lagging TCP
        goal[2] = env.z0[i] + LIFT_HEIGHT + 0.05
        grip = -1.0
    # Steer the IK target, not the TCP: the env accumulates the target, so aiming from the TCP
    # (which lags) would overshoot.
    a = np.append(np.clip((goal - env.target[i]) / MAX_MOVE, -1, 1), grip)
    if noise and rng is not None and phase in (0, 1):  # vary the approach only; noise while
                                                       # closing or lifting builds up in the target
        a[:3] = np.clip(a[:3] + rng.normal(0, noise, 3), -1, 1)
    return a, phase
