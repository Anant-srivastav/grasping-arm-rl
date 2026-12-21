"""Render rollout videos (MP4, plus an optional small looping GIF for the README).

One env copy, a free camera at 480x360, 20 fps (one frame per 20 Hz control step). A translucent
square marks the 10 cm success line above the cube's start; the overlay shows the lift height and
how many steps in a row the cube has been held above the line (20 = 1 s = success).

    uv run --no-sync --with "imageio[ffmpeg]" --with pillow python -m scripts.render_video \\
        --policy expert --cfg '{"rand": true}' --episodes 4 --out videos/expert_rand.mp4 --gif docs/expert_rand.gif
    ... --policy student --ckpt runs/dagger_s0/best.pt --inset            # camera student, shows its 64x64 view
    ... --policy student --ckpt runs/dagger_m2_ppo_s0/best.pt --noise '{"depth": 0.01, "dropout": 0.05, "rgb": 8}' --inset
    ... --policy ppo --ckpt runs/ppo_m2_s0/latest.pt --cfg '{"rand": true}' --keep hover
"""
import argparse
import json
import os

import imageio.v2 as imageio
import mujoco
import numpy as np
import torch
from PIL import Image, ImageDraw

from grasp.env import LIFT_HEIGHT, N_ACT, OBS_DIM, GraspBatch
from grasp.expert import expert_action

W, H = 480, 360


def make_policy(a, env):
    """Returns (policy(env) -> action [4], camera or None). The camera is the student's, for the inset."""
    if a.policy == "expert":
        return (lambda e: expert_action(e, 0)), None
    if a.policy == "ppo":
        from grasp.ppo import ActorCritic
        net = ActorCritic(OBS_DIM, N_ACT)
        net.load_state_dict(torch.load(a.ckpt, weights_only=False)["net"])
        net.eval()
        return (lambda e: net.act_mean(torch.from_numpy(e.obs)).detach().numpy()[0]), None
    from grasp.student import Student
    from scripts.train_dagger import StudentPolicy
    net = Student()
    net.load_state_dict(torch.load(a.ckpt, weights_only=False)["net"])
    net.eval()
    pol = StudentPolicy(net, env.m, json.loads(a.noise), seed=a.seed)
    return (lambda e: pol(e.obs, e)[0]), pol.cam


def render(renderer, cam, env, line_pos):
    renderer._model = env.models[0]             # randomized colours/sizes live in this copy's model
    renderer.update_scene(env.data[0], camera=cam)
    # success line: a thin translucent square 10 cm above the cube's start position
    scn = renderer.scene
    if scn.ngeom < scn.maxgeom:
        mujoco.mjv_initGeom(scn.geoms[scn.ngeom], mujoco.mjtGeom.mjGEOM_BOX, np.array([0.06, 0.06, 0.0005]),
                            line_pos, np.eye(3).ravel(), np.array([0.1, 0.9, 0.2, 0.3]))
        scn.ngeom += 1
    return renderer.render()


def overlay(frame, lines, inset=None):
    img = Image.fromarray(frame)
    d = ImageDraw.Draw(img)
    for k, s in enumerate(lines):
        d.text((9, 9 + 14 * k), s, fill=(0, 0, 0))     # cheap shadow for legibility
        d.text((8, 8 + 14 * k), s, fill=(255, 255, 255))
    if inset is not None:                                # student view: RGB and depth, 64 -> 96 px
        rgb = Image.fromarray(inset[:3].transpose(1, 2, 0)).resize((96, 96), Image.NEAREST)
        dep = Image.fromarray(inset[3]).convert("RGB").resize((96, 96), Image.NEAREST)
        y = H - 96 - 20                                  # bottom right: the lifted cube is top centre
        img.paste(rgb, (W - 200, y)); img.paste(dep, (W - 100, y))
        d.text((W - 200, y + 100), "student RGB    depth", fill=(255, 255, 255))
    return np.asarray(img)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", choices=["expert", "student", "ppo"], required=True)
    ap.add_argument("--ckpt", default="", help="checkpoint .pt for student/ppo")
    ap.add_argument("--cfg", default="{}", help='env config as JSON, e.g. \'{"rand": true}\'')
    ap.add_argument("--episodes", type=int, default=3, help="episodes to keep")
    ap.add_argument("--keep", choices=["all", "success", "fail", "hover"], default="all",
                    help="fail: any failed episode; hover: lifted over 5 cm but never succeeded (the reward-hacking PPO policy)")
    ap.add_argument("--max-tries", type=int, default=40, help="give up after this many episodes")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--noise", default="{}", help='student camera noise as JSON, e.g. \'{"depth": 0.01, "dropout": 0.05, "rgb": 8}\'')
    ap.add_argument("--inset", action="store_true", help="show the student's 64x64 RGB-D view")
    ap.add_argument("--label", default="", help="title line; default: the policy name")
    ap.add_argument("--out", required=True, help="MP4 path")
    ap.add_argument("--gif", default="", help="also write a 320 px GIF (every 2nd frame) here")
    a = ap.parse_args()
    torch.set_num_threads(1)

    env = GraspBatch(1, seed=a.seed, cfg=json.loads(a.cfg))
    policy, scam = make_policy(a, env)
    renderer = mujoco.Renderer(env.m, H, W)
    cam = mujoco.MjvCamera()
    cam.lookat[:] = [0.52, 0.0, 0.08]
    cam.distance, cam.azimuth, cam.elevation = 0.75, 150, -18
    label = a.label or a.policy

    frames, kept, tries = [], 0, 0
    ep, max_lift = [], 0.0
    while kept < a.episodes and tries < a.max_tries:
        if not ep:
            line_pos = env.obj_pos(0) + [0, 0, LIFT_HEIGHT]
        lift = env.obj_pos(0)[2] - env.z0[0]
        max_lift = max(max_lift, lift)
        f = render(renderer, cam, env, line_pos)
        inset = scam(env.data[0], env.models[0]) if (a.inset and scam is not None) else None
        lines = [f"{label}   episode {kept + 1}   step {env.t[0]}",
                 f"lift {max(0.0, 100 * lift):4.1f} cm   above 10 cm for {env.hold[0]}/20 steps (20 = success)"]
        ep.append(overlay(f, lines, inset))
        _, _, done, tout, infos = env.step(np.asarray(policy(env))[None])
        if done[0]:
            tries += 1
            info = infos[0]
            status = "SUCCESS" if info["success"] else ("LOST" if info["lost"] else "TIMEOUT (no success)")
            ok = (a.keep == "all" or (a.keep == "success" and info["success"])
                  or (a.keep == "fail" and not info["success"])
                  or (a.keep == "hover" and not info["success"] and max_lift > 0.05))
            print(f"episode {tries}: {status}, max lift {100 * max_lift:.1f} cm, {len(ep)} steps"
                  f"{'  (kept)' if ok else ''}", flush=True)
            if ok:
                last = overlay(ep[-1], [""] * 2 + [status])      # hold the last frame for 1 s with the result
                frames += ep + [last] * 20
                kept += 1
            ep, max_lift = [], 0.0
    renderer.close()
    if not frames:
        raise SystemExit("no episode matched --keep")

    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    imageio.mimwrite(a.out, frames, fps=20, quality=7, macro_block_size=8)
    print(f"wrote {a.out}: {len(frames)} frames, {kept} episodes ({tries} played)")
    if a.gif:
        # 64 colours keeps a 2-episode GIF under ~3 MB; 10 fps = real time at every 2nd frame
        small = [Image.fromarray(f).resize((320, 240), Image.BILINEAR).quantize(64) for f in frames[::2]]
        os.makedirs(os.path.dirname(a.gif) or ".", exist_ok=True)
        small[0].save(a.gif, save_all=True, append_images=small[1:], duration=100, loop=0)
        print(f"wrote {a.gif}: {os.path.getsize(a.gif) / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
