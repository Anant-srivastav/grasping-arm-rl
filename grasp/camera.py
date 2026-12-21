"""The student's eye: a fixed RGB-D camera, rendered on the CPU, stored as uint8 [4, H, W].

Depth alone was too weak: the 4 cm cube was a faint 3-pixel bump on the floor, while in colour
it is obvious. Depth is clipped to [NEAR, FAR] metres and scaled to 0-255 (about 4 mm per level).
"""
import mujoco
import numpy as np

CAM_POS = np.array([0.95, -0.38, 0.42])
CAM_LOOK_AT = np.array([0.52, 0.0, 0.08])
FOVY = 50
NEAR, FAR = 0.2, 1.2
IMG = 64


def look_at_xyaxes(pos, target, up=(0, 0, 1)):
    """MuJoCo camera axes (right, up) for a camera at pos looking at target (it looks along -z)."""
    f = np.asarray(target, float) - pos
    f /= np.linalg.norm(f)
    right = np.cross(f, up)
    right /= np.linalg.norm(right)
    cam_up = np.cross(right, f)
    return np.concatenate([right, cam_up])


class RGBDCamera:
    def __init__(self, model, size=IMG, noise=0.0, dropout=0.0, rgb_noise=0.0, seed=0):
        self.rgb = mujoco.Renderer(model, size, size)
        self.depth = mujoco.Renderer(model, size, size)
        self.depth.enable_depth_rendering()
        self.noise, self.dropout = noise, dropout          # metres of Gaussian noise; fraction of dead pixels
        self.rgb_noise = rgb_noise                         # Gaussian pixel noise, in 0-255 units
        self.rng = np.random.default_rng(seed)
        # A renderer's first colour frame differs from every later one (up to 64 levels in about 40%
        # of pixels; depth is unaffected), so draw one throwaway frame now.
        d = mujoco.MjData(model)
        mujoco.mj_forward(model, d)
        self.rgb.update_scene(d, camera="student")
        self.rgb.render()

    def __call__(self, data, model=None):
        """model: this copy's own model when objects are randomized (M2). Camera pose and lights come
        from data, but colours and sizes are read from the renderer's model, so point it at the right one."""
        if model is not None:
            self.rgb._model = self.depth._model = model
        self.rgb.update_scene(data, camera="student")
        rgb = self.rgb.render()
        if self.rgb_noise:
            rgb = np.clip(rgb + self.rng.normal(0, self.rgb_noise, rgb.shape), 0, 255).astype(np.uint8)
        self.depth.update_scene(data, camera="student")
        depth = self.depth.render()
        if self.noise:
            depth = depth + self.rng.normal(0, self.noise, depth.shape)
        if self.dropout:
            depth = np.where(self.rng.random(depth.shape) < self.dropout, FAR, depth)
        d8 = np.round((np.clip(depth, NEAR, FAR) - NEAR) / (FAR - NEAR) * 255).astype(np.uint8)
        return np.concatenate([rgb.transpose(2, 0, 1), d8[None]])

    def close(self):
        self.rgb.close()
        self.depth.close()
