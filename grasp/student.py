"""Camera student: sees an RGB-D image and the arm's own state, never the cube's position.

Image encoder: a few convolutions, then a spatial softmax (Levine et al., 2016), which turns each
feature map into the (x, y) image position where it is most active. Those "keypoints" are what a
grasping policy needs: where the cube and the fingers are in the picture.
"""
import torch
import torch.nn as nn

from grasp.ppo import ObsNorm, mlp

from grasp.env import PROPRIO_IDX   # what the student may see of the arm's state (see env.py)

N_PROPRIO = len(PROPRIO_IDX)


class SpatialSoftmax(nn.Module):
    def forward(self, x):                               # [B, C, H, W] -> [B, 2C]
        B, C, H, W = x.shape
        p = torch.softmax(x.reshape(B, C, H * W), -1).reshape(B, C, H, W)
        ys = torch.linspace(-1, 1, H, device=x.device)
        xs = torch.linspace(-1, 1, W, device=x.device)
        ex = (p.sum(2) * xs).sum(-1)
        ey = (p.sum(3) * ys).sum(-1)
        return torch.cat([ex, ey], -1)


def random_shift(img, pad=4):
    """Shift each image by up to `pad` pixels in x and y (edge pixels repeated), as in DrQ
    (Kostrikov et al., 2020). Training-time augmentation: the student must not memorize where
    things sit in the frame, which varies anyway with the randomized camera pose."""
    B, C, H, W = img.shape
    x = nn.functional.pad(img.float(), (pad, pad, pad, pad), mode="replicate")
    ox = torch.randint(0, 2 * pad + 1, (B,))
    oy = torch.randint(0, 2 * pad + 1, (B,))
    rows = (oy[:, None] + torch.arange(H))[:, None, :, None].expand(B, C, H, W + 2 * pad)
    x = x.gather(2, rows)
    cols = (ox[:, None] + torch.arange(W))[:, None, None, :].expand(B, C, H, W)
    return x.gather(3, cols).to(img.dtype)


class Student(nn.Module):
    def __init__(self, channels=4, n_act=4, keypoints=32, n_proprio=N_PROPRIO):
        super().__init__()
        self.enc = nn.Sequential(
            nn.Conv2d(channels, 32, 5, stride=2, padding=2), nn.ELU(),      # 64 -> 32
            nn.Conv2d(32, 32, 3, padding=1), nn.ELU(),
            nn.Conv2d(32, keypoints, 3, padding=1),
            SpatialSoftmax())
        self.norm = ObsNorm(n_proprio)
        self.head = mlp(2 * keypoints + n_proprio, (256, 256), n_act)

    @classmethod
    def from_state_dict(cls, sd):
        """Rebuild a saved student with its own input and output sizes (wrist students are larger)."""
        last = max(k for k in sd if k.startswith("head.") and k.endswith(".bias"))
        net = cls(n_act=sd[last].shape[0], n_proprio=sd["norm.mean"].shape[0])
        net.load_state_dict(sd)
        return net

    def forward(self, img_u8, proprio):
        """img_u8: uint8 [B, 4, 64, 64]; proprio: float [B, N_PROPRIO]."""
        kp = self.enc(img_u8.float() / 255.0)
        return self.head(torch.cat([kp, self.norm(proprio)], -1))
