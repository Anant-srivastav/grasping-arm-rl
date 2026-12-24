"""Shared behavior-cloning pieces: loading demos and the BC loss."""
import numpy as np
import torch


def load_demos(path, n_demos):
    z = np.load(path)
    starts, lens, cost = z["ep_start"], z["ep_len"], z["cost"]
    n = min(n_demos, len(starts))
    end = starts[n - 1] + lens[n - 1]
    return z["obs"][:end], z["act"][:end], starts[:n], lens[:n], int(cost[n - 1])


def bc_loss(pred, target):
    """Squared error for the movement numbers (x, y, z, and the wrist turn if there is one); for the gripper (an on/off switch: the env closes
    when the value is <= 0) a logistic loss on its sign. Squared error there averages +1 and -1
    near the decision and the cloned gripper wobbles open and shut, dropping the cube."""
    m = [i for i in range(pred.shape[1]) if i != 3]      # every output except the gripper
    move = ((pred[:, m] - target[:, m]) ** 2).mean()
    grip = torch.nn.functional.binary_cross_entropy_with_logits(pred[:, 3], (target[:, 3] > 0).float())
    return move + 0.1 * grip
