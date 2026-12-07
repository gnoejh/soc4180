"""Train and load a small imitation policy for the G1 goalkeeper.

    uv run python weeks/projects/teams/g1-goalkeeper/train.py
    uv run python weeks/projects/teams/g1-goalkeeper/train.py --samples 256 --epochs 250

The policy learns the selected arm's joint targets from the existing IK keeper. It is
then evaluated in the same MuJoCo scene; the saved policy file is used by project.py.
PyTorch is in the project's `rl` extra.
"""

from __future__ import annotations

import argparse
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from torch import nn

HERE = Path(__file__).resolve().parent
DEFAULT_POLICY = HERE / "policy.pt"
ARM_JOINTS = ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow",
              "wrist_roll", "wrist_pitch", "wrist_yaw")


class ArmPolicy(nn.Module):
    """Map a target palm location and selected side to the seven arm joint angles."""

    def __init__(self):
        super().__init__()
        self.register_buffer("x_mean", torch.zeros(4))
        self.register_buffer("x_scale", torch.ones(4))
        self.register_buffer("y_mean", torch.zeros(7))
        self.register_buffer("y_scale", torch.ones(7))
        self.net = nn.Sequential(
            nn.Linear(4, 64),
            nn.Tanh(),
            nn.Linear(64, 64),
            nn.Tanh(),
            nn.Linear(64, 7),
        )

    def forward(self, inputs):
        normalized = (inputs - self.x_mean) / self.x_scale
        return self.net(normalized) * self.y_scale + self.y_mean


def _input(target, hand):
    target = np.asarray(target, dtype=float)
    if target.shape != (3,) or not np.isfinite(target).all():
        raise ValueError("target must be a finite 3D point")
    if hand not in ("left", "right"):
        raise ValueError("hand must be 'left' or 'right'")
    side = 1.0 if hand == "left" else -1.0
    return np.array([target[0], target[1], target[2], side], dtype=np.float32)


def _joint_values(model, pose, hand):
    return np.array([
        pose[model.jnt_qposadr[model.joint(f"{hand}_{name}_joint").id]]
        for name in ARM_JOINTS
    ], dtype=np.float32)


def train(samples=384, epochs=300, seed=4180, out=DEFAULT_POLICY):
    """Generate IK demonstrations, fit the policy, and save its state and metrics."""
    import project as P

    if samples < 32 or epochs < 1:
        raise ValueError("use at least 32 samples and one training epoch")

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    g1 = P.KeeperG1()
    home_seed = g1._seed.copy()
    home_pxy = g1._pxy.copy()
    inputs, labels = [], []
    attempts = 0
    while len(inputs) < samples and attempts < samples * 8:
        attempts += 1
        g1._seed = home_seed.copy()
        g1._pxy = home_pxy.copy()
        target = np.array([
            0.30,
            rng.uniform(-0.65, 0.65),
            rng.uniform(0.30, 1.20),
        ])
        hand = P.choose_hand(g1, target)
        pose, error = g1._reach_pose(hand, target)
        if error > 0.03:
            continue
        inputs.append(_input(target, hand))
        labels.append(_joint_values(g1.model, pose.q, hand))

    if len(inputs) < samples:
        raise RuntimeError(f"only collected {len(inputs)} reachable demonstrations after {attempts} attempts")

    x = torch.tensor(np.asarray(inputs))
    y = torch.tensor(np.asarray(labels))
    order = torch.randperm(samples)
    n_val = max(1, samples // 5)
    val_ids, train_ids = order[:n_val], order[n_val:]

    policy = ArmPolicy()
    policy.x_mean.copy_(x[train_ids].mean(dim=0))
    policy.x_scale.copy_(x[train_ids].std(dim=0).clamp_min(1e-3))
    policy.y_mean.copy_(y[train_ids].mean(dim=0))
    policy.y_scale.copy_(y[train_ids].std(dim=0).clamp_min(1e-3))
    optimizer = torch.optim.Adam(policy.parameters(), lr=1e-3)
    loss_fn = nn.MSELoss()
    for _ in range(epochs):
        policy.train()
        shuffled = train_ids[torch.randperm(len(train_ids))]
        for batch in shuffled.split(64):
            optimizer.zero_grad()
            loss = loss_fn(policy(x[batch]), y[batch])
            loss.backward()
            optimizer.step()

    policy.eval()
    with torch.no_grad():
        val_rmse = float(torch.sqrt(loss_fn(policy(x[val_ids]), y[val_ids])).item())
        train_rmse = float(torch.sqrt(loss_fn(policy(x[train_ids]), y[train_ids])).item())

    output = Path(out)
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "state_dict": policy.state_dict(),
        "samples": samples,
        "epochs": epochs,
        "seed": seed,
        "train_rmse_rad": train_rmse,
        "validation_rmse_rad": val_rmse,
    }, output)
    _load_policy.cache_clear()
    print(f"trained {samples} reachable IK demonstrations ({attempts} attempted) for {epochs} epochs")
    print(f"joint-angle RMSE: train {train_rmse:.4f} rad, validation {val_rmse:.4f} rad")
    print(f"saved policy: {output}")
    return train_rmse, val_rmse


@lru_cache(maxsize=4)
def _load_policy(path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    policy = ArmPolicy()
    policy.load_state_dict(checkpoint["state_dict"])
    policy.eval()
    return policy


def predict_arm(target, hand, path=DEFAULT_POLICY):
    """Infer seven commanded arm angles from a target point and selected hand."""
    policy_path = str(Path(path).resolve())
    policy = _load_policy(policy_path)
    with torch.no_grad():
        values = policy(torch.from_numpy(_input(target, hand))).numpy()
    return values.tolist()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--samples", type=int, default=384)
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--seed", type=int, default=4180)
    parser.add_argument("--out", type=Path, default=DEFAULT_POLICY)
    args = parser.parse_args(argv)
    train(args.samples, args.epochs, args.seed, args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
