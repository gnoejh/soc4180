"""Run a policy trained with Brax on the laptop, in numpy (no JAX needed).

The .npz written by `train_mjx.export` holds the observation normaliser and the
policy MLP. Brax's PPO policy is: normalise the observation, an MLP with swish
activations, a last layer that outputs (mean, scale) for a tanh-squashed
Gaussian. The deterministic action is tanh(mean). `train_mjx.export` checks this
file against Brax's own inference before saving.
"""

from __future__ import annotations

import pathlib

import numpy as np


def _swish(x):
    return x / (1.0 + np.exp(-x))


class NumpyPolicy:
    def __init__(self, path):
        z = np.load(pathlib.Path(path))
        self.mean, self.std = z["obs_mean"], z["obs_std"]
        n = int(z["n_layers"])
        self.layers = [(z[f"W{i}"], z[f"b{i}"]) for i in range(n)]
        self.action_size = self.layers[-1][1].shape[0] // 2

    def __call__(self, obs) -> np.ndarray:
        x = (np.asarray(obs, np.float32) - self.mean) / self.std
        for i, (W, b) in enumerate(self.layers):
            x = x @ W + b
            if i < len(self.layers) - 1:
                x = _swish(x)
        return np.tanh(x[..., : self.action_size])
