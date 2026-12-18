"""Torch-free pieces for worker processes: an environment worker and a numpy policy.

Why this file exists (measured on a 16 GB Windows laptop, 2026-12-03): every worker of
stable-baselines3's SubprocVecEnv imports stable_baselines3, hence torch with its CUDA
libraries, and commits ~1.8 GB of memory before it has stepped once. Sixteen of them do
not fit: MuJoCo then dies loading the G1 ("qhull error ... insufficient memory") and
the run crashes. The workers here import only numpy, gymnasium and soc4180 (MuJoCo).

Nothing in this file may import torch or stable_baselines3 at module level.
"""

from __future__ import annotations

import os
import sys

import numpy as np

# Measured on the 16 GB laptop (2026-12-03): one G1PushEnv worker commits ~0.9 GB
# (import mujoco 0.38, soc4180.envs 0.45, the env 0.9); the parent with torch + PPO ~1.8.
WORKER_GB, PARENT_GB, SPARE_GB = 0.95, 2.0, 1.5


def free_commit_gb() -> float:
    """Memory that can still be committed (RAM + page file). Windows refuses beyond it."""
    if os.name == "nt":
        import ctypes

        class MS(ctypes.Structure):
            _fields_ = [("len", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [
                (n, ctypes.c_ulonglong) for n in ("tp", "ap", "tpf", "apf", "tv", "av", "aev")]
        m = MS(); m.len = ctypes.sizeof(MS)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
        return m.apf / 2**30
    try:
        import psutil
        return psutil.virtual_memory().available / 2**30
    except ImportError:
        return 8.0


def pick_envs(limit: int = 16) -> int:
    """The most training environments (16, 8, 4, 2, 1: divisors of the 4096-step rollout)
    whose processes fit in the memory free now."""
    if sys.platform == "darwin":
        # macOS has no commit limit (swap grows) and "available" reads ~6 GB of 24 with a
        # browser open, which picked 2. 8 ran fine on the team Mac (2026-12-04).
        return min(limit, 8)
    free = free_commit_gb()
    for n in (16, 8, 4, 2, 1):
        if n <= limit and PARENT_GB + n * WORKER_GB + SPARE_GB <= free:
            return n
    return 1


def pick_jobs(cores: int) -> int:
    """Evaluation worker processes that fit in memory (each one G1PushEnv, no torch)."""
    if sys.platform == "darwin":                           # see pick_envs; 10 ran fine
        return max(1, min(cores, 10))
    free = free_commit_gb()
    return max(1, min(cores, int((free - PARENT_GB - SPARE_GB) / WORKER_GB)))


# -----------------------------------------------------------------------------
# Training: an environment worker speaking SubprocVecEnv's protocol.
# -----------------------------------------------------------------------------
def make_push_env(world: dict, seed: int, index: int):
    """One training environment, as every worker builds it (picklable: a plain function)."""
    from soc4180.envs import G1PushEnv

    env = G1PushEnv(push_max=200.0, world=world)
    env.reset(seed=1000 * seed + index)
    return env


def worker(remote, parent_remote, make, args) -> None:
    """A copy of stable_baselines3's subproc_vec_env._worker without the SB3 import."""
    parent_remote.close()
    env = make(*args)
    while True:
        try:
            cmd, data = remote.recv()
            if cmd == "step":
                observation, reward, terminated, truncated, info = env.step(data)
                done = terminated or truncated
                info["TimeLimit.truncated"] = truncated and not terminated
                reset_info = {}
                if done:
                    info["terminal_observation"] = observation
                    observation, reset_info = env.reset()
                remote.send((observation, reward, done, info, reset_info))
            elif cmd == "reset":
                options = {"options": data[1]} if data[1] else {}
                observation, reset_info = env.reset(seed=data[0], **options)
                remote.send((observation, reset_info))
            elif cmd == "close":
                env.close()
                remote.close()
                break
            elif cmd == "get_spaces":
                remote.send((env.observation_space, env.action_space))
            elif cmd == "env_method":
                remote.send(getattr(env, data[0])(*data[1], **data[2]))
            elif cmd == "get_attr":
                remote.send(getattr(env, data))
            elif cmd == "has_attr":
                remote.send(hasattr(env, data))
            elif cmd == "set_attr":
                remote.send(setattr(env, data[0], data[1]))
            elif cmd == "is_wrapped":
                remote.send(False)
            elif cmd == "render":
                remote.send(env.render())
            else:
                raise NotImplementedError(f"`{cmd}` is not implemented in the worker")
        except (EOFError, KeyboardInterrupt):
            break


def light_subproc_vec_env(world: dict, seed: int, n: int):
    """SubprocVecEnv whose workers run `worker` above instead of SB3's (parent side only)."""
    import multiprocessing as mp

    from stable_baselines3.common.vec_env import SubprocVecEnv
    from stable_baselines3.common.vec_env.base_vec_env import VecEnv

    class LightSubprocVecEnv(SubprocVecEnv):
        def __init__(self):                               # SB3's __init__, with our worker
            self.waiting, self.closed = False, False
            ctx = mp.get_context("spawn")
            self.remotes, self.work_remotes = zip(*[ctx.Pipe() for _ in range(n)])
            self.processes = []
            for i, (work_remote, remote) in enumerate(zip(self.work_remotes, self.remotes)):
                p = ctx.Process(target=worker, args=(work_remote, remote, make_push_env, (world, seed, i)),
                                daemon=True)
                p.start()
                self.processes.append(p)
                work_remote.close()
            self.remotes[0].send(("get_spaces", None))
            obs_space, act_space = self.remotes[0].recv()
            VecEnv.__init__(self, n, obs_space, act_space)

        def env_is_wrapped(self, wrapper_class, indices=None):
            # Answered here, never sent: SB3 sends the wrapper CLASS (its Monitor), and
            # unpickling it in the worker imports stable_baselines3 and torch (+860 MB each,
            # measured). Our workers build bare G1PushEnvs, so nothing is wrapped.
            return [False] * len(self._get_indices(indices))

    return LightSubprocVecEnv()


# -----------------------------------------------------------------------------
# Evaluation: an SB3 MlpPolicy's deterministic action, in numpy.
# -----------------------------------------------------------------------------
def extract_policy(path) -> dict:
    """Read a PPO checkpoint (parent process, needs torch) -> plain numpy arrays."""
    import torch
    from stable_baselines3 import PPO

    agent = PPO.load(path, device="cpu")
    pol = agent.policy
    layers = []
    for m in pol.mlp_extractor.policy_net:
        if isinstance(m, torch.nn.Linear):
            layers.append(("linear", m.weight.detach().numpy().copy(), m.bias.detach().numpy().copy()))
        elif isinstance(m, torch.nn.Tanh):
            layers.append(("tanh", None, None))
        elif isinstance(m, torch.nn.ReLU):
            layers.append(("relu", None, None))
        else:
            raise ValueError(f"unsupported layer {m!r} in {path}")
    a = pol.action_net
    layers.append(("linear", a.weight.detach().numpy().copy(), a.bias.detach().numpy().copy()))
    space = agent.action_space
    return {"layers": layers, "low": space.low.copy(), "high": space.high.copy()}


def numpy_policy(spec: dict):
    """obs -> the same action as agent.predict(obs, deterministic=True)."""
    layers, low, high = spec["layers"], spec["low"], spec["high"]

    def act(obs):
        x = np.asarray(obs, np.float32)
        for kind, W, b in layers:
            if kind == "linear":
                x = W @ x + b
            elif kind == "tanh":
                x = np.tanh(x)
            else:
                x = np.maximum(x, 0.0)
        return np.clip(x, low, high).astype(np.float32)

    return act
