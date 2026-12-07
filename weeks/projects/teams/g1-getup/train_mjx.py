"""Train the get-up policy with Brax PPO on MJX, then export it for the laptop.

Runs on a GPU (Colab, Kaggle; see train_getup_colab.ipynb, which writes this file
and its two neighbours into the runtime and calls `main`). Also runs on CPU JAX
with tiny settings, which is how it was smoke-tested:

    python train_mjx.py --steps 20000 --envs 8 --out checkpoints/smoke.npz

Output: one .npz with the policy MLP and the observation normaliser, read by
`policy_np.py` -- the laptop needs no JAX to run the result. Before writing it,
the export is checked against Brax's own inference function on 256 observations.
Also saves `<out>.pkl` (the raw Brax params, for resuming or inspection) and
`<out>.csv` (the training curve: one row per evaluation).
"""

from __future__ import annotations

import argparse
import csv
import functools
import pathlib
import pickle
import time

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent

# Brax PPO hyperparameters: Playground's Go1Getup / G1 settings (locomotion_params.py,
# playground 0.2.0), with the G1's episode length.
PPO = dict(
    # Brax runs whole blocks: 163,840 steps per update x 10 resets x (num_evals - 1), and
    # rounds num_timesteps UP to a multiple of that (run 1: 50M asked, 65.5M run). This pair
    # divides exactly: 30 intervals of 3,276,800 steps = 98.3M, one evaluation, progress
    # line and saved policy every ~5 min. Measured: Kaggle T4 x2 11,500 steps/s (about
    # 2.4 h for 98.3M); Colab T4 4,800 steps/s.
    num_timesteps=98_304_000,
    num_evals=31,
    reward_scaling=1.0,
    normalize_observations=True,
    action_repeat=1,
    unroll_length=20,
    num_minibatches=32,
    num_updates_per_batch=4,
    discounting=0.97,
    learning_rate=3e-4,
    entropy_cost=1e-2,
    num_envs=4096,
    batch_size=256,
    max_grad_norm=1.0,
    clipping_epsilon=0.2,
    # New random falls 10 times per evaluation interval. Without this (Brax's default 0)
    # Playground's wrapper replays each env's FIRST start forever: 2048 envs = 2048 falls.
    num_resets_per_eval=10,
)
NETWORK = dict(policy_hidden_layer_sizes=(512, 256, 128),
               value_hidden_layer_sizes=(512, 256, 128),
               policy_obs_key="state", value_obs_key="privileged_state")


def patch_jax():
    """JAX 0.11 removed two functions brax/flax still call (see soc4180.jax_compat)."""
    import importlib

    import jax
    import jax.numpy as jnp
    import jax.core as jax_core

    for name in ("jax.extend.core", "jax._src.core", "jax.core"):
        try:
            fn = getattr(importlib.import_module(name), "get_opaque_trace_state", None)
        except Exception:  # noqa: BLE001
            continue
        if fn is not None:
            jax_core.get_opaque_trace_state = fn
            break
    if not hasattr(jax, "device_put_replicated"):
        def device_put_replicated(x, devices):
            devices = list(devices)
            if len(devices) == 1:
                return jax.tree.map(lambda leaf: jax.device_put(jnp.asarray(leaf)[None], devices[0]), x)
            # Several GPUs (Kaggle T4 x2): one copy PER DEVICE, leading axis sharded over the
            # devices, as the removed function did. Stacking on one device breaks Brax's _unpmap.
            import numpy as onp
            mesh = jax.sharding.Mesh(onp.array(devices), ("d",))
            sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec("d"))

            def rep(leaf):
                leaf = jnp.asarray(leaf)
                parts = [jax.device_put(leaf[None], d) for d in devices]
                return jax.make_array_from_single_device_arrays((len(devices),) + leaf.shape, sharding, parts)
            return jax.tree.map(rep, x)
        jax.device_put_replicated = device_put_replicated


def write_npz(params, path: pathlib.Path):
    """The deterministic policy as plain arrays (normaliser + MLP). Returns (mean, std)."""
    norm, policy = params[0], params[1]
    mean, std = norm.mean, norm.std
    if isinstance(mean, dict):                       # dict observations: keep the actor's key
        mean, std = mean[NETWORK["policy_obs_key"]], std[NETWORK["policy_obs_key"]]
    layers = policy["params"]
    names = sorted(layers, key=lambda n: int(n.split("_")[-1]))
    arrays = {"obs_mean": np.asarray(mean, np.float32), "obs_std": np.asarray(std, np.float32),
              "n_layers": np.array(len(names))}
    for i, n in enumerate(names):
        arrays[f"W{i}"] = np.asarray(layers[n]["kernel"], np.float32)
        arrays[f"b{i}"] = np.asarray(layers[n]["bias"], np.float32)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **arrays)
    return mean, std


def export(params, path: pathlib.Path, make_inference_fn, env) -> float:
    """Write the deterministic policy to .npz and check it against Brax. Returns max error."""
    import jax
    import jax.numpy as jp

    from policy_np import NumpyPolicy

    mean, std = write_npz(params, path)

    # The check: the same observations through Brax's inference and through numpy.
    infer = jax.jit(make_inference_fn(params, deterministic=True))
    state = jax.jit(env.reset)(jax.random.PRNGKey(123))
    obs_size = state.obs["state"].shape[-1]
    rng = np.random.default_rng(0)
    obs = rng.normal(0, 1, (256, obs_size)).astype(np.float32) * np.asarray(std) + np.asarray(mean)
    priv = jp.zeros((256, state.obs["privileged_state"].shape[-1]))
    a_brax, _ = infer({"state": jp.asarray(obs), "privileged_state": priv}, jax.random.PRNGKey(0))
    a_np = NumpyPolicy(path)(obs)
    return float(np.max(np.abs(np.asarray(a_brax) - a_np)))


def main(steps: int = PPO["num_timesteps"], envs: int = PPO["num_envs"], fall_mode: str = "any",
         out: str = "checkpoints/getup_mjx.npz", seed: int = 0, evals: int = PPO["num_evals"],
         batch_size: int = PPO["batch_size"], minibatches: int = PPO["num_minibatches"],
         resume: str | None = None):
    """Train, saving `<out>_latest.pkl/.npz/.csv` and `<out>_steps/<out>_<steps>.npz` at
    every evaluation.

    resume: a `.pkl` from an earlier run (e.g. "checkpoints/getup_mjx_latest.pkl" after a
    disconnect). Training continues from those weights; `steps` is then the number of
    MORE steps to run (Brax counts from 0 again).
    """
    patch_jax()
    import jax
    from brax.training.agents.ppo import networks as ppo_networks
    from brax.training.agents.ppo import train as ppo
    from mujoco_playground import wrapper

    from getup_mjx import G1GetUp

    print(f"jax {jax.__version__} on {jax.devices()}; fall_mode={fall_mode}, {steps:,} steps, {envs} envs")
    env = G1GetUp(config_overrides={"fall_mode": fall_mode})
    # Evaluate on falls only (drop_prob 1): "standing" then counts get-ups, not balance
    # from a standing start. (Run 1 evaluated with 20 % standing starts.)
    eval_env = G1GetUp(config_overrides={"fall_mode": "any", "obs_noise": 0.0, "drop_prob": 1.0})
    import getup_core as core
    terms = list(core.REWARD_SCALES)
    ep_len = env._config.episode_length

    out = pathlib.Path(out)
    if not out.is_absolute():
        out = HERE / out
    out.parent.mkdir(parents=True, exist_ok=True)   # before training: never lose a run at the save
    latest = out.with_name(out.stem + "_latest.npz")
    # one small policy per evaluation, named by the step count, for `project.py --curve`
    history = out.with_name(out.stem + "_steps")
    history.mkdir(exist_ok=True)
    curve = []
    t0 = time.time()
    last = {"steps": 0, "t": t0}

    def write_curve(path):
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["steps", "seconds", "steps_per_s", "reward", "standing"] + terms)
            w.writeheader()
            w.writerows(curve)

    def progress(num_steps, metrics):
        now = time.time()
        rate = (num_steps - last["steps"]) / max(now - last["t"], 1e-9) if num_steps else 0.0
        last.update(steps=num_steps, t=now)
        row = {"steps": int(num_steps), "seconds": round(now - t0, 1), "steps_per_s": round(rate),
               "reward": float(metrics.get("eval/episode_reward", np.nan)),
               "standing": float(metrics.get("eval/episode_standing", np.nan))}
        # each reward term, averaged per step (unscaled): torso_height 0.24 = pelvis at
        # 0.24 x 0.75 m on average; feet_under near 1 = feet planted under the pelvis.
        for k in terms:
            row[k] = round(float(metrics.get(f"eval/episode_reward/{k}", np.nan)) / ep_len, 4)
        curve.append(row)
        print(f"{row['steps']:>12,} steps  {row['seconds']:>7.0f} s  {row['steps_per_s']:>6,} steps/s  "
              f"eval reward {row['reward']:8.2f}  standing steps/episode {row['standing']:6.1f}  "
              f"| per step: height {row['torso_height']:.2f}  feet_under {row['feet_under']:.2f}  "
              f"upright {row['orientation']:.2f}  lift_torso {row.get('lift_torso', float('nan')):.2f}", flush=True)
        write_curve(latest.with_suffix(".csv"))

    def save_latest(current_step, make_policy, params):
        # Called by Brax at every evaluation: a disconnect loses at most one interval.
        if current_step == 0:
            return
        with open(latest.with_suffix(".pkl"), "wb") as f:
            pickle.dump(jax.device_get(params), f)
        write_npz(params, latest)
        write_npz(params, history / f"{out.stem}_{int(current_step):010d}.npz")

    restore = None
    if resume:
        rp = pathlib.Path(resume)
        rp = rp if rp.is_absolute() else HERE / rp
        with open(rp, "rb") as f:
            restore = pickle.load(f)
        print(f"resuming from {rp}")

    params = dict(PPO, num_timesteps=steps, num_envs=envs, num_evals=evals, seed=seed,
                  batch_size=batch_size, num_minibatches=minibatches,
                  episode_length=env._config.episode_length)
    make_inference_fn, trained, _ = ppo.train(
        environment=env, eval_env=eval_env, wrap_env_fn=wrapper.wrap_for_brax_training,
        network_factory=functools.partial(ppo_networks.make_ppo_networks, **NETWORK),
        progress_fn=progress, policy_params_fn=save_latest, restore_params=restore, **params)
    print(f"trained in {time.time() - t0:.0f} s")

    with open(out.with_suffix(".pkl"), "wb") as f:
        pickle.dump(jax.device_get(trained), f)
    write_curve(out.with_suffix(".csv"))
    err = export(trained, out, make_inference_fn, eval_env)
    print(f"exported {out} ({out.stat().st_size / 1e6:.2f} MB); numpy vs brax max |action diff| = {err:.2e}")
    if err > 1e-3:
        raise RuntimeError("numpy export disagrees with Brax inference; do not use this .npz")
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--steps", type=int, default=PPO["num_timesteps"])
    p.add_argument("--envs", type=int, default=PPO["num_envs"])
    p.add_argument("--evals", type=int, default=PPO["num_evals"])
    p.add_argument("--batch-size", type=int, default=PPO["batch_size"])
    p.add_argument("--minibatches", type=int, default=PPO["num_minibatches"])
    p.add_argument("--fall-mode", choices=["any", "supine"], default="any")
    p.add_argument("--out", default="checkpoints/getup_mjx.npz")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--resume", default=None, help="a *_latest.pkl to continue from")
    a = p.parse_args()
    main(a.steps, a.envs, a.fall_mode, a.out, a.seed, a.evals, a.batch_size, a.minibatches, a.resume)
