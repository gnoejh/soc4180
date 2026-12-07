"""P14 (own proposal): can a PPO policy make the G1 stand up from a random fall?

    uv run weeks/projects/teams/g1-getup/project.py                    # measure, write results.csv, CHECK
    uv run weeks/projects/teams/g1-getup/project.py --episodes 20      # quicker
    uv run weeks/projects/teams/g1-getup/project.py --demo             # viewer: random falls, policy gets up
    uv run weeks/projects/teams/g1-getup/project.py --demo --policy sb3 --seed 10042
    uv run weeks/projects/teams/g1-getup/project.py --video getup.mp4  # 6 random cases as a video
    uv run weeks/projects/teams/g1-getup/project.py --curve checkpoints/getup_mjx_steps
        # every policy saved during training (one per evaluation) on the same held-out
        # falls: stand-up rate against training steps -> curve_<folder>.csv

THE MEASUREMENT. Every policy faces the same held-out falls: seeds 10000.. (training
never saw them; the MJX run draws its falls from JAX's generator, SB3's from seeds
0-11999). Each fall: the G1 is released 1 m up with a random orientation and random
joint angles, settles for 1 s with its servos holding them, then the policy has
8 s. It STOOD UP if the pelvis is above 0.65 m and within 15 deg of vertical for
1 s without a break (getup_core.is_standing). Compared by counts, never by a float
from a fall (a fall is chaotic; README section 3, rule 5).

POLICIES (one row each in results.csv; a missing checkpoint is reported, not faked):
    mjx      Brax PPO on MJX, Colab, falls from any orientation    checkpoints/getup_mjx.npz
    twin     the same, trained only on falls onto the back         checkpoints/getup_mjx_supine.npz
    sb3      SB3 PPO on the laptop, falls from any orientation     checkpoints/getup_sb3.zip
    hold     servos hold the pose it landed in (action 0)          baseline
    limp     actuation disabled (soc4180.actuation_disabled)       baseline; ctrl 0 would NOT be limp
"""

from __future__ import annotations

import argparse
import csv
import os
import pathlib
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import getup_core as core  # noqa: E402

# =============================================================================
# 1. The question, the prediction and the CHECK rule -- written BEFORE the first
#    real run, dated.
# =============================================================================
QUESTION = ("From what fraction of random falls does a PPO policy make the G1 stand up "
            "(pelvis > 0.65 m, tilt < 15 deg, held 1 s) within 8 s?")
PREDICTION = "TODO (date): 40 % for mjx; the supine-only twin 40 %, because ___."
CHECK_MIN = 0.50          # PASS needs mjx to stand up from at least this fraction ...
CHECK_MARGIN = 0.20       # ... and beat the twin by at least this much.
MAIN, TWIN = "mjx", "twin"

CHECKPOINTS = {
    "mjx": HERE / "checkpoints" / "getup_mjx.npz",
    "twin": HERE / "checkpoints" / "getup_mjx_supine.npz",
    "sb3": HERE / "checkpoints" / "getup_sb3.zip",
    # Run 4, after the check: two branches of the run-3 twin, same budget, one change.
    "twin_more": HERE / "checkpoints" / "getup_twin_more.npz",   # A: back falls only, more steps
    "twin_all": HERE / "checkpoints" / "getup_twin_all.npz",     # B: then all fall types
}
POLICIES = ["mjx", "twin", "twin_more", "twin_all", "sb3", "hold", "limp"]
FIRST_TEST_SEED = 10_000
FIELDS = ["policy", "seed", "label", "stood", "t_stand", "max_pelvis_z", "final_pelvis_z"]


# =============================================================================
# 2. Policies: obs (93 numbers) -> action (29 numbers in [-1, 1]).
# =============================================================================
def load_policy(name):
    """Return (act_fn, limp) or None when the checkpoint is missing."""
    if name == "hold":
        return (lambda obs: np.zeros(core.NU)), False
    if name == "limp":
        return (lambda obs: np.zeros(core.NU)), True
    path = CHECKPOINTS[name] if name in CHECKPOINTS else pathlib.Path(name)   # or a .npz path
    if not path.exists():
        return None
    if path.suffix == ".npz":
        from policy_np import NumpyPolicy

        return NumpyPolicy(path), False
    import pickle

    from stable_baselines3 import PPO

    model = PPO.load(path, device="cpu")
    with open(str(path.with_suffix("")) + "_vecnorm.pkl", "rb") as f:
        rms = pickle.load(f).obs_rms
    mean, std = rms.mean, np.sqrt(rms.var + 1e-8)
    return (lambda obs: model.predict(np.clip((obs - mean) / std, -10, 10), deterministic=True)[0]), False


# =============================================================================
# 3. One episode, measured. (The method below is the template's and stays.)
# =============================================================================
_ENV = None


def run_once(name, seed, record=False):
    global _ENV
    from getup_env import G1GetUpEnv

    if _ENV is None:                       # one environment per worker process
        _ENV = G1GetUpEnv(obs_noise=False, drop_prob=1.0)
    env = _ENV
    act, limp = load_policy(name)
    obs, info = env.reset(seed=seed)
    streak, t_stand, max_z, frames = 0, None, env.pelvis_z(), []
    if limp:
        env.model.opt.disableflags |= int(__import__("mujoco").mjtDisableBit.mjDSBL_ACTUATION)
    try:
        for i in range(core.EPISODE_STEPS):
            obs, _, term, _, inf = env.step(act(obs))
            if record:
                frames.append(env.data.qpos.copy())
            max_z = max(max_z, inf["pelvis_z"])
            streak = streak + 1 if inf["standing"] else 0
            if streak == core.STAND_HOLD_STEPS and t_stand is None:
                t_stand = (i + 1 - core.STAND_HOLD_STEPS) * core.CTRL_DT
            if term:
                break
    finally:
        env.model.opt.disableflags &= ~int(__import__("mujoco").mjtDisableBit.mjDSBL_ACTUATION)
    row = dict(policy=name, seed=seed, label=info["label"], stood=int(t_stand is not None),
               t_stand="" if t_stand is None else round(t_stand, 2),
               max_pelvis_z=round(max_z, 3), final_pelvis_z=round(env.pelvis_z(), 3))
    return (row, frames) if record else row


def _job(args):
    return run_once(*args)


def measure(names, episodes, workers):
    jobs = [(n, FIRST_TEST_SEED + k) for n in names for k in range(episodes)]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(_job, jobs, chunksize=4))


def table(rows, names):
    labels = sorted({r["label"] for r in rows})
    print(f"\n{'policy':<9} {'stood up':>12}  " + "  ".join(f"{lab:>9}" for lab in labels)
          + "   median t (s)")
    rates = {}
    for n in names:
        mine = [r for r in rows if r["policy"] == n]
        stood = sum(r["stood"] for r in mine)
        rates[n] = stood / len(mine)
        per = []
        for lab in labels:
            sub = [r for r in mine if r["label"] == lab]
            per.append(f"{sum(r['stood'] for r in sub):>3}/{len(sub):<3}  " if sub else " " * 9)
        ts = [r["t_stand"] for r in mine if r["stood"]]
        med = f"{np.median(ts):.2f}" if ts else "-"
        print(f"{n:<9} {stood:>4}/{len(mine):<3} {100 * rates[n]:4.0f}%  " + "  ".join(per) + f"   {med:>6}")
    return rates


def check(rates, missing):
    if MAIN in missing or TWIN in missing:
        need = sorted({MAIN, TWIN} & missing)
        print(f"CHECK FAIL: cannot judge -- missing checkpoint(s): {', '.join(need)}")
        return
    ok = rates[MAIN] >= CHECK_MIN and rates[MAIN] - rates[TWIN] >= CHECK_MARGIN
    print(f"CHECK {'PASS' if ok else 'FAIL'}: {MAIN} {100 * rates[MAIN]:.0f}% (need >= {100 * CHECK_MIN:.0f}%), "
          f"{TWIN} {100 * rates[TWIN]:.0f}% (need {MAIN} - {TWIN} >= {100 * CHECK_MARGIN:.0f} points)")


def curve(folder, episodes, workers):
    """Each saved policy in `folder` (`<name>_<steps>.npz`) on the same held-out falls."""
    folder = pathlib.Path(folder)
    folder = folder if folder.is_absolute() else HERE / folder
    files = sorted(folder.glob("*.npz"))
    if not files:
        print(f"no .npz files in {folder}")
        return
    t0 = time.time()
    rows = measure([str(f) for f in files], episodes, workers)
    out = HERE / f"curve_{folder.name}.csv"
    fields = ["steps", "stood", "episodes", "rate", "median_t_stand", "median_max_pelvis_z",
              "median_final_pelvis_z"]
    print(f"{len(files)} policies x {episodes} falls in {time.time() - t0:.0f} s -> {out.name}\n")
    print(f"{'steps':>13}  {'stood up':>12}   median t (s)   pelvis z: median max / final (m)")
    with open(out, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        for f in files:
            mine = [r for r in rows if r["policy"] == str(f)]
            stood = sum(r["stood"] for r in mine)
            ts = [r["t_stand"] for r in mine if r["stood"]]
            steps = int(f.stem.rsplit("_", 1)[-1])
            row = dict(steps=steps, stood=stood, episodes=len(mine), rate=round(stood / len(mine), 3),
                       median_t_stand=round(float(np.median(ts)), 2) if ts else "",
                       median_max_pelvis_z=round(float(np.median([r["max_pelvis_z"] for r in mine])), 3),
                       median_final_pelvis_z=round(float(np.median([r["final_pelvis_z"] for r in mine])), 3))
            w.writerow(row)
            print(f"{steps:>13,}  {stood:>4}/{len(mine):<3} {100 * row['rate']:4.0f}%   "
                  f"{row['median_t_stand'] or '-':>12}   {row['median_max_pelvis_z']:.2f} / "
                  f"{row['median_final_pelvis_z']:.2f}")


# =============================================================================
# 4. Demo: the viewer (laptop) or a video.
# =============================================================================
def best_available(choice):
    if choice:
        return choice
    return next((n for n in ("mjx", "sb3", "twin") if CHECKPOINTS[n].exists()), "hold")


def demo(policy, seed, slow=1.0):
    import mujoco
    import mujoco.viewer

    from getup_env import G1GetUpEnv

    env = G1GetUpEnv(obs_noise=False, drop_prob=1.0)
    act, limp = load_policy(policy)
    print(f"viewer: policy {policy}; a new random fall every {core.EPISODE_STEPS * core.CTRL_DT:.0f} s of robot time"
          f"{f' (slow motion x{slow:g})' if slow != 1 else ''} "
          "(close the window to stop)")
    with mujoco.viewer.launch_passive(env.model, env.data) as viewer:
        while viewer.is_running():
            obs, info = env.reset(seed=seed)
            print(f"  seed {seed}: landed {info['label']}", flush=True)
            streak, said = 0, False
            for i in range(core.EPISODE_STEPS):
                t0 = time.perf_counter()
                obs, _, term, _, inf = env.step(act(obs))
                streak = streak + 1 if inf["standing"] else 0
                if streak == core.STAND_HOLD_STEPS and not said:
                    print(f"    stood up at {(i + 1 - streak) * core.CTRL_DT:.2f} s", flush=True)
                    said = True
                viewer.sync()
                if not viewer.is_running() or term:
                    break
                time.sleep(max(0.0, slow * core.CTRL_DT - (time.perf_counter() - t0)))
            if not said:
                print("    did not stand up", flush=True)
            seed += 1


def video(path, policy, seed, cases=6):
    import mujoco

    import soc4180
    from soc4180.render import _new_renderer

    from getup_env import G1GetUpEnv

    env = G1GetUpEnv(obs_noise=False, drop_prob=1.0)
    frames = []
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.distance, cam.azimuth, cam.elevation = 3.0, 120.0, -15.0
    with _new_renderer(env.model, 640, 480) as r:
        for k in range(cases):
            row, qposes = run_once(policy, seed + k, record=True)
            print(f"  seed {seed + k}: {row['label']}, stood {bool(row['stood'])}")
            for q in qposes[::2]:                       # 25 fps from 50 Hz
                env.data.qpos[:] = q
                mujoco.mj_forward(env.model, env.data)
                cam.lookat[:] = env.data.xpos[env.c.pelvis]
                r.update_scene(env.data, camera=cam)
                frames.append(r.render())
    soc4180.save_video(frames, path, fps=25)
    print("wrote", path)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--episodes", type=int, default=100)
    p.add_argument("--policies", nargs="*", default=POLICIES)
    p.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    p.add_argument("--demo", action="store_true")
    p.add_argument("--slow", type=float, default=1.0, help="for --demo: slow motion factor (4 = four times slower)")
    p.add_argument("--video", default=None)
    p.add_argument("--policy", default=None, help="for --demo/--video (default: best checkpoint found)")
    p.add_argument("--seed", type=int, default=FIRST_TEST_SEED)
    p.add_argument("--curve", default=None, help="a folder of saved policies (<name>_<steps>.npz)")
    a = p.parse_args()

    if a.curve:
        return curve(a.curve, a.episodes, a.workers)
    if a.demo:
        return demo(best_available(a.policy), a.seed, a.slow)
    if a.video:
        return video(a.video, best_available(a.policy), a.seed)

    print("QUESTION  ", QUESTION)
    print("PREDICTION", PREDICTION)
    missing = {n for n in a.policies if n in CHECKPOINTS and not CHECKPOINTS[n].exists()}
    for n in sorted(missing):
        print(f"  (no {CHECKPOINTS[n].relative_to(HERE)}: '{n}' skipped)")
    names = [n for n in a.policies if n not in missing]
    t0 = time.time()
    rows = measure(names, a.episodes, a.workers)
    with open(HERE / "results.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} episodes in {time.time() - t0:.0f} s -> results.csv")
    rates = table(rows, names)
    check(rates, missing)


if __name__ == "__main__":
    main()
