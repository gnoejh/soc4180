"""P8: learned push recovery -- which domain randomisation helps, and in which test?

    uv run weeks/projects/teams/Fantastico/project.py                      # the grid, results.csv, CHECK, replay
    uv run weeks/projects/teams/Fantastico/project.py --no-viewer          # headless (what check-ins run)
    uv run weeks/projects/teams/Fantastico/project.py --episodes 3 --no-viewer   # quick, noisy
    uv run weeks/projects/teams/Fantastico/project.py --direction 0        # pushes from behind (+x), exact size
    uv run weeks/projects/teams/Fantastico/project.py --any-direction      # random direction (harder; see TRAP)
    uv run weeks/projects/teams/Fantastico/project.py --replay "PPO random" --world "heavy (+15 kg)" --force 100
                                                    # replay only: no grid, results.csv untouched
    # macOS: the viewer needs mjpython -- .venv/bin/mjpython weeks/projects/teams/Fantastico/project.py --replay ...

    # the stretch: train a policy with ONE randomisation (checkpoints/push_<name>_s<seed>.zip)
    uv run weeks/projects/teams/Fantastico/project.py --train mass --steps 3000000

Built from the project template (weeks/projects/templates/project_template.py), week 9's
lab (weeks/09-scale-and-robustness/lab.py: WORLDS, PUSHES, survived) and the old
training script (git show 7e79ce0:weeks/12-robustness/robust.py).

THE TWIN. "PPO random_sK" against "PPO nominal_sK" for each training seed K in SEEDS
(retrained here by run_all.py; week 9's "PPO random"/"PPO nominal" stay as a reference): the same G1PushEnv, observation, network,
PPO settings and 3 M steps; ONE thing differs -- the worlds the training episodes drew
from (week 9's RANDOM_WORLD: friction x0.3-1.2, torso mass -5..+10 kg, servo stiffness
x0.7-1.3, against the nominal world). Both are tested on the same episodes: episode k
uses seed k, so the moment of the push and the starting crouch are identical.

THE MEASUREMENT. For every test world, policy and push force: how many of --episodes
episodes stood (a shove of EXACTLY N newtons for 0.2 s, at a random moment in 1-3 s).
A policy's THRESHOLD in a world is the largest force up to which every force stood in
at least STAND_FRACTION of the episodes. Thresholds are compared, never a float read off
a fall (falls are chaotic across machines).

Baseline measured in week 9 (10 episodes, sideways), episodes stood:
    nominal       PPO nominal 80 N 10/10, 100 N 0/10   PPO random 100 N 9/10, 120 N 1/10
    heavy +15 kg  PPO nominal 80 N 8/10                PPO random 120 N 10/10
    ice 0.2       PPO nominal 100 N 6/10               PPO random 120 N 5/10
    weak kp 0.6   PPO nominal 80 N 3/10                PPO random 80 N 10/10, 100 N 0/10
Re-measure them on your laptop first: only the margins carry across machines.

TRAP. Pushes of exact size and direction. Random-direction pushes are harder (front
and back) and once made randomisation look useless; --any-direction is a separate
test, not the main one.

Needs `uv sync --extra rl` (gymnasium, stable-baselines3, torch).
"""

from __future__ import annotations

import argparse
import csv
import os
import pathlib
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import mujoco
import numpy as np

import soc4180

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parents[3]                       # teams/<team> -> projects -> weeks -> repo
WEEK9 = REPO / "weeks" / "09-scale-and-robustness" / "checkpoints"
CHECKPOINTS = HERE / "checkpoints"

# =============================================================================
# 1. CHANGE: the question and the prediction -- written and DATED in proposal.md
#    BEFORE the first real run. Frozen 2026-12-04 (proposal.md, sections 2 and 5).
# =============================================================================
QUESTION = ("In which test worlds does PPO trained with domain randomisation survive a larger "
            "exact sideways shove than the same PPO trained in the nominal world, and by how much?")
PREDICTION = ("(2026-12-04) For every seed K, PPO random_sK's threshold is at least 20 N above "
              "PPO nominal_sK's in nominal, heavy (+15 kg), ice (friction 0.2) and weak servos "
              "(kp 0.6); the largest gap, about 40 N, with +15 kg; with +25 kg the gap is below "
              "20 N (both fall at low forces). Because the policy never sees mass, friction or kp, "
              "random learned one response for the whole training range (mass -5..+10 kg, "
              "friction 0.3-1.2, kp 0.7-1.3) that carries a little past its edges, while nominal "
              "is fitted to one world; +25 kg is 15 kg past the edge, beyond anything either felt.")

SEEDS = (0, 1, 2)                             # training seeds (run_all.py --seeds 0 1 2)
YOURS, TWIN = "PPO random_s{}", "PPO nominal_s{}"   # the pair the CHECK compares, {} = the seed
STAND_FRACTION = 0.8                          # a force "stands" if >= 80 % of episodes stand (8 of 10)
MARGIN = 20.0                                 # CHECK: for EVERY seed, yours >= twin + MARGIN N ...
CHECK_WORLDS = ("nominal", "heavy (+15 kg)",  # ... in these worlds; +25 kg is left out: the
                "ice (friction 0.2)",         # prediction says no gap there (still printed)
                "weak servos (kp 0.6)")


# =============================================================================
# 2. CHANGE: the test worlds and the pushes.
#    friction: scale on every surface's friction; mass: kg added to the torso;
#    kp: scale on every servo's stiffness (damping follows, same damping ratio).
#    Training ranges (RANDOM_WORLD): friction 0.3-1.2, mass -5..+10, kp 0.7-1.3.
# =============================================================================
TEST_WORLDS = {
    "nominal": dict(friction=1.0, mass=0.0, kp=1.0),
    "heavy (+15 kg)": dict(friction=1.0, mass=15.0, kp=1.0),      # outside training (+10 max)
    "heavy (+25 kg)": dict(friction=1.0, mass=25.0, kp=1.0),      # far outside
    "ice (friction 0.2)": dict(friction=0.2, mass=0.0, kp=1.0),   # outside (0.3 min)
    "weak servos (kp 0.6)": dict(friction=1.0, mass=0.0, kp=0.6), # outside (0.7 min)
}
FORCES = (0, 60, 80, 100, 120, 140)   # newtons, 0.2 s on the torso


# =============================================================================
# 3. CHANGE (stretch): the training worlds. Each one-parameter world randomises ONE
#    of week 9's three ranges and holds the other two nominal -- a twin of "random".
# =============================================================================
def training_worlds():
    from soc4180.envs import NOMINAL_WORLD, RANDOM_WORLD

    one = lambda k: {**NOMINAL_WORLD, k: RANDOM_WORLD[k]}
    return {
        "nominal": dict(NOMINAL_WORLD),
        "random": dict(RANDOM_WORLD),
        "mass": one("mass"),
        "friction": one("friction"),
        "kp": one("kp"),
    }


# =============================================================================
# 4. The policies under test: obs (42 numbers) -> 12 leg residuals in [-1, 1].
#    Week 9's two checkpoints, plus every checkpoint you trained (checkpoints/*.zip).
# =============================================================================
def policy_files(ckdir=CHECKPOINTS) -> dict:
    """name -> checkpoint: week 9's two, then every finished push_*.zip in `ckdir`."""
    files = {"PPO nominal": WEEK9 / "push_nominal.zip", "PPO random": WEEK9 / "push_random.zip"}
    for p in sorted(pathlib.Path(ckdir).glob("push_*.zip")):
        files["PPO " + p.stem.removeprefix("push_")] = p
    return files


def extract_policies(files: dict) -> dict:
    """Parent process: each checkpoint -> plain numpy weights (light_vec.extract_policy)."""
    from light_vec import extract_policy

    return {name: extract_policy(path) for name, path in files.items()}


def load_policies(specs: dict) -> dict:
    """numpy weights -> obs -> action. No torch: a worker that imports torch commits
    ~1.8 GB on Windows, and ten of them do not fit in a 16 GB laptop (light_vec.py)."""
    from light_vec import numpy_policy

    def hold(obs):
        return np.zeros(12, np.float32)

    return {"hold": hold, **{name: numpy_policy(spec) for name, spec in specs.items()}}


# =============================================================================
# 5. One episode: one world, one exact push -> one row of results.csv.
# =============================================================================
def run_episode(env, policy, world: dict, force: float, episode: int, direction, *, record=False):
    env.world = {k: (v, v) for k, v in world.items()}     # this world, every episode
    env.push_max = max(force, 1.0)
    obs, _ = env.reset(seed=episode)                       # seed k: same push moment for every policy
    if direction is None:                                  # random direction, exactly `force` N
        env.push_force *= force / max(np.linalg.norm(env.push_force), 1e-9)
    else:                                                  # degrees: 0 = +x (from behind), 90 = +y (sideways)
        a = np.radians(direction)
        env.push_force = force * np.array([np.cos(a), np.sin(a)])
    frames, fell = [], False
    while True:
        obs, _, terminated, truncated, _ = env.step(policy(obs))
        if record:
            frames.append(env.data.qpos.copy())
        if terminated:                                     # tilt past 44.4 degrees
            fell = True
            break
        if truncated:
            break
    row = {"fell": int(fell), "seconds": round(float(env.data.time), 2),
           "push_at_s": round(float(env.push_time), 2)}
    return (row, frames) if record else row


# -- worker processes: each loads the policies and one env once, then runs whole cells --
_W: dict = {}


def _init_worker(specs):
    from soc4180.envs import G1PushEnv

    _W["env"] = G1PushEnv()
    _W["pols"] = load_policies(specs)


def _run_cell(job):
    wname, pname, force, episodes, direction = job
    env, policy = _W["env"], _W["pols"][pname]
    rows = []
    for k in range(episodes):
        r = run_episode(env, policy, TEST_WORLDS[wname], force, k, direction)
        rows.append({"world": wname, "policy": pname, "direction": "any" if direction is None else direction,
                     "force_N": force, "episode": k, **r})
    return rows


# =============================================================================
# 6. The method: sweep, results.csv, the table, thresholds, the CHECK.
# =============================================================================
def threshold(rows, world, policy, episodes):
    """Largest force up to which every tested force stood in >= STAND_FRACTION of episodes."""
    best = None
    for f in FORCES:
        stood = sum(1 for r in rows if r["world"] == world and r["policy"] == policy
                    and r["force_N"] == f and not r["fell"])
        if stood < STAND_FRACTION * episodes:
            break
        best = f
    return best


def evaluate(args) -> int:
    direction = None if args.any_direction else args.direction
    files = policy_files(args.checkpoints)
    names = list(files)
    jobs = [(w, p, f, args.episodes, direction) for w in TEST_WORLDS for p in ["hold"] + names for f in FORCES]
    print(f"QUESTION   {QUESTION}\nPREDICTION {PREDICTION}\n")
    print(f"policies: {', '.join(['hold'] + names)}")
    if not args.jobs:
        from light_vec import pick_jobs
        args.jobs = pick_jobs(max(1, (os.cpu_count() or 2) - 2))
    print(f"{len(jobs)} cells x {args.episodes} episodes on {args.jobs} processes; push "
          f"{'in a random direction' if direction is None else f'at {direction:g} deg'}, 0.2 s\n")

    t0, rows = time.time(), []
    with ProcessPoolExecutor(args.jobs, initializer=_init_worker, initargs=(extract_policies(files),)) as pool:
        for cell in pool.map(_run_cell, jobs):
            rows.extend(cell)
    out = pathlib.Path(args.out)
    with out.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    print(f"{len(rows)} episodes in {time.time() - t0:.0f} s -> {out}\n")

    print(f"episodes stood out of {args.episodes}")
    print(f"{'world':22s} {'policy':16s} " + " ".join(f"{f:>5} N" for f in FORCES) + "   threshold")
    for wname in TEST_WORLDS:
        for pname in ["hold"] + names:
            counts = [sum(1 for r in rows if r["world"] == wname and r["policy"] == pname
                          and r["force_N"] == f and not r["fell"]) for f in FORCES]
            th = threshold(rows, wname, pname, args.episodes)
            print(f"{wname:22s} {pname:16s} " + " ".join(f"{c:7d}" for c in counts)
                  + f"   {'-' if th is None else f'{th} N':>9}")
        print()

    verdicts = []
    for seed in SEEDS:
        yours, twin = YOURS.format(seed), TWIN.format(seed)
        missing = [n for n in (yours, twin) if n not in names]
        if missing:                                        # a missing policy fails the CHECK, loudly
            print(f"seed {seed}: no checkpoint for {', '.join(missing)} -> NOT (train it first)")
            verdicts.append(False)
            continue
        for wname in CHECK_WORLDS or TEST_WORLDS:
            y, tw = threshold(rows, wname, yours, args.episodes), threshold(rows, wname, twin, args.episodes)
            ok = y is not None and (tw is None or y >= tw + MARGIN)
            verdicts.append(ok)
            print(f"seed {seed}  {wname:22s} {yours} {y} N   {twin} {tw} N   {'ok' if ok else 'NOT'}")
        print()
    print(f"CHECK {'PASS' if all(verdicts) else 'FAIL'}  (rule: for every seed in {list(SEEDS)}, "
          f"{YOURS.format('K')}'s threshold >= {TWIN.format('K')}'s + {MARGIN:g} N in "
          f"{'every test world' if CHECK_WORLDS is None else ', '.join(CHECK_WORLDS)}; "
          f"a force stands if >= {STAND_FRACTION:.0%} of {args.episodes} episodes stand)")
    return 0


def replay(args) -> int:
    from soc4180.envs import G1PushEnv

    files = policy_files(args.checkpoints)
    pols = load_policies(extract_policies({k: v for k, v in files.items() if k == args.replay}))
    if args.replay not in pols:
        print(f"no policy '{args.replay}'; choose from: hold, {', '.join(files)}")
        return 1
    env = G1PushEnv()
    direction = None if args.any_direction else args.direction
    row, frames = run_episode(env, pols[args.replay], TEST_WORLDS[args.world], args.force, 0, direction, record=True)
    print(f"\nreplaying '{args.replay}' in '{args.world}', {args.force:g} N at t = {row['push_at_s']} s: "
          f"{'FELL at ' + str(row['seconds']) + ' s' if row['fell'] else 'stood'} (close the window to stop)")
    deadline = time.time() + float(os.environ.get("SOC4180_AUTOCLOSE") or 1e12)
    try:
        viewer = soc4180.launch_viewer(env.model, env.data, passive=True)
    except RuntimeError as e:
        if "mjpython" not in str(e):
            raise
        print(f'macOS: the viewer needs mjpython. Run:\n  .venv/bin/mjpython {pathlib.Path(__file__).relative_to(REPO)} '
              f'--replay "{args.replay}" --world "{args.world}" --force {args.force:g}')
        return 0
    with viewer:
        while viewer.is_running() and time.time() < deadline:
            for q in frames:
                if not viewer.is_running() or time.time() > deadline:
                    break
                env.data.qpos[:] = q; mujoco.mj_forward(env.model, env.data); viewer.sync()
                time.sleep(env.control_dt)
            time.sleep(0.5)
    return 0


# =============================================================================
# 7. Training (the stretch): PPO with the settings week 9's checkpoints were made with.
# =============================================================================
ROLLOUT = 4096      # steps per PPO update: week 9's 16 environments x 256


def train(args) -> int:
    import torch
    from stable_baselines3 import PPO
    from stable_baselines3.common.callbacks import BaseCallback
    from stable_baselines3.common.vec_env import VecMonitor

    import json

    from light_vec import free_commit_gb, light_subproc_vec_env, pick_envs

    torch.set_num_threads(max(1, min(4, (os.cpu_count() or 2) // 2)))
    world = training_worlds()[args.train]
    print(f"training world '{args.train}': " + ", ".join(f"{k} {lo:g}..{hi:g}" for k, (lo, hi) in world.items()))

    ckdir = pathlib.Path(args.checkpoints)
    name = f"push_{args.train}_s{args.seed}"
    out = ckdir / f"{name}.zip"
    partial = ckdir / "partial" / f"{name}.zip"           # saved every --save-every steps
    curve_part = partial.with_suffix(".csv")
    meta_part = partial.with_suffix(".json")
    if out.exists():
        print(f"{out} already exists: delete it to train again")
        return 0

    # How many environments: as many as fit in memory (--envs 0), 16 at most. Each update
    # still sees ROLLOUT steps (envs x n_steps), as week 9's (16 x 256). A resumed run
    # keeps the count it started with.
    if meta_part.exists():
        envs = json.loads(meta_part.read_text(encoding="utf-8"))["envs"]
    else:
        envs = args.envs or pick_envs()
    if ROLLOUT % envs:
        print(f"--envs must divide {ROLLOUT} (1, 2, 4, 8, 16, ...)")
        return 1
    n_steps = ROLLOUT // envs
    print(f"{envs} environments x {n_steps} steps per update ({free_commit_gb():.1f} GB of memory free)")
    # Workers without torch (light_vec.py): SB3's own SubprocVecEnv workers import torch
    # and commit ~1.8 GB each on Windows; 16 of them ran a 16 GB laptop out of memory.
    venv = VecMonitor(light_subproc_vec_env(world, args.seed, envs))
    rows = []
    if partial.exists():                                  # resume after a crash, a closed lid, Ctrl-C
        agent = PPO.load(partial, env=venv, device="cpu")
        if curve_part.exists():
            rows = [tuple(float(x) for x in line.split(","))
                    for line in curve_part.read_text(encoding="utf-8").splitlines()[1:] if line]
        print(f"resuming {partial} at {agent.num_timesteps:,} steps")
    else:
        # log_std_init=-2: week 8's lesson -- with std 1.0 the sampled robot falls before
        # the push ever arrives, and PPO learns only about falling.
        agent = PPO("MlpPolicy", venv, n_steps=n_steps, batch_size=1024, n_epochs=5, learning_rate=3e-4,
                    gamma=0.99, seed=args.seed, device="cpu", verbose=0,
                    policy_kwargs=dict(log_std_init=-2.0, net_arch=[128, 128]))
    done0 = agent.num_timesteps

    def write_curve(path):
        lines = ["steps,seconds,episode_length,episode_return"] + [",".join(f"{x:g}" for x in r) for r in rows]
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    class Progress(BaseCallback):
        def __init__(self):
            super().__init__()
            self.t0 = time.time() - (rows[-1][1] if rows else 0)
            self.next = (done0 // 100_000 + 1) * 100_000
            self.save_at = (done0 // args.save_every + 1) * args.save_every

        def _on_step(self):
            n = self.num_timesteps
            if n >= self.next:
                buf = self.model.ep_info_buffer
                if buf:
                    L, R = np.mean([e["l"] for e in buf]), np.mean([e["r"] for e in buf])
                    el = time.time() - self.t0
                    rows.append((n, round(el), round(L), round(R, 1)))
                    eta = (args.steps - n) * (time.time() - t_run) / max(n - done0, 1)
                    print(f"   {n:9,} / {args.steps:,} steps  {el / 60:6.1f} min  episode length {L:4.0f} of 250, "
                          f"return {R:6.1f}   (~{eta / 60:.0f} min left)", flush=True)
                self.next += 100_000
            if n >= self.save_at:
                partial.parent.mkdir(parents=True, exist_ok=True)
                self.model.save(partial); write_curve(curve_part)
                meta_part.write_text(json.dumps({"envs": envs}), encoding="utf-8")
                self.save_at += args.save_every
            return True

    remaining = args.steps - done0
    print(f"PPO for {args.steps:,} steps on {envs} processes (seed {args.seed}); "
          f"{remaining:,} to go; saved every {args.save_every:,} to {partial}")
    t_run = time.time()
    if remaining > 0:
        agent.learn(total_timesteps=remaining, callback=Progress(), reset_num_timesteps=False)
    venv.close()
    ckdir.mkdir(parents=True, exist_ok=True)
    agent.save(out)
    write_curve(out.with_suffix(".csv"))
    out.with_suffix(".json").write_text(json.dumps(
        {"world": args.train, "seed": args.seed, "steps": int(agent.num_timesteps), "envs": envs,
         "n_steps": n_steps, "batch_size": 1024, "n_epochs": 5, "learning_rate": 3e-4, "gamma": 0.99,
         "log_std_init": -2.0, "net_arch": [128, 128]}, indent=1), encoding="utf-8")
    for f in (partial, curve_part, meta_part):
        f.unlink(missing_ok=True)
    print(f"saved {out} ({out.stat().st_size / 1024:.0f} kB) and its learning curve "
          f"({(time.time() - t_run) / 60:.1f} min); the evaluation tests it as 'PPO {name.removeprefix('push_')}'")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--episodes", type=int, default=10, help="episodes per cell (seeds 0..N-1)")
    ap.add_argument("--direction", type=float, default=90.0, help="push direction, degrees (90 = sideways +y)")
    ap.add_argument("--any-direction", action="store_true", help="random push direction (a separate test)")
    ap.add_argument("--jobs", type=int, default=0, help="worker processes (0: as many as fit in memory)")
    ap.add_argument("--out", default=str(HERE / "results.csv"))
    ap.add_argument("--no-viewer", action="store_true")
    ap.add_argument("--replay", default=None,
                    help="ONLY replay this policy (no grid, results.csv untouched); a plain run replays YOURS "
                         "after the grid. On macOS the viewer needs .venv/bin/mjpython")
    ap.add_argument("--world", default="nominal", choices=list(TEST_WORLDS), help="world of the replay")
    ap.add_argument("--force", type=float, default=100.0, help="push of the replay, N")
    ap.add_argument("--train", choices=["nominal", "random", "mass", "friction", "kp"],
                    help="train a policy in this world instead of evaluating")
    ap.add_argument("--steps", type=int, default=3_000_000, help="PPO timesteps (= week 9, a fair twin)")
    ap.add_argument("--envs", type=int, default=0, help="training environments (0: as many as fit in memory)")
    ap.add_argument("--seed", type=int, default=0, help="training seed")
    ap.add_argument("--save-every", type=int, default=200_000, help="save a resumable copy every N steps")
    ap.add_argument("--checkpoints", default=str(CHECKPOINTS), help="folder of trained policies")
    args = ap.parse_args(argv)

    try:
        import stable_baselines3  # noqa: F401
    except ImportError:
        print("This project needs stable-baselines3: run `uv sync --extra rl` once, then try again.")
        return 1

    if args.train:
        return train(args)
    if args.replay:                      # the demo: replay only, never overwrite results.csv
        return replay(args)
    args.replay = YOURS.format(SEEDS[0])
    code = evaluate(args)
    if code or args.no_viewer or soc4180.is_colab():
        return code
    return replay(args)


if __name__ == "__main__":
    sys.exit(main())
