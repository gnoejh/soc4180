"""P8, the whole project in one command: check the setup, train, evaluate.

    .venv\\Scripts\\python.exe weeks\\projects\\teams\\Fantastico\\run_all.py --quick    # 2-3 min: does everything work?
    .venv\\Scripts\\python.exe weeks\\projects\\teams\\Fantastico\\run_all.py            # the real run (hours)
    .venv\\Scripts\\python.exe weeks\\projects\\teams\\Fantastico\\run_all.py --train-only
    .venv\\Scripts\\python.exe weeks\\projects\\teams\\Fantastico\\run_all.py --eval-only

What it does, in order:

  1. checks the environment: stable-baselines3 and torch installed, week 9's two
     checkpoints present, how many cores this laptop has;
  2. trains one PPO policy per training world in --worlds, for --steps each, one after
     another. Default: mass, friction, kp (each randomises ONE of week 9's three ranges),
     then random and nominal again with the same settings on this laptop, so every
     policy in the comparison was trained the same way (week 9's checkpoints stay in the
     table as a reference). As many environments as fit in memory (16, 8 or 4); every
     PPO update still sees 4,096 steps, as in week 9. Finished policies (checkpoints/push_<world>_s<seed>.zip) are skipped;
     an interrupted one resumes from checkpoints/partial/ (saved every 200k steps).
     So after a crash, a closed lid or Ctrl-C: run the same command again.
     Every training run's output is also written to logs/train_<world>_s<seed>.log;
  3. refuses to evaluate while PREDICTION in project.py still starts with "DRAFT":
     the prediction is written before the first real run (README, method rule 1);
  4. runs project.py's grid headless: week 9's two policies, yours, and `hold`, in
     every test world, at every force -> results.csv, the table, the CHECK line.

--quick trains 8,192 steps per world into quick/ and evaluates 2 episodes per cell
into quick/results.csv: a test of the pipeline, not a result (delete quick/ after).
"""

from __future__ import annotations

import argparse
import importlib.util
import os
import pathlib
import subprocess
import sys
import time

HERE = pathlib.Path(__file__).resolve().parent
PROJECT = HERE / "project.py"


def load_project():
    spec = importlib.util.spec_from_file_location("p8_project", PROJECT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def run(cmd, log: pathlib.Path | None = None) -> int:
    """Run a command, show its output live and copy it to `log`."""
    env = {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONWARNINGS": "ignore::UserWarning"}
    print("$ " + " ".join(str(c) for c in cmd), flush=True)
    fh = log.open("a", encoding="utf-8") if log else None
    p = subprocess.Popen([str(c) for c in cmd], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                         text=True, encoding="utf-8", errors="replace", env=env)
    try:
        for line in p.stdout:
            print(line, end="", flush=True)
            if fh:
                try:
                    fh.write(line); fh.flush()
                except OSError:                 # a failing log must not stop the training
                    fh = None
        return p.wait()
    except KeyboardInterrupt:
        p.terminate()
        print("\nstopped. Run the same command again to resume from the last save.")
        return 130
    finally:
        try:
            if fh:
                fh.close()
        except OSError:
            pass


def take_lock(path: pathlib.Path) -> bool:
    """One run at a time: two runs at once ran the laptop out of memory (2026-12-03)."""
    if path.exists():
        try:
            import psutil

            pid = int(path.read_text().strip() or 0)
            if pid and psutil.pid_exists(pid) and "python" in psutil.Process(pid).name().lower():
                print(f"another run_all.py is running (process {pid}). Wait for it, or close it first.\n"
                      f"(If none is running, delete {path}.)")
                return False
        except (ImportError, ValueError, OSError):
            pass
    path.write_text(str(os.getpid()))
    return True


def check_setup(mod) -> bool:
    ok = True
    for pkg in ("stable_baselines3", "torch", "gymnasium", "soc4180"):
        found = importlib.util.find_spec(pkg) is not None
        print(f"  {pkg:18s} {'ok' if found else 'MISSING -- run: uv sync --extra rl'}")
        ok &= found
    for name, path in list(mod.policy_files().items())[:2]:
        print(f"  {name:18s} {'ok' if path.exists() else 'MISSING: ' + str(path)}")
        ok &= path.exists()
    sys.path.insert(0, str(HERE))
    from light_vec import free_commit_gb, pick_envs, pick_jobs

    print(f"  cores              {os.cpu_count()}")
    print(f"  free memory        {free_commit_gb():.1f} GB (RAM + page file) -> {pick_envs()} training "
          f"environments, {pick_jobs(max(1, (os.cpu_count() or 2) - 2))} evaluation processes")
    print("  (close browsers and other heavy programs for more; never run two of these at once)")
    return ok


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--worlds", nargs="+", default=["mass", "friction", "kp", "random", "nominal"],
                    choices=["nominal", "random", "mass", "friction", "kp"], help="training worlds")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0], help="training seeds (one policy per world x seed)")
    ap.add_argument("--steps", type=int, default=3_000_000, help="PPO steps per policy (= week 9: a fair twin)")
    ap.add_argument("--envs", type=int, default=0, help="0: as many as fit in memory (16, 8, 4, ...)")
    ap.add_argument("--episodes", type=int, default=10)
    ap.add_argument("--jobs", type=int, default=0, help="0: as many as fit in memory")
    ap.add_argument("--quick", action="store_true", help="tiny run into quick/: tests the pipeline only")
    ap.add_argument("--train-only", action="store_true")
    ap.add_argument("--eval-only", action="store_true")
    args = ap.parse_args(argv)

    mod = load_project()
    print("1. setup")
    if not check_setup(mod):
        return 1

    if args.quick:
        ckdir, out, steps, episodes = HERE / "quick", HERE / "quick" / "results.csv", 8_192, 2
    else:
        ckdir, out, steps, episodes = HERE / "checkpoints", HERE / "results.csv", args.steps, args.episodes
    logs = (ckdir if args.quick else HERE) / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    lock = HERE / ".run_all.lock"
    if not take_lock(lock):
        return 3
    try:
        return stages(args, mod, ckdir, out, steps, episodes, logs)
    finally:
        lock.unlink(missing_ok=True)


def stages(args, mod, ckdir, out, steps, episodes, logs) -> int:
    py = sys.executable

    if not args.eval_only:
        todo = [(w, s) for s in args.seeds for w in args.worlds]
        print(f"\n2. training: {len(todo)} policies x {steps:,} steps -> {ckdir}")
        t0 = time.time()
        for i, (w, s) in enumerate(todo, 1):
            print(f"\n--- [{i}/{len(todo)}] world '{w}', seed {s}  ({(time.time() - t0) / 60:.0f} min so far)")
            code = run([py, PROJECT, "--train", w, "--seed", s, "--steps", steps, "--envs", args.envs,
                        "--checkpoints", ckdir], logs / f"train_{w}_s{s}.log")
            if code:
                print(f"training '{w}' stopped with code {code}; fix it, then run the same command again")
                return code
        print(f"\ntraining done in {(time.time() - t0) / 60:.0f} min")
        if args.train_only:
            return 0

    if not args.quick and mod.PREDICTION.lstrip().upper().startswith("DRAFT"):
        print("\n3. STOP before the evaluation: PREDICTION in project.py still starts with 'DRAFT'.\n"
              "   Write your prediction (a number and a reason) in project.py and proposal.md, date it,\n"
              "   commit it, then run:  run_all.py --eval-only")
        return 2

    print(f"\n4. evaluation: {episodes} episodes per cell -> {out}")
    return run([py, PROJECT, "--no-viewer", "--episodes", episodes, "--jobs", args.jobs,
                "--checkpoints", ckdir, "--out", out], logs / "evaluate.log")


if __name__ == "__main__":
    sys.exit(main())
