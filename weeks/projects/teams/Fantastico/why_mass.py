"""Why (role D): does the gap random - nominal grow with torso mass?

Hypothesis: the policy sees 42 numbers and NOT the mass, friction or kp. So PPO random
learned one "blind" response that works for any mass in -5..+10 kg, while PPO nominal is
fitted to one mass. Then (a) the threshold gap random_sK - nominal_sK grows with mass;
(b) in heavy worlds mass_sK is close to random_sK, while friction_sK and kp_sK are not.

This is a SEPARATE file: project.py is frozen together with the prediction. We import its
frozen pieces (policy_files, run_episode, threshold, FORCES, STAND_FRACTION) and only change
the worlds: torso mass +0, 5, 10, 15, 20, 25 kg, friction 1.0, kp 1.0, push sideways (90 deg).
Output: results_mass.csv (same columns as results.csv) and a table of thresholds.

    python why_mass.py --episodes 1 --forces 0 --out /tmp/mass_test.csv   # code check only
    python why_mass.py > logs/why_mass_run.log                            # the real run
    python why_mass.py --from-csv results_mass.csv > logs/why_mass.log    # reprint the tables, no simulation

Table (b) first took a mean over the seeds that HAVE a threshold and silently dropped the
seeds with "-" (they fall even with no push), which made weak families look stronger. It now
prints every seed's threshold ("80/-/60"), and table (c) adds the counts behind the "-".
"""
from __future__ import annotations

import argparse
import csv
import os
import pathlib
import re
import sys
import time
from concurrent.futures import ProcessPoolExecutor

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))                 # so spawned workers can `import project`

from project import (FORCES, STAND_FRACTION, extract_policies, load_policies,  # noqa: E402
                     policy_files, run_episode, threshold)

MASSES = (0, 5, 10, 15, 20, 25)               # kg added to the torso (training range: -5..+10)
DIRECTION = 90.0                              # degrees: sideways (+y), like the main test
FAMILIES = ("nominal", "random", "mass", "friction", "kp")


def mass_worlds() -> dict:
    return {f"mass +{m} kg": dict(friction=1.0, mass=float(m), kp=1.0) for m in MASSES}


# -- worker processes. On macOS/Windows they START FRESH (spawn): they re-import modules, so
#    a job carries the world DICT itself, never a name to look up in a global table. --
_W: dict = {}


def _init_worker(specs):
    from soc4180.envs import G1PushEnv

    _W["env"] = G1PushEnv()
    _W["pols"] = load_policies(specs)


def _run_cell(job):
    wname, world, pname, force, episodes = job
    env, policy = _W["env"], _W["pols"][pname]
    rows = []
    for k in range(episodes):
        r = run_episode(env, policy, world, force, k, DIRECTION)
        rows.append({"world": wname, "policy": pname, "direction": DIRECTION,
                     "force_N": force, "episode": k, **r})
    return rows


def _fmt(th):
    return "-" if th is None else f"{th}"


def _per_seed(rows, w, fam, seeds, episodes):
    return [threshold(rows, w, f"PPO {fam}_s{s}", episodes) for s in seeds]


def report(rows, names, episodes, forces):
    worlds = list(dict.fromkeys(r["world"] for r in rows))
    pols = ["hold"] + names

    print(f"episodes stood out of {episodes}")
    print(f"{'world':14s} {'policy':16s} " + " ".join(f"{f:>5} N" for f in forces) + "   threshold")
    for w in worlds:
        for p in pols:
            counts = [sum(1 for r in rows if r["world"] == w and r["policy"] == p
                          and r["force_N"] == f and not r["fell"]) for f in forces]
            print(f"{w:14s} {p:16s} " + " ".join(f"{c:7d}" for c in counts)
                  + f"   {_fmt(threshold(rows, w, p, episodes)):>9}")
        print()

    seeds = sorted({int(m.group(1)) for n in names if (m := re.fullmatch(r"PPO nominal_s(\d+)", n))})
    k = len(seeds)

    # (a) gap random_sK - nominal_sK, seed by seed. n/a = one side has no threshold ("-").
    print("(a) threshold gap  random_sK - nominal_sK  (N); n/a = a policy with no threshold")
    print(f"{'world':14s} " + " ".join(f"{'seed ' + str(s):>8s}" for s in seeds))
    for w in worlds:
        gaps = []
        for s in seeds:
            r_, n_ = (threshold(rows, w, f"PPO {fam}_s{s}", episodes) for fam in ("random", "nominal"))
            gaps.append("n/a" if r_ is None or n_ is None else f"{r_ - n_:+d}")
        print(f"{w:14s} " + " ".join(f"{g:>8s}" for g in gaps))
    print()

    # (b) the threshold of EVERY seed, by training family. "-" = falls with no push.
    print("(b) threshold of each seed (s0/s1/s2), N, by training family; '-' = falls with no push")
    print(f"{'world':14s} {'hold':>5s} " + " ".join(f"{fam:>12s}" for fam in FAMILIES))
    for w in worlds:
        cells = ["/".join(_fmt(t) for t in _per_seed(rows, w, fam, seeds, episodes)) for fam in FAMILIES]
        print(f"{w:14s} {_fmt(threshold(rows, w, 'hold', episodes)):>5s} " + " ".join(f"{c:>12s}" for c in cells))
    print()

    # (c) the counts behind the "-": pooled over the seeds, with no push and at 60 N
    for f in [x for x in (0, 60) if x in forces]:
        print(f"(c) episodes stood out of {episodes * k} ({k} seeds pooled), push {f} N")
        print(f"{'world':14s} " + " ".join(f"{fam:>9s}" for fam in FAMILIES))
        for w in worlds:
            cells = [sum(1 for r in rows if r["world"] == w and r["policy"] == f"PPO {fam}_s{s}"
                         and r["force_N"] == f and not r["fell"]) for fam in FAMILIES for s in seeds]
            pooled = [sum(cells[i * k:(i + 1) * k]) for i in range(len(FAMILIES))]
            print(f"{w:14s} " + " ".join(f"{c:9d}" for c in pooled))
        print()
    print("read: (a) does the gap grow with mass, seed by seed? (b) in heavy worlds is mass close to\n"
          "random, and friction / kp far from it? (c) how many episodes stand where a policy has no\n"
          "threshold. Use only these numbers (and results.csv) in the report.")


def read_rows(path):
    """results_mass.csv -> rows in the types project.threshold() expects."""
    with open(path, newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    for r in rows:
        r["force_N"] = int(float(r["force_N"]))
        r["episode"] = int(r["episode"])
        r["fell"] = int(r["fell"])
    return rows


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--episodes", type=int, default=10, help="episodes per cell (seeds 0..N-1)")
    ap.add_argument("--forces", type=float, nargs="+", default=list(FORCES), help="pushes, N")
    ap.add_argument("--jobs", type=int, default=0, help="worker processes (0: as many as fit in memory)")
    ap.add_argument("--out", default=str(HERE / "results_mass.csv"))
    ap.add_argument("--checkpoints", default=str(HERE / "checkpoints"))
    ap.add_argument("--from-csv", default=None, metavar="CSV",
                    help="no simulation: reprint the tables from an existing results_mass.csv")
    args = ap.parse_args(argv)

    if args.from_csv:
        rows = read_rows(args.from_csv)
        names = [n for n in dict.fromkeys(r["policy"] for r in rows) if n != "hold"]
        episodes = max(r["episode"] for r in rows) + 1
        forces = sorted({r["force_N"] for r in rows})
        print(f"tables reprinted from {pathlib.Path(args.from_csv).name} ({len(rows)} episodes, "
              f"{episodes} per cell); no simulation was run")
        print(f"a force stands if >= {STAND_FRACTION:.0%} of the episodes stand\n")
        report(rows, names, episodes, forces)
        return 0
    forces = [int(f) if float(f).is_integer() else f for f in args.forces]

    files = policy_files(args.checkpoints)
    names = list(files)
    worlds = mass_worlds()
    jobs = [(w, worlds[w], p, f, args.episodes) for w in worlds for p in ["hold"] + names for f in forces]
    if not args.jobs:
        from light_vec import pick_jobs
        args.jobs = pick_jobs(max(1, (os.cpu_count() or 2) - 2))
    print(f"mass sweep: {len(worlds)} worlds x {len(names) + 1} policies x {len(forces)} forces "
          f"x {args.episodes} episodes = {len(jobs) * args.episodes} episodes, "
          f"{args.jobs} processes, push sideways ({DIRECTION:g} deg), 0.2 s")
    print(f"a force stands if >= {STAND_FRACTION:.0%} of the episodes stand\n")

    t0, rows = time.time(), []
    with ProcessPoolExecutor(args.jobs, initializer=_init_worker,
                             initargs=(extract_policies(files),)) as pool:
        for cell in pool.map(_run_cell, jobs):
            rows.extend(cell)
    out = pathlib.Path(args.out)
    with out.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} episodes in {time.time() - t0:.0f} s -> {out}\n")
    report(rows, names, args.episodes, forces)
    return 0


if __name__ == "__main__":
    sys.exit(main())
