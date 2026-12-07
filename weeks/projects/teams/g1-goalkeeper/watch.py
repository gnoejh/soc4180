"""Watch single shots in the MuJoCo viewer, without running the sweep.

    uv run mjpython weeks/projects/teams/g1-goalkeeper/watch.py              # the three shots below
    uv run mjpython weeks/projects/teams/g1-goalkeeper/watch.py --shot yours 6 0.3 1.0 --shot twin 6 0.3 1.0
    uv run mjpython weeks/projects/teams/g1-goalkeeper/watch.py --slow 1     # real time

On a Mac the viewer needs `mjpython` (it ships with mujoco); on Windows and Linux use
`python`. Each shot is simulated once, then replayed in a loop; close the window to stop.
`--slow 4` plays four times slower than real time, so a 6 m/s shot (0.45 s) is visible.

This counts nothing and writes nothing: it only shows what happens in the shots you pick.
"""

from __future__ import annotations

import argparse
import os
import sys
import time

import mujoco

import soc4180

import project as P

# (controller, speed m/s, aim y m, aim z m): the shots test_keeper.py pointed at.
DEFAULT_SHOTS = [
    ("yours", 6.0, 0.3, 1.0),     # the arm's good zone: palm within 2 mm of the target
    ("yours", 6.0, -0.1, 1.2),    # high and central: choose_hand picked the far hand, 66 cm off
    ("yours", 6.0, 0.1, 0.3),     # low: the hand cannot get down there (44 cm off)
]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--shot", nargs=4, action="append", metavar=("CONTROLLER", "SPEED", "Y", "Z"),
                    help="a shot to watch; repeat for several (default: three shots)")
    ap.add_argument("--slow", type=float, default=4.0, help="slow-motion factor (1 = real time)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    shots = [(c, float(s), float(y), float(z)) for c, s, y, z in args.shot] if args.shot else DEFAULT_SHOTS

    g1 = P.KeeperG1()                     # the robot, its ball and the goal
    films = []
    for name, speed, y, z in shots:
        if name not in P.CONTROLLERS:
            print(f"unknown controller {name!r}: use one of {list(P.CONTROLLERS)}")
            return 1
        frames: list = []
        row = P.run_once(g1, P.CONTROLLERS[name], speed, (y, z), args.seed, frames=frames)
        label = (f"{name}: {speed:g} m/s at y {y:+g}, z {z:g} -> "
                 f"{'SAVED' if row['saved'] else 'GOAL'}{', FELL' if row['fell'] else ''}"
                 f"  (palm {row['palm_distance_at_crossing_m']} m from the ball at the crossing)")
        films.append((label, frames))
        print(label)

    if soc4180.is_colab():
        return 0
    deadline = time.time() + float(os.environ.get("SOC4180_AUTOCLOSE") or 1e12)
    dt = args.slow / g1.CONTROL_HZ
    print(f"\nplaying {len(films)} shot(s) at 1/{args.slow:g} speed; close the window to stop")
    with soc4180.launch_viewer(g1.model, g1.data, passive=True) as viewer:
        while viewer.is_running() and time.time() < deadline:
            for label, frames in films:
                print(f"  now: {label}")
                for q in frames:
                    if not viewer.is_running() or time.time() > deadline:
                        return 0
                    g1.data.qpos[:] = q
                    mujoco.mj_forward(g1.model, g1.data)
                    viewer.sync()
                    time.sleep(dt)
                time.sleep(1.0)
    return 0


if __name__ == "__main__":
    sys.exit(main())
