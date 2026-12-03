"""G1 goalkeeper: a ball is shot at the goal, the G1 puts a palm in its way.

    uv run weeks/projects/teams/g1-goalkeeper/project.py                 # sweep, table, results.csv, replay
    uv run weeks/projects/teams/g1-goalkeeper/project.py --no-viewer     # headless
    uv run weeks/projects/teams/g1-goalkeeper/project.py --speeds 4 8 --seeds 0 1 2 --no-viewer
    uv run weeks/projects/teams/g1-goalkeeper/project.py --replay yours --speed 6 --aim 0.4 1.0

Term project (catalogue entry P14, our own proposal), built on the course's actions
library `soc4180.actions` and shaped like `weeks/projects/templates/project_template.py`.

THE SET-UP. The G1 stands in its home stance at the origin, facing +x. A ball
(radius 0.06 m, 0.4 kg) starts 3 m in front of it and is thrown so that, untouched,
it crosses the HAND PLANE (x = 0.30 m) at the aim point (y, z) with horizontal speed
`speed`. Gravity acts on it; nothing else does until something touches it.

    GOAL       the shot is CONCEDED if the ball gets behind the keeper (x < -0.25 m)
               inside the goal mouth (|y| < 0.75 m, z < 1.5 m) within 2.5 s.
               Anything else (blocked, deflected wide, dropped in front) is SAVED.
    yours      OURS TO WRITE: at the moment of the shot the keeper is given the
               ball's position and velocity and must get a hand in its way.
    twin       the same robot, the same shots, the same seeds; it stands still.
               It still saves the shots that hit its body.

The method (weeks/projects/README.md, section 3): the PREDICTION is written before the
first real run; the twin changes one thing; every number comes from results.csv; the
CHECK rule is frozen before the final runs; a fall is judged by margins, never by a float.

THREE FUNCTIONS ARE EMPTY and raise NotImplementedError until we write them: `throw`
(the shot), `crossing` (the prediction) and `yours` (the keeper). The twin, the goal
rule, the sweep, the table, the CHECK line and the replay are complete.
"""

from __future__ import annotations

import argparse
import csv
import os
import pathlib
import sys
import time

import mujoco
import numpy as np

import soc4180
from soc4180.actions import G1

HERE = pathlib.Path(__file__).resolve().parent

# =============================================================================
# 1. The question and the prediction. FILL IN THE PREDICTION BEFORE THE FIRST RUN.
# =============================================================================
QUESTION = ("How fast a shot can the G1 save by reaching to the predicted crossing "
            "point, compared with standing still?")
PREDICTION = "<write it in proposal.md first: a number, a unit and the reason>"
# The CHECK rule (draft; freeze it in week 14): PASS if, at every speed up to CHECK_SPEED,
# yours saves at least MARGIN more shots than the twin (summed over aims and seeds).
CHECK_SPEED = 6.0
MARGIN = 3

# The world of the experiment.
START = np.array([3.0, 0.0, 0.5])    # where the ball is thrown from (world, metres)
HAND_X = 0.30                        # the plane the keeper defends with its palms
LINE_X = -0.25                       # behind this, inside the mouth, it is a goal
MOUTH_Y, MOUTH_Z = 0.75, 1.5         # the goal mouth: |y| < 0.75, z < 1.5
SECONDS = 2.5                        # one shot is watched this long
G = 9.81

# The shots: every aim point (y, z) on the hand plane, at every speed.
AIMS = [(y, z) for z in (0.8, 1.0, 1.2) for y in (-0.5, -0.3, -0.1, 0.1, 0.3, 0.5)]
SPEEDS = [3.0, 4.0, 6.0, 8.0, 10.0]
JITTER = 0.03                        # each seed moves every aim by up to 3 cm


# =============================================================================
# 2. The keeper, and its twin (the same thing with ONE change).
#    A keeper is a function (g1, ball_pos, ball_vel) that drives the robot for
#    SECONDS using the actions library. It sees the ball once, at the shot.
# =============================================================================
REACH_SECONDS = 0.30                 # how long the arm takes to get there
DELAY = 0.0                          # reaction delay before the arm starts (s)
SWITCH_MARGIN = 0.02                 # the far hand must end this much closer to be chosen (m)


def crossing(pos, vel, x_plane=HAND_X):
    """Where and when a ball in free flight crosses the plane x = x_plane.

    The ball is at `pos` (x, y, z) with velocity `vel`; only gravity G acts on it.
    Return (point, t): the crossing point as np.array([x_plane, y, z]) and the time t
    in seconds until it gets there. The ball must be flying towards the plane (vx < 0).
    """
    t = (x_plane - pos[0]) / vel[0]               # x has no force on it: constant speed
    y = pos[1] + vel[1] * t                       # neither has y
    z = pos[2] + vel[2] * t - 0.5 * G * t**2      # z falls under gravity
    return np.array([x_plane, y, z]), float(t)


def to_robot(g1, point):
    """A world point -> the robot frame that `reach` expects (the inverse of g1.to_world)."""
    origin = g1.to_world(np.zeros(3))
    axes = np.column_stack([g1.to_world(e) - origin for e in np.eye(3)])
    return axes.T @ (point - origin)


def choose_hand(g1, target):
    """The hand on the ball's side, unless the other gets clearly closer to the target."""
    near, far = ("left", "right") if target[1] > 0 else ("right", "left")
    short = {hand: g1._reach_pose(hand, target)[1] for hand in (near, far)}   # metres short
    return far if short[far] < short[near] - SWITCH_MARGIN else near


def yours(g1, pos, vel):
    """The keeper: look once, wait DELAY, put one palm where the ball will cross, stay there.

    Runs the robot for SECONDS in total, like the twin. The arm takes REACH_SECONDS, so a
    ball arriving sooner than DELAY + REACH_SECONDS meets an arm that is still moving.
    """
    point, _ = crossing(pos, vel)
    target = to_robot(g1, point)
    hand = choose_hand(g1, target)
    if DELAY > 0:
        g1.hold(DELAY)
    g1.reach(hand, target, seconds=REACH_SECONDS,
             hold=max(SECONDS - DELAY - REACH_SECONDS, 0.0), back=False)


def twin(g1, pos, vel):
    """The twin: identical, except that it does not move."""
    g1.hold(SECONDS)


CONTROLLERS = {"yours": yours, "twin": twin}


# =============================================================================
# 3. One shot -> one row of numbers. Every key becomes a column of results.csv.
# =============================================================================
def throw(g1, aim, speed):
    """Place the ball at START, flying so that it crosses the hand plane at `aim`.

    TODO (Person 1). `aim` is (y, z) on the plane x = HAND_X; `speed` is the ball's
    horizontal speed in m/s. Work out the velocity that takes the ball from START to the
    aim point under gravity G, write the ball's position and velocity into the
    simulation, and return (position, velocity) as two arrays of 3 numbers.

    The ball is a free body: 7 numbers in qpos (x, y, z, then the quaternion 1, 0, 0, 0)
    starting at index `q`, and 6 in qvel (3 linear, 3 angular) starting at index `v`:
        q = g1._ball_q
        v = g1.model.jnt_dofadr[g1.model.body_jntadr[g1._ball]]
    Call mujoco.mj_forward(g1.model, g1.data) after writing them.
    """
    raise NotImplementedError("throw() is not written yet: see the TODO in project.py")


def run_once(g1, controller, speed, aim, seed, *, frames=None):
    rng = np.random.default_rng([seed, int(speed * 100), int(aim[0] * 100) + 100, int(aim[1] * 100)])
    aim = (aim[0] + rng.uniform(-JITTER, JITTER), aim[1] + rng.uniform(-JITTER, JITTER))
    g1.reset()
    seen = {"goal": False, "min_x": 9.0}

    def tick(robot):
        b = robot.ball_position()
        seen["min_x"] = min(seen["min_x"], float(b[0]))
        if b[0] < LINE_X and abs(b[1]) < MOUTH_Y and b[2] < MOUTH_Z:
            seen["goal"] = True
        if frames is not None:
            frames.append(robot.data.qpos.copy())

    g1.on_tick = tick
    pos, vel = throw(g1, aim, speed)
    controller(g1, pos, vel)
    g1.on_tick = None
    return {"speed_mps": speed, "aim_y_m": round(aim[0], 3), "aim_z_m": round(aim[1], 3),
            "seed": seed, "saved": int(not seen["goal"]), "fell": int(g1.fallen),
            "ball_min_x_m": round(seen["min_x"], 3)}


# =============================================================================
# 4. The method: sweep, write results.csv, print the table, decide the CHECK.
# =============================================================================
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--speeds", type=float, nargs="+", default=SPEEDS)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--out", default=str(HERE / "results.csv"))
    ap.add_argument("--no-viewer", action="store_true")
    ap.add_argument("--replay", choices=list(CONTROLLERS), default="yours")
    ap.add_argument("--speed", type=float, default=6.0, help="the speed of the replayed shot")
    ap.add_argument("--aim", type=float, nargs=2, default=[0.3, 1.0], metavar=("Y", "Z"))
    args = ap.parse_args(argv)

    print(f"QUESTION   {QUESTION}\nPREDICTION {PREDICTION}\n")
    g1 = G1()                                   # one robot, reset before every shot
    rows, t0 = [], time.time()
    for name, ctl in CONTROLLERS.items():
        for seed in args.seeds:
            for speed in args.speeds:
                for aim in AIMS:
                    rows.append({"controller": name, **run_once(g1, ctl, speed, aim, seed)})

    out = pathlib.Path(args.out)
    with out.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    print(f"{len(rows)} shots in {time.time() - t0:.0f} s -> {out}\n")

    n = len(AIMS) * len(args.seeds)
    count = lambda name, speed, key: sum(r[key] for r in rows if r["controller"] == name and r["speed_mps"] == speed)
    print(f"{'speed (m/s)':>12}  {'yours saved':>12}  {'twin saved':>11}  {'yours fell':>10}  {'twin fell':>9}   of {n} shots")
    verdicts = []
    for speed in args.speeds:
        y, tw = count("yours", speed, "saved"), count("twin", speed, "saved")
        print(f"{speed:>12g}  {y:>12}  {tw:>11}  {count('yours', speed, 'fell'):>10}  {count('twin', speed, 'fell'):>9}")
        if speed <= CHECK_SPEED:
            verdicts.append(y >= tw + MARGIN)
    print(f"\nCHECK {'PASS' if verdicts and all(verdicts) else 'FAIL'}  (rule: at every speed up to "
          f"{CHECK_SPEED:g} m/s, yours saves >= twin + {MARGIN} shots)")

    if args.no_viewer or soc4180.is_colab():
        return 0
    frames: list = []
    row = run_once(g1, CONTROLLERS[args.replay], args.speed, tuple(args.aim), args.seeds[0], frames=frames)
    deadline = time.time() + float(os.environ.get("SOC4180_AUTOCLOSE") or 1e12)
    print(f"\nreplaying {args.replay}: {args.speed:g} m/s at y {args.aim[0]:g}, z {args.aim[1]:g} -> "
          f"{'SAVED' if row['saved'] else 'GOAL'} (close the window to stop)")
    with soc4180.launch_viewer(g1.model, g1.data, passive=True) as viewer:
        while viewer.is_running() and time.time() < deadline:
            for q in frames:
                if not viewer.is_running() or time.time() > deadline:
                    break
                g1.data.qpos[:] = q; mujoco.mj_forward(g1.model, g1.data); viewer.sync()
                time.sleep(1.0 / g1.CONTROL_HZ)
            time.sleep(0.5)
    return 0


if __name__ == "__main__":
    sys.exit(main())
