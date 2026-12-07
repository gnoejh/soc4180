"""G1 goalkeeper: a ball is shot at the goal, the G1 puts a palm in its way.

    uv run weeks/projects/teams/g1-goalkeeper/project.py                 # sweep, table, results.csv, replay
    uv run weeks/projects/teams/g1-goalkeeper/project.py --no-viewer     # headless
    uv run weeks/projects/teams/g1-goalkeeper/project.py --speeds 4 8 --seeds 0 1 2 --no-viewer
    uv run weeks/projects/teams/g1-goalkeeper/project.py --speeds 6 --seeds 0 --delays 0 0.15 --no-viewer   # a small timed run
    uv run weeks/projects/teams/g1-goalkeeper/project.py --replay yours --speed 6 --aim 0.4 1.0

Term project (catalogue entry P14, our own proposal), built on the course's actions
library `soc4180.actions` and shaped like `weeks/projects/templates/project_template.py`.

THE SET-UP. The G1 stands in its home stance at the origin, facing +x. A ball
(radius 0.06 m, 0.4 kg) starts 3 m in front of it and is thrown so that, untouched,
it crosses the HAND PLANE (x = 0.30 m) at the aim point (y, z) with horizontal speed
`speed`. Gravity acts on it; nothing else does until something touches it.

    GOAL       the shot is CONCEDED if the ball crosses x = -0.25 m within 2.5 s
               with its centre inside the 1.5 m wide by 1.5 m high opening.
               Anything else (blocked, deflected wide, dropped in front) is SAVED.
    yours      at the moment of the shot the keeper is given the ball's position
               and velocity and must get a hand in its way.
    twin       the same robot, the same shots, the same seeds; it stands still.
               It still saves the shots that hit its body.

The method (weeks/projects/README.md, section 3): the PREDICTION is written before the
first real run; the twin changes one thing; every number comes from results.csv; the
CHECK rule is frozen before the final runs; a fall is judged by margins, never by a float.

`crossing` and `yours` are the keeper team's implementation. Person 1 owns `throw`,
the goal adjudication, and the shot/result measurements.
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
from soc4180.models import robot_path

HERE = pathlib.Path(__file__).resolve().parent

# =============================================================================
# 1. The question and the prediction. FILL IN THE PREDICTION BEFORE THE FIRST RUN.
# =============================================================================
QUESTION = ("At each shot speed, what is the longest reaction delay between the shot and the start "
            "of the reach at which the G1 goalkeeper still saves at least 3 more of 36 shots than "
            "a keeper that stands still?")
PREDICTION = ("0.15 s at 6 m/s: the ball travels 2.7 m to the hand plane in 2.7 / 6 = 0.45 s "
              "and the arm needs about 0.30 s, so the longest delay is 0.45 - 0.30 = 0.15 s "
              "(general rule: 2.7 / speed - 0.30 s). Written 2026-12-06, before the first sweep.")
# The CHECK rule : PASS if, at
# CHECK_SPEED with DELAY = CHECK_DELAY (our predicted longest delay), yours saves at least
# MARGIN more of the 36 shots than the twin IN EVERY SEED, and yours falls in none of them.
CHECK_SPEED = 6.0
CHECK_DELAY = 0.15
MARGIN = 3                           # provisional: check it against the twin's spread first

# The sweep (proposal section 4): the reaction delays tried for yours, and the seeds.
DELAYS = [round(0.05 * i, 2) for i in range(13)]   # 0, 0.05, ..., 0.6 s
SEEDS = [0, 1, 2]

# The world of the experiment. The opening is a simple, centre-based 1.5 m square:
# it is wide enough to count central and edge aims while leaving misses measurable.
# 2.5 s exceeds the slowest unobstructed shot's 1.08 s flight to LINE_X, leaving time
# for a deflection to settle without allowing a late ball to count as a goal.
START = np.array([3.0, 0.0, 0.5])    # where the ball is thrown from (world, metres)
HAND_X = 0.30                        # the plane the keeper defends with its palms
LINE_X = -0.25                       # behind this, inside the mouth, it is a goal
MOUTH_Y, MOUTH_Z = 0.75, 1.5         # the goal mouth: |y| < 0.75, z < 1.5
SECONDS = 2.5                        # one shot is watched this long
G = 9.81

# The 18 original mid/high aims plus low shots at 0.30, 0.45 and 0.60 m.
# Low shots are in the experiment; they test whether the keeper can cover below its hands.
AIMS = [(y, z) for z in (0.3, 0.45, 0.6, 0.8, 1.0, 1.2)
        for y in (-0.5, -0.3, -0.1, 0.1, 0.3, 0.5)]
SPEEDS = [3.0, 4.0, 6.0, 8.0, 10.0]
JITTER = 0.03                        # each seed moves every aim by up to 3 cm

# The goal frame on the goal line around the mouth above. SOLID_GOAL True: the posts and
# crossbar stop the ball (one that hits a post can bounce out), and the net catches it.
# False: the goal is only drawn and nothing collides with it. Part of the experiment:
# keep it fixed from the prediction on.
SOLID_GOAL = True
POST_RADIUS = 0.04
NET_DEPTH = 0.6
NET_WALL = 0.10      # half-thickness of the net's invisible catching walls (m)


def add_goal(spec):
    """Add posts, a crossbar and a net to an MjSpec, the mouth's inside edges on the rule's.

    The net you see is thin and never collides. When SOLID_GOAL is on, what catches the
    ball is invisible: thick walls behind the visible net, and a mat on the goal's floor.
    Both were measured necessary (8-12 m/s shots, the robot standing still):
      * a 5 mm wall lets a 12 m/s ball through: it sinks into the soft contact past the
        wall's middle and is pushed out of the back (it ended 5.6 m behind the goal);
      * a rigid wall throws the ball back, and it rolls out in front of the goal (up to
        1.5 m in front); the mat's rolling friction 0.05 stops it: every test ball ended
        0.5-0.8 m behind the goal line.
    """
    solid = 1 if SOLID_GOAL else 0
    white, net = [1.0, 1.0, 1.0, 1.0], [1.0, 1.0, 1.0, 0.25]
    r, w, h, d, t = POST_RADIUS, MOUTH_Y + POST_RADIUS, MOUTH_Z + POST_RADIUS, NET_DEPTH, NET_WALL
    cyl, box = mujoco.mjtGeom.mjGEOM_CYLINDER, mujoco.mjtGeom.mjGEOM_BOX
    frame = [  # (name, half sizes, centre, quaternion): what the ball can hit
        ("goal_post_left", [r, h / 2, 0], [LINE_X, +w, h / 2], [1, 0, 0, 0]),
        ("goal_post_right", [r, h / 2, 0], [LINE_X, -w, h / 2], [1, 0, 0, 0]),
        ("goal_crossbar", [r, w + r, 0], [LINE_X, 0, h], [0.7071068, 0.7071068, 0, 0]),
    ]
    for name, size, pos, quat in frame:
        spec.worldbody.add_geom(name=name, type=cyl, size=size, pos=pos, quat=quat, rgba=white,
                                contype=solid, conaffinity=solid)
    net_drawn = [  # (name, half sizes, centre): what you see, never collides
        ("goal_net_back", [0.005, w, h / 2], [LINE_X - d, 0, h / 2]),
        ("goal_net_left", [d / 2, 0.005, h / 2], [LINE_X - d / 2, +w, h / 2]),
        ("goal_net_right", [d / 2, 0.005, h / 2], [LINE_X - d / 2, -w, h / 2]),
        ("goal_net_top", [d / 2, w, 0.005], [LINE_X - d / 2, 0, h]),
    ]
    for name, size, pos in net_drawn:
        spec.worldbody.add_geom(name=name, type=box, size=size, pos=pos, rgba=net,
                                contype=0, conaffinity=0)
    if not SOLID_GOAL:
        return
    catch = [  # (name, half sizes, centre): invisible, each wall's inside face on the drawn net
        ("goal_catch_back", [t, w + t, h / 2 + t], [LINE_X - d - t, 0, h / 2]),
        ("goal_catch_left", [d / 2, t, h / 2], [LINE_X - d / 2, +(w + t), h / 2]),
        ("goal_catch_right", [d / 2, t, h / 2], [LINE_X - d / 2, -(w + t), h / 2]),
        ("goal_catch_top", [d / 2, w, t], [LINE_X - d / 2, 0, h + t]),
    ]
    for name, size, pos in catch:   # priority 2 beats the ball's 1: the wall's softness rules
        spec.worldbody.add_geom(name=name, type=box, size=size, pos=pos, rgba=[0, 0, 0, 0],
                                group=4, priority=2, solref=[0.02, 4])
    spec.worldbody.add_geom(name="goal_mat", type=box, size=[d / 2, w, 0.005],
                            pos=[LINE_X - d / 2, 0, -0.004], rgba=[0, 0, 0, 0], group=4,
                            priority=2, condim=6, friction=[1.0, 0.3, 0.05])


class KeeperG1(G1):
    """The course's G1 with its ball, plus the goal behind it."""

    @staticmethod
    def _build(model, _ball):
        # The scene and the ball are copied from G1._build in src/soc4180/actions.py;
        # only add_goal() is new.
        spec = mujoco.MjSpec.from_file(str(robot_path(
            "unitree_g1", "scene_with_hands" if model.nu > 29 else "scene")))
        body = spec.worldbody.add_body(name="ball", pos=[3.0, 3.0, 0.06])
        body.add_freejoint()
        body.add_geom(type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[0.06, 0, 0], mass=0.4,
                      rgba=[1.0, 0.45, 0.1, 1.0], condim=6, priority=1,
                      friction=[0.7, 0.02, 0.002])
        for key in spec.keys:  # the keyframe must cover the ball's 7 numbers too
            key.qpos = list(key.qpos) + [3.0, 3.0, 0.06, 1.0, 0.0, 0.0, 0.0]
        add_goal(spec)
        return spec.compile()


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


def trained(g1, pos, vel):
    """Use trained arm targets, then refine them against the live robot kinematics."""
    from train import ARM_JOINTS, predict_arm

    point, _ = crossing(pos, vel)
    target = to_robot(g1, point)
    hand = choose_hand(g1, target)
    initial = g1.target(**{f"{hand}_arm": predict_arm(target, hand)})
    pose, _ = g1._reach_pose(hand, target, base=initial, iterations=8)
    angles = [
        pose.q[g1.model.jnt_qposadr[g1.model.joint(f"{hand}_{name}_joint").id]]
        for name in ARM_JOINTS
    ]
    g1.move(seconds=REACH_SECONDS, **{f"{hand}_arm": angles})
    g1.hold(max(SECONDS - REACH_SECONDS, 0.0))


def twin(g1, pos, vel):
    """The twin: identical, except that it does not move."""
    g1.hold(SECONDS)


CONTROLLERS = {"yours": yours, "trained": trained, "twin": twin}


# =============================================================================
# 3. One shot -> one row of numbers. Every key becomes a column of results.csv.
# =============================================================================
def throw(g1, aim, speed):
    """Place the ball at START, flying so that it crosses the hand plane at `aim`.

    `aim` is (y, z) on the plane x = HAND_X; `speed` is the ball's horizontal speed in
    m/s. Solve the velocity from START to the aim point under gravity G, write the ball's
    position and velocity into the simulation, and return both as arrays of 3 numbers.

    The ball is a free body: 7 numbers in qpos (x, y, z, then the quaternion 1, 0, 0, 0)
    starting at index `q`, and 6 in qvel (3 linear, 3 angular) starting at index `v`:
        q = g1._ball_q
        v = g1.model.jnt_dofadr[g1.model.body_jntadr[g1._ball]]
    Call mujoco.mj_forward(g1.model, g1.data) after writing them.
    """
    aim = np.asarray(aim, dtype=float)
    if aim.shape != (2,) or not np.all(np.isfinite(aim)):
        raise ValueError("aim must be a finite (y, z) pair")
    if not np.isfinite(speed) or speed <= 0:
        raise ValueError("speed must be finite and greater than zero")
    if g1._ball_q is None:
        raise ValueError("this G1 model has no free ball")

    # The ball travels from START to HAND_X in constant time along x. Solve y
    # directly and choose vz so gravity brings it to the requested height there.
    flight_time = (HAND_X - START[0]) / -float(speed)
    velocity = np.array([
        -float(speed),
        (aim[0] - START[1]) / flight_time,
        (aim[1] - START[2] + 0.5 * G * flight_time**2) / flight_time,
    ])
    q = int(g1._ball_q)
    v = int(g1.model.jnt_dofadr[g1.model.body_jntadr[g1._ball]])
    g1.data.qpos[q:q + 7] = [*START, 1.0, 0.0, 0.0, 0.0]
    g1.data.qvel[v:v + 6] = [*velocity, 0.0, 0.0, 0.0]
    mujoco.mj_forward(g1.model, g1.data)
    return START.copy(), velocity


def run_once(g1, controller, speed, aim, seed, *, frames=None):
    rng = np.random.default_rng([seed, int(speed * 100), int(aim[0] * 100) + 100, int(aim[1] * 100)])
    aim = (aim[0] + rng.uniform(-JITTER, JITTER), aim[1] + rng.uniform(-JITTER, JITTER))
    g1.reset()
    seen = {"goal": False, "min_x": 9.0}
    pos, vel = throw(g1, aim, speed)
    _, flight_time = crossing(pos, vel)
    started = g1.data.time
    previous_time = 0.0
    previous_ball = pos.copy()
    previous_palms = {hand: g1.palm(hand) for hand in ("left", "right")}
    at_crossing = None

    def tick(robot):
        nonlocal previous_time, previous_ball, previous_palms, at_crossing
        b = robot.ball_position()
        seen["min_x"] = min(seen["min_x"], float(b[0]))
        elapsed = robot.data.time - started
        if previous_ball[0] >= LINE_X > b[0]:
            fraction = (LINE_X - previous_ball[0]) / (b[0] - previous_ball[0])
            goal_point = previous_ball + fraction * (b - previous_ball)
            goal_time = previous_time + fraction * (elapsed - previous_time)
            if (goal_time <= SECONDS and abs(goal_point[1]) < MOUTH_Y
                    and 0.0 <= goal_point[2] < MOUTH_Z):
                seen["goal"] = True
        if at_crossing is None and previous_time <= flight_time <= elapsed:
            fraction = (flight_time - previous_time) / max(elapsed - previous_time, 1e-12)
            ball = previous_ball + fraction * (b - previous_ball)
            palms = {
                hand: previous_palms[hand] + fraction * (robot.palm(hand) - previous_palms[hand])
                for hand in ("left", "right")
            }
            distances = {hand: float(np.linalg.norm(palms[hand] - ball)) for hand in palms}
            nearest = min(distances, key=distances.get)
            at_crossing = nearest, distances[nearest]
        if frames is not None:
            frames.append(robot.data.qpos.copy())
        previous_time = elapsed
        previous_ball = b
        previous_palms = {hand: robot.palm(hand) for hand in ("left", "right")}

    g1.on_tick = tick
    controller(g1, pos, vel)
    while g1.data.time - started < SECONDS:
        for _ in range(g1.decimation):
            mujoco.mj_step(g1.model, g1.data)
        if g1.on_tick is not None:
            g1.on_tick(g1)
    g1.on_tick = None
    return {
        "speed_mps": speed,
        "aim_y_m": round(aim[0], 3),
        "aim_z_m": round(aim[1], 3),
        "seed": seed,
        "saved": int(not seen["goal"]),
        "fell": int(g1.fallen),
        "flight_time_s": round(flight_time, 3),
        "hand_at_crossing": at_crossing[0] if at_crossing else "not_observed",
        "palm_distance_at_crossing_m": round(at_crossing[1], 3) if at_crossing else "",
        "ball_min_x_m": round(seen["min_x"], 3),
    }


# =============================================================================
# 4. The method: sweep, write results.csv, print the table, decide the CHECK.
# =============================================================================
def main(argv=None) -> int:
    global DELAY                                # yours() reads it; the sweep sets it
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--speeds", type=float, nargs="+", default=SPEEDS)
    ap.add_argument("--delays", type=float, nargs="+", default=DELAYS,
                    help="reaction delays tried for yours (s)")
    ap.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    ap.add_argument("--with-trained", action="store_true",
                    help="also run the trained keeper once per shot (not part of the question; needs torch)")
    ap.add_argument("--out", default=str(HERE / "results.csv"))
    ap.add_argument("--no-viewer", action="store_true")
    ap.add_argument("--replay", choices=list(CONTROLLERS), default="yours")
    ap.add_argument("--speed", type=float, default=6.0, help="the speed of the replayed shot")
    ap.add_argument("--aim", type=float, nargs=2, default=[0.3, 1.0], metavar=("Y", "Z"))
    args = ap.parse_args(argv)
    delays = sorted({round(d, 3) for d in args.delays})

    print(f"QUESTION   {QUESTION}\nPREDICTION {PREDICTION}\n")
    g1 = KeeperG1()                             # one robot, reset before every shot
    rows, t0 = [], time.time()
    base_delay = DELAY
    try:
        for seed in args.seeds:
            for speed in args.speeds:
                # The twin never moves its arm, so the delay cannot change it: run it once.
                for aim in AIMS:
                    rows.append({"controller": "twin", "delay_s": "", **run_once(g1, twin, speed, aim, seed)})
                if args.with_trained:           # trained ignores DELAY: also run it once
                    for aim in AIMS:
                        rows.append({"controller": "trained", "delay_s": "",
                                     **run_once(g1, trained, speed, aim, seed)})
                for delay in delays:            # the question's variable
                    DELAY = delay
                    for aim in AIMS:
                        rows.append({"controller": "yours", "delay_s": delay,
                                     **run_once(g1, yours, speed, aim, seed)})
    finally:
        DELAY = base_delay

    out = pathlib.Path(args.out)
    with out.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    print(f"{len(rows)} shots in {time.time() - t0:.0f} s -> {out}\n")

    def total(name, speed, seed, delay="", key="saved"):
        """Sum one column over the 36 aims of one cell (keeper, speed, seed, delay)."""
        return sum(r[key] for r in rows if r["controller"] == name and r["speed_mps"] == speed
                   and r["seed"] == seed and r["delay_s"] == delay)

    def passes(speed, delay):
        """The question's test for one cell: yours >= twin + MARGIN in every seed, and yours
        falls in none of the cell's shots (team decision 2026-12-06, option B: a save that
        ends with the keeper on the floor does not count, the same as the CHECK rule)."""
        return all(total("yours", speed, s, delay) >= total("twin", speed, s) + MARGIN
                   and total("yours", speed, s, delay, "fell") == 0
                   for s in args.seeds)

    n = len(AIMS)
    seeds = ", ".join(str(s) for s in args.seeds)
    for speed in args.speeds:
        twin_saves = [total("twin", speed, s) for s in args.seeds]
        print(f"speed {speed:g} m/s, saves of {n} per seed (seeds {seeds}); twin {twin_saves}")
        print(f"   {'delay (s)':>9}  {'yours saved':>14}  {'yours - twin':>14}  {'yours fell':>10}  pass")
        longest, unbroken = None, True
        for delay in delays:
            ys = [total("yours", speed, s, delay) for s in args.seeds]
            diff = [y - t for y, t in zip(ys, twin_saves)]
            fell = sum(total("yours", speed, s, delay, "fell") for s in args.seeds)
            ok = passes(speed, delay)
            unbroken = unbroken and ok
            if unbroken:
                longest = delay
            print(f"   {delay:>9g}  {str(ys):>14}  {str(diff):>14}  {fell:>10}  {'yes' if ok else 'no'}")
        answer = "none (fails at the shortest delay)" if longest is None else f"{longest:g} s"
        print(f"   longest delay passing at every delay up to it: {answer}\n")

    ran = CHECK_SPEED in args.speeds and round(CHECK_DELAY, 3) in delays
    ok = ran and passes(CHECK_SPEED, round(CHECK_DELAY, 3)) and not any(
        total("yours", CHECK_SPEED, s, round(CHECK_DELAY, 3), "fell") for s in args.seeds)
    print(f"CHECK {'PASS' if ok else 'FAIL'}  (rule: at {CHECK_SPEED:g} m/s with delay {CHECK_DELAY:g} s, "
          f"yours saves >= twin + {MARGIN} of {n} in every seed and never falls)"
          + ("" if ran else f"  [not evaluated: {CHECK_SPEED:g} m/s or {CHECK_DELAY:g} s was not in this sweep]"))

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
