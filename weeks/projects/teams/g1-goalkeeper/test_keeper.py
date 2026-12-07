"""Tests of the keeper's parts (Person 2's code), without peeking at the answer.

    uv run weeks/projects/teams/g1-goalkeeper/test_keeper.py

This focused catch regression is not the project sweep, so it may be run before the
prediction is written. The checks cover:

    1. crossing     predicts where the real simulated ball crosses the hand plane
    2. to_robot     is the inverse of g1.to_world, also after the robot has turned
    3. choose_hand  picks the hand on the ball's side
    4. the reach    how close the palm gets to each aim point, how fast, and falls
    5. trained      does the learned keeper save a known shot that the twin concedes?
    6. a fall       does the shot keep being simulated after the keeper falls?

It writes nothing to results.csv.
"""

from __future__ import annotations

import sys

import mujoco
import numpy as np

from soc4180.actions import G1

import project as P

results = []


def check(name, ok, detail):
    results.append(ok)
    print(f"  {'PASS' if ok else 'FAIL'}  {name}: {detail}")


def park_ball(g1):
    """Put the ball back where it waits (off to the side, still)."""
    q = g1._ball_q
    v = g1.model.jnt_dofadr[g1.model.body_jntadr[g1._ball]]
    g1.data.qpos[q:q + 7] = [3.0, 3.0, 0.06, 1, 0, 0, 0]
    g1.data.qvel[v:v + 6] = 0
    mujoco.mj_forward(g1.model, g1.data)


# --------------------------------------------------------------------------- 1
def test_crossing(g1):
    print("1. crossing() against the real ball (aimed wide, y = 2 m, so nothing touches it)")
    for speed in (3.0, 6.0, 10.0):
        g1.reset()
        pos, vel = P.throw(g1, (2.0, 1.0), speed)
        predicted, t_pred = P.crossing(pos, vel)
        t0, track = g1.data.time, []
        g1.on_tick = lambda r: track.append((r.data.time - t0, r.ball_position()))
        g1.hold(t_pred + 0.1)
        g1.on_tick = None
        for (ta, a), (tb, b) in zip(track, track[1:]):
            if a[0] >= P.HAND_X > b[0]:
                f = (P.HAND_X - a[0]) / (b[0] - a[0])
                real, t_real = a + f * (b - a), ta + f * (tb - ta)
                break
        else:
            check(f"{speed:g} m/s", False, "the ball never crossed the hand plane")
            continue
        err = np.linalg.norm(real - predicted)
        check(f"{speed:g} m/s", err < 0.01 and abs(t_real - t_pred) < 0.011,
              f"miss {err * 1000:.1f} mm, time {t_pred:.3f} s predicted vs {t_real:.3f} s real "
              f"(2.7 m / speed = {2.7 / speed:.3f} s)")


# --------------------------------------------------------------------------- 2
def test_to_robot(g1):
    print("2. to_robot() undoes g1.to_world()")
    points = [np.array(p) for p in ((0.3, 0.2, 1.0), (0.3, -0.5, 0.3), (1.0, 0.0, 0.0))]
    g1.reset()
    for label in ("after reset", "after turn(0.4)"):
        if label != "after reset":
            g1.turn(0.4)
        worst = max(np.linalg.norm(P.to_robot(g1, g1.to_world(p)) - p) for p in points)
        check(label, worst < 1e-9, f"worst round-trip error {worst:.1e} m")


# --------------------------------------------------------------------------- 3
def test_choose_hand(g1):
    print("3. choose_hand() picks the side")
    g1.reset()
    for y, want in ((0.5, "left"), (0.3, "left"), (0.1, "left"),
                    (-0.1, "right"), (-0.3, "right"), (-0.5, "right")):
        got = P.choose_hand(g1, np.array([P.HAND_X, y, 1.0]))
        check(f"y {y:+.1f}", got == want, f"chose {got}")
    for y in (0.02, -0.02, 0.7, -0.7):
        print(f"        y {y:+.2f}: chose {P.choose_hand(g1, np.array([P.HAND_X, y, 1.0]))} (no right answer; for information)")


# --------------------------------------------------------------------------- 4
def test_reach(g1):
    print("4. the reach, ball parked out of the way (no saves are counted)")
    print(f"   REACH_SECONDS = {P.REACH_SECONDS}; 'arrives' = palm within 5 cm of the target")
    print(f"   {'y':>5} {'z':>5}  {'hand':>5}  {'final error':>11}  {'arrives at':>10}  fell")
    rows = []
    for z in sorted({a[1] for a in P.AIMS}):
        for y in sorted({a[0] for a in P.AIMS}):
            g1.reset()
            pos, vel = P.throw(g1, (y, z), 6.0)     # the keeper sees a real shot ...
            park_ball(g1)                           # ... but the ball is taken away
            point, _ = P.crossing(pos, vel)
            hand = P.choose_hand(g1, P.to_robot(g1, point))
            t0, arrive = g1.data.time, [None]

            def tick(r):
                if arrive[0] is None and np.linalg.norm(r.palm(hand) - point) < 0.05:
                    arrive[0] = r.data.time - t0
            g1.on_tick = tick
            P.yours(g1, pos, vel)
            g1.on_tick = None
            err = float(np.linalg.norm(g1.palm(hand) - point))
            rows.append((y, z, hand, err, arrive[0], g1.fallen))
            a = f"{arrive[0]:.2f} s" if arrive[0] is not None else "never"
            print(f"   {y:>5.1f} {z:>5.2f}  {hand:>5}  {err * 100:>8.1f} cm  {a:>10}  {'FELL' if g1.fallen else ''}")
    falls = sum(r[5] for r in rows)
    check("no falls", falls == 0, f"{falls} of {len(rows)} reaches fell")
    times = [r[4] for r in rows if r[4] is not None]
    reached = len(times)
    print(f"        {reached} of {len(rows)} aim points reached within 5 cm"
          + (f"; arrival {min(times):.2f}-{max(times):.2f} s (median {np.median(times):.2f})" if times else ""))


# --------------------------------------------------------------------------- 5
def test_trained_policy(g1):
    print("5. the trained policy saves a known shot that the twin concedes")
    trained = P.run_once(g1, P.trained, 6.0, (0.3, 1.0), 0)
    twin = P.run_once(g1, P.twin, 6.0, (0.3, 1.0), 0)
    check("trained save", trained["saved"] == 1 and trained["fell"] == 0
          and twin["saved"] == 0,
          f"trained saved={trained['saved']} fell={trained['fell']}; "
          f"twin saved={twin['saved']}")


# --------------------------------------------------------------------------- 6
def test_fall(g1):
    print("6. after a fall, is the shot still simulated to the end?")
    pelvis = g1.model.body("pelvis").id

    def falling_keeper(robot, pos, vel):
        robot.data.xfrc_applied[pelvis, 1] = 300.0          # a hard sideways shove, 0.5 s
        robot.hold(0.5)
        robot.data.xfrc_applied[pelvis, :] = 0.0
        robot.hold(P.SECONDS - 0.5)

    g1.reset()
    started = g1.data.time                    # run_once resets again: the same settled time

    row = P.run_once(g1, falling_keeper, 6.0, (0.5, 1.2), 0)
    simulated = g1.data.time - started
    g1.data.xfrc_applied[:] = 0
    print(f"        fell {row['fell']}, saved {row['saved']}, ball got to x = {row['ball_min_x_m']} m, "
          f"simulated {simulated:.2f} s of the shot's {P.SECONDS} s")
    check("shot watched to the end", simulated >= P.SECONDS,
          "the simulation stopped early: a fall can be counted as a save" if simulated < P.SECONDS
          else "the shot ran its full time")


def main() -> int:
    g1 = G1()
    for test in (test_crossing, test_to_robot, test_choose_hand, test_reach,
                 test_trained_policy, test_fall):
        test(g1)
        print()
    print(f"{sum(results)} of {len(results)} checks passed")
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(main())
