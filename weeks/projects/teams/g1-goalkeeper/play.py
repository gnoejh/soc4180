"""Penalty practice: press P and a ball is shot at the goal, live in the MuJoCo viewer.

    uv run mjpython weeks/projects/teams/g1-goalkeeper/play.py       # Mac
    uv run python   weeks/projects/teams/g1-goalkeeper/play.py       # Windows, Linux

KEYS (in the viewer window, or typed in the terminal it was started from):

    P          shoot: a random aim inside the goal mouth, at the current speed;
               pressed during a shot, it ends that shot and shoots the next ball at once
    ENTER      switch the keeper: yours (reaches for the ball) <-> twin (stands still)
    UP / DOWN  shot speed +1 / -1 m/s (3 .. 12)
    LEFT/RIGHT slower / faster playback (1x real time .. 8x slow motion)
    q          (terminal only) quit; or close the window

Each shot starts from the home stance: the robot is reset, the ball is thrown from 3 m,
and the keeper you chose plays it. The terminal prints the aim and SAVED or GOAL, with
the same goal rule as project.py (the ball's centre crosses the goal line inside the
mouth). Letters other than P are the viewer's own display shortcuts (C contacts, T
transparent, ...), and the digits 0-5 hide geom groups, so they are left alone.

This is for watching and demos. It counts nothing and writes nothing: the experiment's
numbers come from project.py's sweep only.
"""

from __future__ import annotations

import sys
import threading
import time

import numpy as np

import soc4180

import project as P

KEY_P, KEY_ENTER, KEY_UP, KEY_DOWN, KEY_LEFT, KEY_RIGHT = 80, 257, 265, 264, 263, 262
SLOWS = [1, 2, 4, 8]                       # playback: 1 = real time, 4 = four times slower


class NextShot(Exception):
    """Raised inside a shot when P is pressed again, to stop it and shoot the next ball."""


class Game:
    def __init__(self):
        self.keeper = "yours"
        self.speed = 6.0
        self.slow = 4
        self.shots = self.saves = 0
        self.pending = threading.Event()   # set by P, taken by the main loop
        self.rng = np.random.default_rng()

    def on_key(self, key):
        if key == KEY_P:
            self.pending.set()
        elif key == KEY_ENTER:
            self.keeper = "twin" if self.keeper == "yours" else "yours"
            self.shots = self.saves = 0              # a new keeper starts a new count
            print(f"keeper: {self.keeper}")
        elif key in (KEY_UP, KEY_DOWN):
            self.speed = float(np.clip(self.speed + (1 if key == KEY_UP else -1), 3, 12))
            print(f"shot speed: {self.speed:g} m/s")
        elif key in (KEY_LEFT, KEY_RIGHT):
            i = SLOWS.index(self.slow) + (1 if key == KEY_LEFT else -1)
            self.slow = SLOWS[int(np.clip(i, 0, len(SLOWS) - 1))]
            print(f"playback: {'real time' if self.slow == 1 else f'{self.slow}x slow motion'}")

    def random_aim(self):
        """Somewhere inside the mouth, the ball's whole radius in (0.06 m)."""
        return (float(self.rng.uniform(-P.MOUTH_Y + 0.06, P.MOUTH_Y - 0.06)),
                float(self.rng.uniform(0.15, P.MOUTH_Z - 0.06)))

    def shoot(self, g1, viewer):
        aim = self.random_aim()
        g1.reset()                                   # home stance, ball parked
        pos, vel = P.throw(g1, aim, self.speed)
        start_sim, start_wall = g1.data.time, time.time()
        previous = pos.copy()
        goal = [False]

        def tick(robot):                             # after every 0.01 s of simulation
            nonlocal previous
            b = robot.ball_position()
            if previous[0] >= P.LINE_X > b[0]:       # it crossed the goal line: where?
                f = (P.LINE_X - previous[0]) / (b[0] - previous[0])
                y, z = (previous + f * (b - previous))[1:]
                if abs(y) < P.MOUTH_Y and 0.0 <= z < P.MOUTH_Z:
                    goal[0] = True
            previous = b
            if viewer.is_running():
                viewer.sync()
            wait = start_wall + (robot.data.time - start_sim) * self.slow - time.time()
            if wait > 0:                             # keep to (slowed) real time
                time.sleep(wait)
            if self.pending.is_set():                # P again: drop this shot, take the next
                raise NextShot

        g1.on_tick = tick
        try:
            P.CONTROLLERS[self.keeper](g1, pos, vel)
        except NextShot:
            if not goal[0]:                          # cut off before it was decided
                print(f"       {self.speed:g} m/s at y {aim[0]:+.2f}, z {aim[1]:.2f}  ->  "
                      "cut off by the next shot (not counted)")
                return
        finally:
            g1.on_tick = None
        self.shots += 1
        self.saves += not goal[0]
        print(f"shot {self.shots}: {self.speed:g} m/s at y {aim[0]:+.2f}, z {aim[1]:.2f}  ->  "
              f"{'GOAL' if goal[0] else 'SAVED'}{'  (the keeper fell)' if g1.fallen else ''}"
              f"   [{self.keeper}: {self.saves} saved of {self.shots}]")


def main() -> int:
    game = Game()
    g1 = P.KeeperG1()
    print("KEYS" + __doc__.split("KEYS")[1].split("Each shot")[0].rstrip())
    print(f"\nkeeper: {game.keeper}, shot speed {game.speed:g} m/s, playback {game.slow}x slow motion."
          "\nClick the viewer window, then press P.\n")
    soc4180.terminal_keys(game.on_key)
    with soc4180.launch_viewer(g1.model, g1.data, passive=True, key_callback=game.on_key) as viewer:
        viewer.sync()
        while viewer.is_running():
            if game.pending.is_set():
                game.pending.clear()
                game.shoot(g1, viewer)               # P during a shot ends it and loops back here
            else:
                g1.idle(0.02)                        # stand there, live
                viewer.sync()
                time.sleep(0.02)
    return 0


if __name__ == "__main__":
    sys.exit(main())
