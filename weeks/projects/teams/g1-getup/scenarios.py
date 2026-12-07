"""Fixed test cases for comparing policies: face down, on the back, and pushes while standing.

    uv run weeks/projects/teams/g1-getup/scenarios.py                       # table: every policy, every case
    uv run weeks/projects/teams/g1-getup/scenarios.py --view twin           # watch one policy, case by case
    uv run weeks/projects/teams/g1-getup/scenarios.py --view mjx --cases face_down push_behind --force 200

THE CASES (the same start for every policy, no randomness):
- face_down / on_back: the body straight in the `home` pose, rotated 90 deg onto the front or
  the back, lowered to the floor, settled 1 s with the servos holding the pose (as training
  falls settle). Then the policy has 8 s to stand up (held 1 s, as in project.py).
- push_front / push_behind / push_left / push_right: standing still at `home`; the policy
  balances for 2 s, then a horizontal push of --force newtons for 0.2 s at the chest
  (`torso_link`), from that side of the robot: push_front pushes the chest backwards. Then
  6 s more.

Push outcome: "kept balance" (pelvis never below 0.45 m), "fell, got up" (it went down and was
standing again at the end) or "fell, stayed down". The table also finds, per direction, the
largest push (50 N steps up to 500 N) each policy survives without falling.

The policies never saw a push in training: balance comes only from the episodes that start
standing (DROP_PROB). Viewer keys: none; close the window to stop. The push is drawn as a red
arrow while it acts.
"""

from __future__ import annotations

import argparse
import sys
import time

import mujoco
import numpy as np

import project  # sets up the path, the policies and the checkpoints
import getup_core as core
from getup_env import G1GetUpEnv

GETUP_CASES = ["face_down", "on_back"]
PUSH_CASES = ["push_front", "push_behind", "push_left", "push_right"]
CASES = GETUP_CASES + PUSH_CASES
PRONE_QUAT = np.array([np.cos(np.pi / 4), 0.0, np.sin(np.pi / 4), 0.0])   # pitch +90 deg: face down
BALANCE_S, PUSH_S, AFTER_S = 2.0, 0.2, 6.0
FELL_Z = 0.45
FORCES = list(range(50, 501, 50))


# ---------------------------------------------------------------- starts
def start(env: G1GetUpEnv, case: str):
    """Put the robot in the case's start state; returns the first observation."""
    m, d, c = env.model, env.data, env.c
    mujoco.mj_resetData(m, d)
    q = c.home_qpos.copy()
    if case in GETUP_CASES:
        q[3:7] = PRONE_QUAT if case == "face_down" else core.SUPINE_QUAT
        q[2] = 0.30
        d.qpos[:] = q
        d.ctrl[:] = q[7:]
        mujoco.mj_forward(m, d)
        for _ in range(int(round(core.SETTLE_TIME / core.SIM_DT))):
            mujoco.mj_step(m, d)
        d.time = 0.0
    else:
        d.qpos[:] = q
        d.ctrl[:] = q[7:]
        mujoco.mj_forward(m, d)
    env.label = core.fall_label(env.gravity()) if case in GETUP_CASES else "home"
    env._last[:] = 0.0
    env._last_last[:] = 0.0
    env._step_count = 0
    return env._obs()


def push_vector(env: G1GetUpEnv, case: str, force: float):
    """World-frame force on the chest, from the given side of the robot (its current heading)."""
    R = env.data.xmat[env.model.body("torso_link").id].reshape(3, 3)
    fwd = R[:, 0].copy(); fwd[2] = 0.0; fwd /= np.linalg.norm(fwd) + 1e-9
    left = np.array([-fwd[1], fwd[0], 0.0])
    toward = {"push_front": -fwd, "push_behind": fwd, "push_left": -left, "push_right": left}[case]
    return force * toward


# ---------------------------------------------------------------- one case
def run_case(env, act, case, force=150.0, viewer=None, slow=1.0):
    """Returns a dict with the outcome. With a viewer, plays in real time."""
    obs = start(env, case)
    torso = env.model.body("torso_link").id
    if case in GETUP_CASES:
        n_steps, push_on, push_off = core.EPISODE_STEPS, -1, -1
    else:
        push_on = int(round(BALANCE_S / core.CTRL_DT))
        push_off = push_on + int(round(PUSH_S / core.CTRL_DT))
        n_steps = push_off + int(round(AFTER_S / core.CTRL_DT))
    streak, t_stand, fell, f = 0, None, False, np.zeros(3)
    for i in range(n_steps):
        t0 = time.perf_counter()
        if i == push_on:
            f = push_vector(env, case, force)
        env.data.xfrc_applied[torso, :3] = f if push_on <= i < push_off else 0.0
        obs, _, term, _, inf = env.step(act(obs))
        streak = streak + 1 if inf["standing"] else 0
        if streak >= core.STAND_HOLD_STEPS and t_stand is None:
            t_stand = (i + 1 - streak) * core.CTRL_DT
        if i >= push_on >= 0 and env.pelvis_z() < FELL_Z:
            fell = True
        if viewer is not None:
            draw_push(viewer, env, torso, f if push_on <= i < push_off else None)
            viewer.sync()
            if not viewer.is_running():
                return None
            time.sleep(max(0.0, slow * core.CTRL_DT - (time.perf_counter() - t0)))
        if term:
            break
    env.data.xfrc_applied[:] = 0.0
    standing_end = streak > 0
    if case in GETUP_CASES:
        return {"case": case, "label": env.label, "stood": t_stand is not None, "t_stand": t_stand,
                "final_z": env.pelvis_z()}
    outcome = "kept balance" if not fell else ("fell, got up" if standing_end and streak >= core.STAND_HOLD_STEPS
                                                else "fell, stayed down")
    return {"case": case, "force": force, "outcome": outcome, "final_z": env.pelvis_z()}


def draw_push(viewer, env, torso, f):
    with viewer.lock():
        viewer.user_scn.ngeom = 0
        if f is None:
            return
        tip = env.data.xpos[torso].copy()
        tail = tip - 0.004 * f                       # 0.4 m per 100 N, pointing at the chest
        g = viewer.user_scn.geoms[0]
        mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_ARROW, np.zeros(3), np.zeros(3), np.zeros(9),
                            np.array([1.0, 0.1, 0.1, 1.0], dtype=np.float32))
        mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_ARROW, 0.02, tail, tip)
        viewer.user_scn.ngeom = 1


# ---------------------------------------------------------------- table and viewer
def table(policies):
    env = G1GetUpEnv(obs_noise=False, drop_prob=1.0)
    rows = []
    print(f"\n{'policy':<10}{'face_down':>18}{'on_back':>18}   largest push kept (N): "
          + "  ".join(f"{c[5:]:>6}" for c in PUSH_CASES))
    for name in policies:
        loaded = project.load_policy(name)
        if loaded is None:
            print(f"{name:<10}  (no checkpoint)")
            continue
        act, _ = loaded
        cells = []
        for case in GETUP_CASES:
            r = run_case(env, act, case); rows.append(dict(r, policy=name))
            cells.append(f"stood {r['t_stand']:.2f} s" if r["stood"] else f"no ({r['final_z']:.2f} m)")
        best = {}
        for case in PUSH_CASES:
            best[case] = 0
            for F in FORCES:
                r = run_case(env, act, case, F); rows.append(dict(r, policy=name))
                if r["outcome"] != "kept balance":
                    best[case] = f"{best[case]}" + ("*" if r["outcome"] == "fell, got up" else "")
                    break
                best[case] = F
        print(f"{name:<10}{cells[0]:>18}{cells[1]:>18}   " + " " * 22
              + "  ".join(f"{str(best[c]):>6}" for c in PUSH_CASES))
    print("\n  * = at the next push it fell and got back up by itself.")
    return rows


def view(policy, cases, force, slow=1.0):
    import mujoco.viewer

    env = G1GetUpEnv(obs_noise=False, drop_prob=1.0)
    act, _ = project.load_policy(policy)
    print(f"viewer: policy {policy}, cases {', '.join(cases)}, push {force:.0f} N (close the window to stop)")
    with mujoco.viewer.launch_passive(env.model, env.data) as viewer:
        while viewer.is_running():
            for case in cases:
                print(f"  {case}" + (f" ({force:.0f} N for {PUSH_S} s after {BALANCE_S} s)" if case in PUSH_CASES else ""),
                      flush=True)
                r = run_case(env, act, case, force, viewer, slow)
                if r is None:
                    return
                if case in GETUP_CASES:
                    print(f"    {'stood up at %.2f s' % r['t_stand'] if r['stood'] else 'did not stand up'}", flush=True)
                else:
                    print(f"    {r['outcome']}", flush=True)
                time.sleep(1.0)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--view", default=None, help="a policy name (mjx, twin, twin_more, twin_all) or .npz to watch")
    p.add_argument("--cases", nargs="*", default=CASES, choices=CASES)
    p.add_argument("--force", type=float, default=150.0, help="push in newtons, for --view")
    p.add_argument("--slow", type=float, default=1.0, help="for --view: slow motion factor (4 = four times slower)")
    p.add_argument("--policies", nargs="*", default=["mjx", "twin", "twin_more", "twin_all"])
    a = p.parse_args()
    if a.view:
        view(a.view, a.cases, a.force, a.slow)
    else:
        table(a.policies)


if __name__ == "__main__":
    sys.exit(main())
