"""P8: still frames of the demo episode for the slides -> demo_frames.png.

    .venv/bin/python weeks/projects/teams/Fantastico/demo_frames.py

The demo of the talk is `project.py --replay` in the viewer; this draws the same episode
as pictures. It runs episode 0 of PPO random_s0 and PPO nominal_s0 in "weak servos (kp 0.6)"
with an 80 N sideways shove (project.py's run_episode, unchanged), then renders the
robot, seen from the front, at a few moments. Nothing is written to results.csv.
"""

from __future__ import annotations

import importlib.util
import pathlib
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco

HERE = pathlib.Path(__file__).resolve().parent
WORLD, FORCE = "weak servos (kp 0.6)", 80.0
POLICIES = ("PPO random_s0", "PPO nominal_s0")
MOMENTS = (2.7, 2.95, 3.6, 4.55)         # s: before, during the 0.2 s shove, after, the end


def load_project():
    sys.path.insert(0, str(HERE))
    spec = importlib.util.spec_from_file_location("p8_project", HERE / "project.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def render(model, qpos, w=440, h=400):
    data = mujoco.MjData(model)
    data.qpos[:] = qpos
    mujoco.mj_forward(model, data)
    cam = mujoco.MjvCamera()
    cam.lookat[:] = (qpos[0], 0.3, 0.5)                # fixed sideways, so the drift shows
    cam.distance, cam.azimuth, cam.elevation = 2.9, 180.0, -6.0   # from the front
    with mujoco.Renderer(model, h, w) as r:
        r.update_scene(data, camera=cam)
        return r.render()


def main() -> None:
    p = load_project()
    from soc4180.envs import G1PushEnv

    files = p.policy_files(p.CHECKPOINTS)
    pols = p.load_policies(p.extract_policies({k: v for k, v in files.items() if k in POLICIES}))
    env = G1PushEnv()
    fig, axes = plt.subplots(len(POLICIES), len(MOMENTS), figsize=(2.4 * len(MOMENTS), 2.9 * len(POLICIES)))
    for i, name in enumerate(POLICIES):
        row, frames = p.run_episode(env, pols[name], p.TEST_WORLDS[WORLD], FORCE, 0, 90.0, record=True)
        result = f"FELL at {row['seconds']} s" if row["fell"] else "stood"
        print(f"{name}: shove at {row['push_at_s']} s, {result}")
        for j, t in enumerate(MOMENTS):
            k = min(int(round(t / env.control_dt)), len(frames) - 1)
            ax = axes[i, j]
            ax.imshow(render(env.model, frames[k]))
            ax.set_xticks([]); ax.set_yticks([])
            t_k = k * env.control_dt
            on = row["push_at_s"] <= t_k < row["push_at_s"] + env.push_seconds
            ax.set_title(f"t = {t_k:.2f} s" + ("  (shove on)" if on else ""), fontsize=9,
                         color="#C83E3E" if on else "black")
            if on:                                     # the shove: +y, the robot's left = screen right
                ax.annotate("80 N", xy=(0.47, 0.72), xytext=(0.12, 0.72), xycoords="axes fraction",
                            color="#C83E3E", fontsize=10, fontweight="bold", va="center",
                            arrowprops=dict(arrowstyle="-|>", color="#C83E3E", lw=2.5))
            if j == 0:
                ax.set_ylabel(f"{name[4:]}\n{result}", fontsize=10)
    fig.suptitle(f"{WORLD}, {FORCE:g} N sideways at t = {row['push_at_s']} s, episode 0 (seen from the front)", fontsize=10)
    fig.tight_layout(h_pad=1.2)
    out = HERE / "demo_frames.png"
    fig.savefig(out, dpi=150)
    print(f"saved {out.relative_to(HERE.parents[3])}")


if __name__ == "__main__":
    main()
