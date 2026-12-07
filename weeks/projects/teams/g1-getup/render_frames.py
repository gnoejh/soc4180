"""Render labelled frame strips of each policy on the fixed scenario starts.

For the presentation: same start (scenarios.start), same policies as project.py,
frames at fixed times, a time stamp in each frame. Prints the measured stand-up
time per case so the slide labels come from this run.
"""
import json
import os
import sys

os.environ.setdefault("MUJOCO_GL", "egl")
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

import getup_core as core
from getup_env import G1GetUpEnv
from policy_np import NumpyPolicy
from scenarios import start

POLICIES = {
    "v1": "checkpoints/v1/getup_mjx.npz",
    "v2": "checkpoints/v2/getup_mjx.npz",
    "main": "checkpoints/v3/getup_mjx.npz",
    "twin": "checkpoints/v3/getup_mjx_supine.npz",
    "A": "checkpoints/getup_twin_more.npz",
    "B": "checkpoints/getup_twin_all.npz",
}
TIMES = [0.0, 0.4, 0.8, 1.2, 2.0, 3.0, 8.0]
W, H = 474, 400
AZ = float(os.environ.get("AZ", "135"))
FONT = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 30)


def run(env, act, case, renderer, cam):
    obs = start(env, case)
    want = {int(round(t / core.CTRL_DT)): t for t in TIMES}
    frames, streak, t_stand = {}, 0, None
    pel = env.c.pelvis

    def snap(t):
        p = env.data.xpos[pel]
        cam.lookat[:] = [p[0], p[1], 0.5]
        renderer.update_scene(env.data, cam)
        img = Image.fromarray(renderer.render())
        d = ImageDraw.Draw(img)
        d.rounded_rectangle([12, 12, 128, 56], 8, fill=(16, 25, 43))
        d.text((22, 16), f"{t:.1f} s", font=FONT, fill=(245, 246, 242))
        frames[t] = img

    snap(0.0)
    for i in range(core.EPISODE_STEPS):
        obs, _, term, _, inf = env.step(act(obs))
        streak = streak + 1 if inf["standing"] else 0
        if streak >= core.STAND_HOLD_STEPS and t_stand is None:
            t_stand = (i + 1 - streak) * core.CTRL_DT
        if (i + 1) in want:
            snap(want[i + 1])
    return [frames[t] for t in TIMES], t_stand, env.pelvis_z()


def main(cases):
    env = G1GetUpEnv(obs_noise=False, drop_prob=1.0)
    renderer = mujoco.Renderer(env.model, H, W)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.distance, cam.azimuth, cam.elevation = 2.25, AZ, -10.0
    os.makedirs("out", exist_ok=True)
    summary = {}
    for case in cases:
        for name, path in POLICIES.items():
            frames, t_stand, z = run(env, NumpyPolicy(path), case, renderer, cam)
            strip = Image.new("RGB", (W * len(frames) + 8 * (len(frames) - 1), H), (245, 246, 242))
            for k, f in enumerate(frames):
                strip.paste(f, (k * (W + 8), 0))
            strip.save(f"out/{case}_{name}.png")
            summary[f"{case}/{name}"] = {"t_stand": t_stand, "final_z": round(z, 2)}
            print(case, name, "stood at", t_stand, "final pelvis", round(z, 2), flush=True)
    json.dump(summary, open("out/summary.json", "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1:] or ["on_back", "face_down"])
