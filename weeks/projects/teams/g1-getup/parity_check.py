"""Do the CPU env and the MJX env compute the same task?

    python parity_check.py          # needs jax + mujoco-mjx + playground (Colab, Linux, or a CPU-JAX venv)

Same start (the `home` pose dropped 1 m, servos holding it), same action sequence,
1 s of control: prints pelvis height, gravity and reward from both, and fails if
they disagree beyond contact-solver noise. Contact makes trajectories diverge
slowly, so it compares the first 0.5 s tightly and only reports the rest.
"""

from __future__ import annotations

import numpy as np


def main():
    import jax
    import jax.numpy as jp
    import mujoco
    from mujoco import mjx
    from mujoco_playground._src import mjx_env

    import getup_core as core
    from getup_env import G1GetUpEnv
    from getup_mjx import G1GetUp

    rng = np.random.default_rng(0)
    actions = np.clip(rng.normal(0, 0.3, (50, core.NU)), -1, 1)

    # ---- CPU
    cpu = G1GetUpEnv(obs_noise=False, drop_prob=0.0)
    cpu.reset(seed=0)
    q0 = cpu.c.home_qpos.copy()
    q0[2] = 1.0
    mujoco.mj_resetData(cpu.model, cpu.data)
    cpu.data.qpos[:], cpu.data.ctrl[:] = q0, q0[7:]
    mujoco.mj_forward(cpu.model, cpu.data)
    for _ in range(int(core.SETTLE_TIME / core.SIM_DT)):
        mujoco.mj_step(cpu.model, cpu.data)
    cpu_rows = []
    for a in actions:
        _, r, _, _, info = cpu.step(a)
        cpu_rows.append((info["pelvis_z"], r, *cpu.gravity()))

    # ---- MJX (same start, built by hand instead of env.reset)
    env = G1GetUp(config_overrides={"obs_noise": 0.0})
    data = mjx_env.make_data(env.mj_model, qpos=jp.array(q0), qvel=jp.zeros(env.mj_model.nv),
                             ctrl=jp.array(q0[7:]), impl="jax")
    data = mjx.forward(env.mjx_model, data)
    data = mjx_env.step(env.mjx_model, data, jp.array(q0[7:]), int(core.SETTLE_TIME / core.SIM_DT))
    state = mjx_env.State(data, env._get_obs(data, {"rng": jax.random.PRNGKey(0), "last_act": jp.zeros(core.NU)}),
                          jp.zeros(()), jp.zeros(()),
                          {f"reward/{k}": jp.zeros(()) for k in core.REWARD_SCALES} | {"standing": jp.zeros(())},
                          {"rng": jax.random.PRNGKey(0), "last_act": jp.zeros(core.NU),
                           "last_last_act": jp.zeros(core.NU)})
    step = jax.jit(env.step)
    mjx_rows = []
    for a in actions:
        state = step(state, jp.array(a))
        g = core.gravity_in_pelvis(np.asarray(state.data.xmat[env._c.pelvis]))
        mjx_rows.append((float(state.data.qpos[2]), float(state.reward), *g))

    cpu_rows, mjx_rows = np.array(cpu_rows), np.array(mjx_rows)
    print(" t(s)  pelvis z cpu / mjx    reward cpu / mjx    g_z cpu / mjx")
    for i in range(0, 50, 5):
        c, m = cpu_rows[i], mjx_rows[i]
        print(f"{(i + 1) * core.CTRL_DT:5.2f}  {c[0]:7.3f} / {m[0]:7.3f}   {c[1]:7.4f} / {m[1]:7.4f}   "
              f"{c[4]:6.3f} / {m[4]:6.3f}")
    dz = np.abs(cpu_rows[:25, 0] - mjx_rows[:25, 0]).max()
    dr = np.abs(cpu_rows[:25, 1] - mjx_rows[:25, 1]).max()
    print(f"first 0.5 s: max |dz| {dz:.4f} m, max |d reward| {dr:.4f}")
    ok = dz < 0.02 and dr < 0.01
    print("PARITY", "PASS" if ok else "FAIL")
    return ok


if __name__ == "__main__":
    import sys

    sys.exit(0 if main() else 1)
