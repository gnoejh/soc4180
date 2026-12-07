"""`G1GetUpEnv`: the get-up task on CPU MuJoCo, as a Gymnasium environment.

Used for three things: evaluating every policy on the same held-out falls
(`project.py`), the viewer demo, and the laptop SB3 run (`train_sb3.py`). The task
itself -- model, observation, reward, falls -- is `getup_core.py`, shared with the
MJX version that trains on Colab.

    env = G1GetUpEnv(fall_mode="any", obs_noise=False)
    obs, info = env.reset(seed=1000)        # info["label"]: supine / prone / side / ...
    obs, r, terminated, truncated, info = env.step(action)   # info["standing"]
"""

from __future__ import annotations

import contextlib

import gymnasium as gym
import mujoco
import numpy as np
from gymnasium import spaces

import getup_core as core

_ACTUATION = int(mujoco.mjtDisableBit.mjDSBL_ACTUATION)


class G1GetUpEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, *, fall_mode: str = "any", drop_prob: float = core.DROP_PROB,
                 obs_noise: bool = True, episode_steps: int = core.EPISODE_STEPS,
                 limp_settle: bool = False):
        self.model = core.load_model()
        self.data = mujoco.MjData(self.model)
        self.c = core.Constants(self.model)
        self.fall_mode, self.drop_prob = fall_mode, drop_prob
        self.obs_noise, self.episode_steps = obs_noise, episode_steps
        self.limp_settle = limp_settle
        self.action_space = spaces.Box(-1.0, 1.0, (core.NU,), dtype=np.float32)
        self.observation_space = spaces.Box(-np.inf, np.inf, (core.OBS_SIZE,), dtype=np.float32)
        self._last = np.zeros(core.NU)
        self._last_last = np.zeros(core.NU)
        self._step_count = 0
        self.label = "home"

    # ---------------------------------------------------------------- readings
    def _sensor(self, adr_dim):
        adr, dim = adr_dim
        return self.data.sensordata[adr:adr + dim].copy()

    def gravity(self):
        return core.gravity_in_pelvis(self.data.xmat[self.c.pelvis].reshape(3, 3))

    def self_overlap(self) -> float:
        """Deepest overlap (m) between two parts of the robot (floor contacts ignored)."""
        d, body = self.data, self.model.geom_bodyid
        worst = 0.0
        for k in range(d.ncon):
            c = d.contact[k]
            if body[c.geom1] != 0 and body[c.geom2] != 0:
                worst = max(worst, -float(c.dist))
        return worst

    def pelvis_z(self) -> float:
        return float(self.data.qpos[2])

    def _obs(self):
        d = self.data
        gyro, grav = self._sensor(self.c.gyro), self.gravity()
        q, qd = d.qpos[7:].copy(), d.qvel[6:].copy()
        if self.obs_noise:
            u = lambda n, s: (2 * self.np_random.random(n) - 1) * s  # noqa: E731
            gyro = gyro + u(3, core.OBS_NOISE["gyro"])
            grav = grav + u(3, core.OBS_NOISE["gravity"])
            q = q + u(core.NU, core.OBS_NOISE["joint_pos"])
            qd = qd + u(core.NU, core.OBS_NOISE["joint_vel"])
        return core.observe_state(np, gyro, grav, q, qd, self._last, self.c).astype(np.float32)

    # ---------------------------------------------------------------- gym API
    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        m, d = self.model, self.data
        mujoco.mj_resetData(m, d)
        qpos, qvel, dropped = core.sample_start_np(self.np_random, self.c, self.fall_mode, self.drop_prob)
        d.qpos[:], d.qvel[:], d.ctrl[:] = qpos, qvel, qpos[7:]
        mujoco.mj_forward(m, d)
        for _ in range(200):                         # no body part inside another (core.MAX_OVERLAP)
            if not dropped or self.self_overlap() <= core.MAX_OVERLAP:
                break
            qpos, qvel, dropped = core.sample_start_np(self.np_random, self.c, self.fall_mode, 1.0)
            d.qpos[:], d.qvel[:], d.ctrl[:] = qpos, qvel, qpos[7:]
            mujoco.mj_forward(m, d)
        if dropped:
            # Settle: the servos hold the random pose (as in training), or go limp.
            ctx = self._limp() if self.limp_settle else contextlib.nullcontext()
            with ctx:
                for _ in range(int(round(core.SETTLE_TIME / core.SIM_DT))):
                    mujoco.mj_step(m, d)
            d.time = 0.0
        self.label = core.fall_label(self.gravity()) if dropped else "home"
        self._last[:] = 0.0
        self._last_last[:] = 0.0
        self._step_count = 0
        return self._obs(), {"label": self.label, "pelvis_z": self.pelvis_z()}

    @contextlib.contextmanager
    def _limp(self):
        prev = int(self.model.opt.disableflags)
        self.model.opt.disableflags = prev | _ACTUATION
        try:
            yield
        finally:
            self.model.opt.disableflags = prev

    def step(self, action):
        m, d = self.model, self.data
        a = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        d.ctrl[:] = core.motor_targets(np, d.qpos[7:], a, self.c)
        for _ in range(core.N_SUBSTEPS):
            mujoco.mj_step(m, d)
        self._step_count += 1

        grav, z = self.gravity(), self.pelvis_z()
        bad = not np.all(np.isfinite(d.qpos))
        terms = core.reward_terms(
            np, gravity=grav, pelvis_z=z, pelvis_xy=d.xpos[self.c.pelvis, :2],
            feet_pos=d.site_xpos[self.c.feet], joint_qpos=d.qpos[7:], joint_qvel=d.qvel[6:],
            joint_qacc=d.qacc[6:], torques=d.actuator_force, action=a,
            last_act=self._last, last_last_act=self._last_last, c=self.c)
        reward = 0.0 if bad else float(core.total_reward(np, terms))
        self._last_last[:] = self._last
        self._last[:] = a
        info = {f"reward/{k}": float(v) for k, v in terms.items()}
        info.update(pelvis_z=z, standing=core.is_standing(z, grav), label=self.label)
        truncated = self._step_count >= self.episode_steps
        return self._obs(), reward, bad, truncated, info
