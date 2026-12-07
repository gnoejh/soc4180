"""`G1GetUp`: the get-up task in MJX, for Brax PPO on a GPU (Colab or Kaggle).

The same task as `getup_env.py` -- every number and formula comes from
`getup_core.py` -- written against MuJoCo Playground's `MjxEnv` interface
(playground 0.2.0), so `wrapper.wrap_for_brax_training` and `brax...ppo.train`
take it directly. Structure follows Playground's `Go1Getup` (Apache-2.0).

Linux/Colab only for GPU (JAX has no CUDA wheels for Windows); it also runs on
CPU JAX, slowly, which is how it is smoke-tested.
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Union

import jax
import jax.numpy as jp
import numpy as np
from ml_collections import config_dict
from mujoco import mjx
from mujoco_playground._src import mjx_env

import getup_core as core


def default_config() -> config_dict.ConfigDict:
    return config_dict.create(
        ctrl_dt=core.CTRL_DT,
        sim_dt=core.SIM_DT,
        episode_length=core.EPISODE_STEPS,
        action_repeat=1,
        fall_mode="any",          # "supine" for the twin
        drop_prob=core.DROP_PROB,
        obs_noise=1.0,            # multiplies core.OBS_NOISE; 0 for a noise-free check
        impl="jax",               # "warp" needs the separate mujoco-warp package
        naconmax=0,               # 0 = let MJX choose (only "warp" needs them)
        njmax=0,
    )


class G1GetUp(mjx_env.MjxEnv):
    def __init__(self, config: config_dict.ConfigDict | None = None,
                 config_overrides: Optional[Dict[str, Union[str, int, list[Any]]]] = None):
        super().__init__(config or default_config(), config_overrides)
        self._mj_model = core.load_model()
        self._mjx_model = mjx.put_model(self._mj_model, impl=self._config.impl)
        self._c = core.Constants(self._mj_model)
        self._home = jp.array(self._c.home_qpos)
        self._settle_steps = int(round(core.SETTLE_TIME / core.SIM_DT))
        # For rejecting poses with one body part inside another: a template state and, among
        # MJX's fixed list of candidate contact pairs, the ones between two robot parts.
        self._probe = mjx.forward(self._mjx_model, mjx_env.make_data(
            self._mj_model, qpos=self._home, impl=self._mjx_model.impl.value,
            naconmax=self._config.naconmax or None, njmax=self._config.njmax or None))
        pair_bodies = self._mj_model.geom_bodyid[np.asarray(self._probe._impl.contact.geom)]
        self._self_pair = jp.array((pair_bodies != 0).all(axis=1))

    # ------------------------------------------------------------- interface
    @property
    def xml_path(self) -> str:
        return core.model_path()

    @property
    def action_size(self) -> int:
        return core.NU

    @property
    def mj_model(self):
        return self._mj_model

    @property
    def mjx_model(self) -> mjx.Model:
        return self._mjx_model

    # ------------------------------------------------------------- start
    def _drop_qpos(self, rng):
        k_quat, k_yaw, k_joint = jax.random.split(rng, 3)
        if self._config.fall_mode == "supine":
            yaw = jax.random.uniform(k_yaw, (), minval=-jp.pi, maxval=jp.pi)
            q_yaw = jp.array([jp.cos(yaw / 2), 0.0, 0.0, jp.sin(yaw / 2)])
            quat = _quat_mul(q_yaw, jp.array(core.SUPINE_QUAT)) + 0.05 * jax.random.normal(k_quat, (4,))
        else:
            quat = jax.random.normal(k_quat, (4,))
        quat = quat / (jp.linalg.norm(quat) + 1e-9)
        joints = jax.random.uniform(k_joint, (core.NU,), minval=self._c.lowers, maxval=self._c.uppers)
        return jp.zeros(7 + core.NU).at[2].set(core.DROP_HEIGHT).at[3:7].set(quat).at[7:].set(joints)

    def _overlap(self, qpos):
        """Deepest overlap (m) between two robot parts in this pose (floor ignored)."""
        d = mjx.forward(self._mjx_model, self._probe.replace(qpos=qpos))
        return -jp.min(jp.where(self._self_pair, d._impl.contact.dist, jp.inf))

    def _valid_drop_qpos(self, rng):
        """core.MJX_CANDIDATES poses; the first with no overlap above core.MAX_OVERLAP
        (or, if none passes, the least overlapping)."""
        qs = jax.vmap(self._drop_qpos)(jax.random.split(rng, core.MJX_CANDIDATES))
        ov = jax.vmap(self._overlap)(qs)
        ok = ov <= core.MAX_OVERLAP
        return qs[jp.where(ok.any(), jp.argmax(ok), jp.argmin(ov))]

    def reset(self, rng: jax.Array) -> mjx_env.State:
        rng, k_drop, k_pose, k_vel = jax.random.split(rng, 4)
        dropped = jax.random.bernoulli(k_drop, self._config.drop_prob)
        qpos = jp.where(dropped, self._valid_drop_qpos(k_pose), self._home)
        qvel = jp.zeros(6 + core.NU).at[0:6].set(
            jax.random.uniform(k_vel, (6,), minval=-core.ROOT_VEL, maxval=core.ROOT_VEL))
        data = mjx_env.make_data(
            self._mj_model, qpos=qpos, qvel=qvel, ctrl=qpos[7:], impl=self._mjx_model.impl.value,
            naconmax=self._config.naconmax or None, njmax=self._config.njmax or None)
        data = mjx.forward(self._mjx_model, data)
        settled = mjx_env.step(self._mjx_model, data, qpos[7:], self._settle_steps)
        data = jax.tree.map(lambda a, b: jp.where(dropped, a, b), settled, data)
        data = data.replace(time=jp.zeros_like(data.time))

        info = {"rng": rng, "last_act": jp.zeros(core.NU), "last_last_act": jp.zeros(core.NU)}
        metrics = {f"reward/{k}": jp.zeros(()) for k in core.REWARD_SCALES}
        metrics["standing"] = jp.zeros(())
        obs = self._get_obs(data, info)
        return mjx_env.State(data, obs, jp.zeros(()), jp.zeros(()), metrics, info)

    # ------------------------------------------------------------- step
    def step(self, state: mjx_env.State, action: jax.Array) -> mjx_env.State:
        c = self._c
        action = jp.clip(action, -1.0, 1.0)
        targets = core.motor_targets(jp, state.data.qpos[7:], action, c)
        data = mjx_env.step(self._mjx_model, state.data, targets, core.N_SUBSTEPS)

        grav = core.gravity_in_pelvis(data.xmat[c.pelvis])
        z = data.qpos[2]
        terms = core.reward_terms(
            jp, gravity=grav, pelvis_z=z, pelvis_xy=data.xpos[c.pelvis, :2],
            feet_pos=data.site_xpos[c.feet], joint_qpos=data.qpos[7:], joint_qvel=data.qvel[6:],
            joint_qacc=data.qacc[6:], torques=data.actuator_force, action=action,
            last_act=state.info["last_act"], last_last_act=state.info["last_last_act"], c=c)
        bad = jp.any(~jp.isfinite(data.qpos)) | jp.any(~jp.isfinite(data.qvel))
        reward = jp.where(bad, 0.0, core.total_reward(jp, terms))

        state.info["last_last_act"] = state.info["last_act"]
        state.info["last_act"] = action
        obs = self._get_obs(data, state.info)
        for k, v in terms.items():
            state.metrics[f"reward/{k}"] = v
        standing = (z > core.STAND_Z) & (-grav[2] > jp.cos(jp.radians(core.STAND_TILT_DEG)))
        state.metrics["standing"] = standing.astype(jp.float32)
        return state.replace(data=data, obs=obs, reward=reward, done=bad.astype(jp.float32))

    # ------------------------------------------------------------- observation
    def _sensor(self, data, adr_dim):
        adr, dim = adr_dim
        return data.sensordata[adr:adr + dim]

    def _get_obs(self, data: mjx.Data, info: dict) -> Dict[str, jax.Array]:
        c = self._c
        gyro = self._sensor(data, c.gyro)
        grav = core.gravity_in_pelvis(data.xmat[c.pelvis])
        q, qd = data.qpos[7:], data.qvel[6:]
        level = self._config.obs_noise

        def noisy(x, scale):
            info["rng"], k = jax.random.split(info["rng"])
            return x + (2 * jax.random.uniform(k, x.shape) - 1) * level * scale

        state = core.observe_state(
            jp, noisy(gyro, core.OBS_NOISE["gyro"]), noisy(grav, core.OBS_NOISE["gravity"]),
            noisy(q, core.OBS_NOISE["joint_pos"]), noisy(qd, core.OBS_NOISE["joint_vel"]),
            info["last_act"], c)
        privileged = jp.hstack([
            state, gyro, grav, self._sensor(data, c.accel), self._sensor(data, c.local_linvel),
            self._sensor(data, c.global_angvel), q, qd, data.actuator_force,
            data.qpos[2], data.site_xpos[c.torso_site][2],
        ])
        return {"state": state, "privileged_state": privileged}


def _quat_mul(a, b):
    w1, x1, y1, z1 = a[0], a[1], a[2], a[3]
    w2, x2, y2, z2 = b[0], b[1], b[2], b[3]
    return jp.array([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
                     w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
                     w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])
