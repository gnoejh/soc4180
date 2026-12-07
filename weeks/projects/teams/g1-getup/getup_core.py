"""The G1 get-up task, written once for both simulators.

Everything that defines the task -- the model, the timing, the observation, the
reward and how a fall is generated -- lives here. `getup_env.py` (CPU MuJoCo,
Gymnasium, for evaluation, the demo and SB3) and `getup_mjx.py` (MJX on a GPU,
for Brax PPO on Colab) both call these functions, so the policy is trained and
tested on the same task. Functions that do arithmetic take `xp`, which is
`numpy` on the CPU and `jax.numpy` in MJX.

The design follows MuJoCo Playground's `Go1Getup` (Apache-2.0, playground 0.2.0,
`mujoco_playground/_src/locomotion/go1/getup.py`), adapted to the G1:

- MODEL. Menagerie's `unitree_g1/scene_mjx.xml`: capsule collisions with explicit
  floor contacts for hands, elbows, shoulders, wrists, hips, thighs, shins,
  pelvis, torso and head; real torque limits (hip 88, knee 139, ankle 50, arms 25
  N m); position servos kp 75 (ankles and wrists 20); 4 ms physics. Measured:
  with these gains, holding `home` does NOT stand -- the robot falls forward
  within 3 s -- so a standing robot is one the policy balances.
- ACTION. 29 numbers in [-1, 1]; servo target = current joint angle + 0.5 a,
  clipped to the joint range. (Playground found "current + delta" learned getting
  up better than "home pose + offset".) a = 0 holds the current pose.
- OBSERVATION ("state", 93 numbers, what a real G1 measures): pelvis gyro (3),
  gravity in the pelvis frame (3), joint angles minus home (29), joint velocities
  (29), previous action (29). The critic additionally sees the true state
  ("privileged_state": heights, velocities, torques).
- REWARD v2 (per step, times dt, clipped at 0). Run 1 used Go1Getup's reward and
  got stuck SITTING (pelvis 0.18 m, torso upright, 0/100 stood up): upright paid in
  full at any height, and the way up -- lean forward, pull the feet under the
  pelvis -- lowered the reward first. v2 makes every stage of a get-up pay more
  than the one before (lying < sitting < squatting < standing):
    orientation  upright, scaled by the pelvis height (sitting upright pays little)
    torso_height pelvis height / standing height, weight 2
    feet_under   both feet on the floor and under the pelvis (the squat)
    stand_bonus  a bonus on every step that passes the measurement's test
  plus posture and stand-still (only once upright and high) and the same small
  costs on action rate, torques, joint limits, joint speed and acceleration.
- REWARD v3 = v2 + lift_torso (weight 3). Run 2 squatted onto hands and feet (hips at
  0.5 m, pelvis horizontal) and stayed there, 0/100: upright paid about 0.02 per step
  in that pose, too little to straighten up. lift_torso = rise x feet_under x
  (1 - g_z)/2 pays for raising the torso while the feet stay under the pelvis.
  Run 3 starts from run 2's weights (`train_mjx.main(resume=...)`).
- START. With probability DROP_PROB the robot is dropped from DROP_HEIGHT with a
  random orientation and random joint angles and settles for SETTLE_TIME with its
  servos holding those angles; otherwise it starts standing at `home`.
  FALL_MODE "supine" restricts the drop to lying on the back (the twin).
"""

from __future__ import annotations

import numpy as np

# ---------------------------------------------------------------- timing, model
CTRL_DT = 0.02            # policy at 50 Hz
SIM_DT = 0.004            # the model's own timestep
N_SUBSTEPS = int(round(CTRL_DT / SIM_DT))   # 5
EPISODE_STEPS = 400       # 8 s
ACTION_SCALE = 0.5        # rad per unit action, added to the current angle
NU = 29                   # every G1 joint is actuated

# ---------------------------------------------------------------- start states
DROP_PROB = 0.5           # else start standing at `home` (v1: 0.8; v2 practises balance more)
DROP_HEIGHT = 1.0         # m, pelvis height at release (clear of the floor in any orientation)
SETTLE_TIME = 1.0         # s with servos holding the random pose before the episode
ROOT_VEL = 0.5            # uniform +- on the six base velocities at release
# A random pose may put one body part inside another (54 % of uniform draws overlap by more
# than 1 cm at release; 8 % stay stuck after settling, a shoulder inside the chest, pushed
# apart with ~28 x body weight for the whole episode). No real robot can be there, so a
# drawn pose is rejected and drawn again when any two parts overlap by more than this.
# (Added 2026-12-05, after runs 1-4; those trained and were tested with overlapping starts.)
MAX_OVERLAP = 0.01        # m
MJX_CANDIDATES = 16       # MJX draws this many poses and keeps the first that passes

# ---------------------------------------------------------------- reward
Z_DES = 0.75              # m, pelvis height counted as fully up (home stands at 0.78)
UP_TOL = 0.05             # |g - down|^2 below this counts as upright (about 13 deg)
HEIGHT_TOL = 0.05         # m below Z_DES still counts as "at height"
SOFT_LIMIT = 0.95         # joint-limit cost starts at 95 % of each range
MAX_JOINT_SPEED = 2.0 * np.pi
FEET_XY_SCALE = 0.1       # m^2: feet 0.3 m from under the pelvis pay exp(-0.9) = 0.41
FEET_Z_SCALE = 0.05       # m: a foot 5 cm above the floor pays exp(-1) of feet_under
REWARD_SCALES = {
    "orientation": 1.0,
    "torso_height": 2.0,
    "feet_under": 1.0,
    "lift_torso": 3.0,        # v3

    "stand_bonus": 2.0,
    "posture": 1.0,
    "stand_still": 1.0,
    "action_rate": -0.001,
    "dof_pos_limits": -0.1,
    "torques": -1e-5,
    "dof_acc": -2.5e-7,
    "dof_vel": -0.1,
}
OBS_NOISE = {"gyro": 0.2, "gravity": 0.05, "joint_pos": 0.03, "joint_vel": 1.5}

# ---------------------------------------------------------------- success (the measurement)
STAND_Z = 0.65            # pelvis above this ...
STAND_TILT_DEG = 15.0     # ... and the pelvis within this of vertical ...
STAND_HOLD_STEPS = 50     # ... for 1 s without a break = stood up
OBS_SIZE = 3 + 3 + 3 * NU


def model_path() -> str:
    """Menagerie's G1 MJX scene: the one model both simulators load."""
    import mujoco_menagerie as mm

    return str(mm.get("unitree_g1").xml("scene_mjx"))


def load_model():
    import mujoco

    model = mujoco.MjModel.from_xml_path(model_path())
    model.opt.timestep = SIM_DT
    return model


class Constants:
    """Numbers read once from the compiled model (plain numpy arrays)."""

    def __init__(self, model):
        import mujoco

        assert model.nu == NU and model.nq == 7 + NU, (model.nu, model.nq)
        # every actuator drives the joint of the same index, in qpos order
        for a in range(model.nu):
            assert model.jnt_qposadr[model.actuator_trnid[a, 0]] == 7 + a
        self.home_qpos = np.array(model.keyframe("home").qpos, dtype=np.float64)
        self.default_pose = self.home_qpos[7:].copy()
        self.lowers, self.uppers = model.jnt_range[1:].T.copy()
        c = (self.lowers + self.uppers) / 2
        r = self.uppers - self.lowers
        self.soft_lowers = c - 0.5 * r * SOFT_LIMIT
        self.soft_uppers = c + 0.5 * r * SOFT_LIMIT
        self.ctrl_lo, self.ctrl_hi = model.actuator_ctrlrange.T.copy()
        self.pelvis = model.body("pelvis").id
        self.torso_site = model.site("imu_in_torso").id
        self.feet = np.array([model.site("left_foot").id, model.site("right_foot").id])

        def sensor(name):
            sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, name)
            return int(model.sensor_adr[sid]), int(model.sensor_dim[sid])

        self.gyro = sensor("gyro_pelvis")
        self.accel = sensor("accelerometer_pelvis")
        self.local_linvel = sensor("local_linvel_pelvis")
        self.global_angvel = sensor("global_angvel_pelvis")


# ---------------------------------------------------------------- shared arithmetic
def gravity_in_pelvis(pelvis_xmat_3x3):
    """Unit gravity in the pelvis frame: R^T (0, 0, -1) = -(third row of R)."""
    return -pelvis_xmat_3x3[2]


def motor_targets(xp, joint_qpos, action, c: Constants):
    return xp.clip(joint_qpos + ACTION_SCALE * action, c.ctrl_lo, c.ctrl_hi)


def observe_state(xp, gyro, gravity, joint_qpos, joint_qvel, last_act, c: Constants):
    """The 93 numbers the policy sees (noise is added by the caller)."""
    return xp.concatenate([gyro, gravity, joint_qpos - c.default_pose, joint_qvel, last_act])


def is_upright(xp, gravity):
    return xp.sum(xp.square(gravity - xp.array([0.0, 0.0, -1.0]))) < UP_TOL


def reward_terms(xp, *, gravity, pelvis_z, pelvis_xy, feet_pos, joint_qpos, joint_qvel,
                 joint_qacc, torques, action, last_act, last_last_act, c: Constants):
    """Unscaled reward terms. Positive terms are rewards, the rest costs.

    pelvis_xy: (2,) world x, y of the pelvis. feet_pos: (2, 3) world positions of the
    left_foot and right_foot sites (on the floor when standing: z = -0.003).
    """
    down = xp.array([0.0, 0.0, -1.0])
    ori_err = xp.sum(xp.square(gravity - down))
    upright = (ori_err < UP_TOL) * 1.0
    height = xp.minimum(pelvis_z, Z_DES)
    rise = xp.clip(height / Z_DES, 0.0, 1.0)          # 0 lying ... 1 standing height
    at_height = ((Z_DES - height) < HEIGHT_TOL) * 1.0
    gate = upright * at_height
    feet_mid = xp.mean(feet_pos[:, :2], axis=0)
    feet_xy_err = xp.sum(xp.square(feet_mid - pelvis_xy))
    feet_low = xp.exp(-xp.sum(xp.maximum(feet_pos[:, 2], 0.0)) / FEET_Z_SCALE)
    feet_under = feet_low * xp.exp(-feet_xy_err / FEET_XY_SCALE)
    standing = (pelvis_z > STAND_Z) * (-gravity[2] > np.cos(np.radians(STAND_TILT_DEG))) * 1.0
    over = xp.maximum(xp.abs(joint_qvel) - MAX_JOINT_SPEED, 0.0)
    limits = -xp.minimum(joint_qpos - c.soft_lowers, 0.0) + xp.maximum(joint_qpos - c.soft_uppers, 0.0)
    return {
        "orientation": rise * xp.exp(-2.0 * ori_err),
        "torso_height": rise,
        "feet_under": feet_under,
        # v3: straighten up over the feet. (1 - g_z)/2 is 0.5 with the pelvis horizontal
        # (run 2's all-fours pose) and 1 upright, so it has a slope where run 2 stopped;
        # times feet_under and rise, so sitting upright (feet out in front, pelvis low)
        # pays little: sit 0.07, all-fours 0.27, upright squat 0.48, standing 1.
        "lift_torso": rise * feet_under * (1.0 - gravity[2]) / 2.0,
        "stand_bonus": standing,
        "posture": gate * xp.exp(-0.5 * xp.sum(xp.square(joint_qpos - c.default_pose))),
        "stand_still": gate * xp.exp(-0.5 * xp.sum(xp.square(action))),
        "action_rate": xp.sum(xp.square(action - last_act))
                       + xp.sum(xp.square(action - 2.0 * last_act + last_last_act)),
        "torques": xp.sqrt(xp.sum(xp.square(torques))) + xp.sum(xp.abs(torques)),
        "dof_pos_limits": xp.sum(limits),
        "dof_acc": xp.sum(xp.square(joint_qacc)),
        "dof_vel": xp.sum(xp.square(over)),
    }


def total_reward(xp, terms):
    r = sum(REWARD_SCALES[k] * v for k, v in terms.items())
    return xp.clip(r * CTRL_DT, 0.0, 1e4)


def is_standing(pelvis_z, gravity) -> bool:
    """The measurement's definition of standing (numpy only)."""
    return bool(pelvis_z > STAND_Z and -gravity[2] > np.cos(np.radians(STAND_TILT_DEG)))


def fall_label(gravity) -> str:
    """Where the settled robot lies, from gravity in the pelvis frame."""
    gx, gy, gz = gravity
    if gx < -0.7:
        return "supine"       # back on the floor: the pelvis's forward axis points up
    if gx > 0.7:
        return "prone"        # face down
    if abs(gy) > 0.7:
        return "side"
    if gz < -0.7:
        return "upright"      # sitting, kneeling or still standing
    return "other"


# ---------------------------------------------------------------- start states (numpy)
SUPINE_QUAT = np.array([np.cos(-np.pi / 4), 0.0, np.sin(-np.pi / 4), 0.0])  # pitch -90 deg


def quat_mul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
                     w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
                     w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])


def sample_start_np(rng: np.random.Generator, c: Constants, fall_mode: str = "any",
                    drop_prob: float = DROP_PROB):
    """(qpos, qvel, dropped) for one episode, before settling."""
    qvel = np.zeros(6 + NU)
    qvel[:6] = rng.uniform(-ROOT_VEL, ROOT_VEL, 6)
    if rng.random() >= drop_prob:
        return c.home_qpos.copy(), qvel, False
    qpos = np.zeros(7 + NU)
    qpos[2] = DROP_HEIGHT
    if fall_mode == "supine":
        yaw = rng.uniform(-np.pi, np.pi)
        q_yaw = np.array([np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)])
        quat = quat_mul(q_yaw, SUPINE_QUAT) + rng.normal(0.0, 0.05, 4)
    elif fall_mode == "any":
        quat = rng.normal(size=4)
    else:
        raise ValueError(f"unknown fall_mode {fall_mode!r}")
    qpos[3:7] = quat / (np.linalg.norm(quat) + 1e-9)
    qpos[7:] = rng.uniform(c.lowers, c.uppers)
    return qpos, qvel, True
