# G1 get-up: model, network and reward specification

For the report and the presentation. Every number below comes from the code
(`getup_core.py`, `getup_mjx.py`, `train_mjx.py`, `policy_np.py`) or from the measurements
in `README.md`.

## 1. The task in one line

Train the Unitree G1 (29 joints) with PPO to stand up from a random fall. **Success** means
the pelvis is above 0.65 m and within 15° of vertical, held for 1 s (50 control steps).
Each attempt gets 8 s. The policy is tested on 100 held-out falls.

## 2. The robot and the simulator

| item | value |
| --- | --- |
| robot model | Menagerie `unitree_g1/scene_mjx.xml` (BSD-3) |
| joints | 29 actuated hinges: legs 2×6, waist 3, arms 2×7, plus a free-floating base. `qpos` has 36 numbers, `qvel` 35 |
| collision geometry | capsules for the hands, elbows, shoulders, wrists, hips, thighs, shins, pelvis, torso and head, with explicit floor contacts, so the robot can push off its hands and knees |
| actuators | position servos, kp 75 (ankles and wrists 20) |
| torque limits | hip 88, knee 139, ankle 50, arms 25 N·m |
| physics | MuJoCo 3.12, timestep 4 ms (250 Hz) |
| control | 50 Hz (0.02 s), 5 physics steps per action |
| episode | 400 steps = 8 s, with no early termination (only on NaN) |
| training simulator | MJX (MuJoCo in JAX, `impl="jax"`) on GPU, via MuJoCo Playground's `MjxEnv` |
| test simulator | CPU MuJoCo (Gymnasium environment `G1GetUpEnv`). Checked against MJX with `parity_check.py`: pelvis height within 1.7 mm, reward within 0.004 |

With these servo gains, **simply holding the standing pose does not stand**: the robot tips
forward within 3 s. So a robot that stays standing is one the policy is actively balancing.

## 3. MDP: observation, action, start states

**Action (29 numbers in [−1, 1]).** Each servo target is the current joint angle plus
0.5·a rad, clipped to the joint range. So a = 0 holds the current pose. This "current +
delta" form follows MuJoCo Playground's Go1Getup, which found it learned getting up better
than "home pose + offset".

**Policy observation, `state` (93 numbers, all available on a real G1):**

| part | size | noise during training (uniform ±) |
| --- | --- | --- |
| pelvis gyro | 3 | 0.2 rad/s |
| gravity direction in the pelvis frame | 3 | 0.05 |
| joint angles minus the `home` pose | 29 | 0.03 rad |
| joint velocities | 29 | 1.5 rad/s |
| previous action | 29 | — |

**Critic observation, `privileged_state` (197 numbers, simulation only).** It contains the
93 numbers above plus:
- the noise-free gyro and gravity (3 + 3);
- the accelerometer (3);
- the local linear velocity (3);
- the global angular velocity (3);
- the joint angles and velocities (29 + 29);
- the actuator forces (29);
- the pelvis height (1);
- the torso height (1).

This is an **asymmetric actor-critic**: the critic sees the true state during training, while
the actor sees only what the robot's own sensors measure.

**Start states:**
- With probability `DROP_PROB`, the robot is dropped:
  - pelvis at 1.0 m;
  - a random orientation (uniform quaternion);
  - random joint angles, uniform inside their limits;
  - base velocity uniform ±0.5.
- It then settles for 1 s with its servos holding that pose.
- Otherwise the episode starts standing at `home`, which is where balancing is practised.
- `DROP_PROB` was 0.8 in v1 and 0.5 from v2 on.
- **Twin:** `fall_mode="supine"`, so the drop always lands on the back, with a random heading.
- **Fall generator fix** (2026-12-05, after run 4): a drawn pose is rejected if two body
  parts overlap by more than 1 cm.
  - Before the fix, 8% of starts stayed stuck with a shoulder inside the chest.
  - On the CPU the pose is drawn again until it passes. MJX draws 16 poses and keeps the
    first valid one.
  - Runs 1–4 trained with the old generator.

## 4. Network architecture

Brax PPO's default networks (`ppo_networks.make_ppo_networks`), with these sizes:

| | policy (actor) | value (critic) |
| --- | --- | --- |
| input | `state`, 93 | `privileged_state`, 197 |
| input normalisation | running mean/std (`normalize_observations=True`) | same |
| hidden layers | 512 → 256 → 128 | 512 → 256 → 128 |
| activation | swish (x·sigmoid(x)) | swish |
| output | 58 = 29 means + 29 scales | 1 (state value) |
| parameters | **219,834** (counted from the exported `.npz`) | 265,729 |

The **action distribution** is a tanh-squashed Gaussian:
- The scale comes from a softplus of the second half of the output.
- During training, actions are sampled from it.
- When deployed, the action is deterministic: a = tanh(mean).

**Deployment on the laptop:**
- `train_mjx.export` writes the normaliser and the four weight matrices to an `.npz` of
  about 0.9 MB.
- `policy_np.py` runs the network in plain numpy, with no JAX.
- Checked against Brax's own inference: they match to 5·10⁻⁷.

## 5. PPO hyperparameters (`train_mjx.PPO`, from Playground's G1/Go1 settings)

| parameter | value |
| --- | --- |
| algorithm | PPO (Brax 0.14.2), clipped surrogate, GAE |
| parallel environments | 4096 |
| rollout length (`unroll_length`) | 20 steps |
| batch size × minibatches | 256 × 32 |
| steps per update | 163,840 (= 256 × 32 × 20) |
| epochs per batch (`num_updates_per_batch`) | 4 |
| discount γ | 0.97 |
| GAE λ | 0.95 (Brax default) |
| clip ε | 0.2 |
| learning rate | 3·10⁻⁴ (Adam) |
| entropy coefficient | 0.01 |
| max gradient norm | 1.0 |
| reward scaling | 1.0 |
| evaluations | 31 (a progress line and a saved policy every 3.28M steps) |
| resets per evaluation | 10 (new random falls; with Brax's default of 0, every environment replays its first fall forever) |
| hardware | Kaggle, 2 × T4 GPUs, about 8,300–11,500 steps/s |

## 6. Rewards, version by version

All versions share the same structure. Each step:

**r = clip( Δt · Σᵢ wᵢ · termᵢ , 0, 10⁴ )**, with Δt = 0.02 s.

Notation:
- g = gravity in the pelvis frame; it is (0, 0, −1) when upright.
- err = ‖g − (0,0,−1)‖².
- z = pelvis height.
- rise = clip(min(z, 0.75)/0.75, 0, 1), which goes from 0 lying to 1 standing.
- upright = [err < 0.05], i.e. within about 13°.
- at_height = [0.75 − min(z, 0.75) < 0.05].
- gate = upright · at_height.

### Costs (identical in v1, v2 and v3)

| term | formula | weight |
| --- | --- | --- |
| action_rate | ‖aₜ − aₜ₋₁‖² + ‖aₜ − 2aₜ₋₁ + aₜ₋₂‖² | −0.001 |
| torques | ‖τ‖₂ + ‖τ‖₁ | −10⁻⁵ |
| dof_pos_limits | how far past 95% of each joint range | −0.1 |
| dof_vel | Σ max(\|q̇\| − 2π, 0)² | −0.1 |
| dof_acc | ‖q̈‖² | −2.5·10⁻⁷ |

### v1: Go1Getup's reward (run 1)

| term | formula | weight |
| --- | --- | --- |
| orientation | exp(−2·err) | 1 |
| torso_height | exp(min(z, 0.75)) − 1 | 1 |
| posture | upright · exp(−½‖q − q_home‖²) | 1 |
| stand_still | gate · exp(−½‖a‖²) | 1 |

- **Idea:** be upright, be high, then hold the standing pose and stay still.
- **What happened** (65.5M steps from scratch): **0/100**. The robot sat up with an upright
  torso, pelvis at 0.18 m, and stopped.
- **Why:** `orientation` paid in full for an upright torso **at any height**. Getting up
  from sitting (lean forward, pull the feet under the pelvis) first *lowers* the reward, so
  sitting was a local optimum.

### v2: every stage of a get-up pays more than the one before (run 2)

| term | formula | weight |
| --- | --- | --- |
| orientation | **rise ·** exp(−2·err) | 1 |
| torso_height | **rise** (linear) | **2** |
| **feet_under** (new) | exp(−Σ max(foot_z, 0)/0.05) · exp(−‖feet_mid_xy − pelvis_xy‖²/0.1) | 1 |
| **stand_bonus** (new) | [z > 0.65 and tilt < 15°], the success test itself | 2 |
| posture | **gate** · exp(−½‖q − q_home‖²) | 1 |
| stand_still | gate · exp(−½‖a‖²) | 1 |

- **Idea:** rank the stages so that lying < sitting < squatting < standing.
  - Uprightness is scaled by height, so sitting upright pays little.
  - Height pays twice as much.
  - A new term pays for both feet on the floor under the pelvis (the squat).
  - A bonus is paid on every step that passes the success test.
  - DROP_PROB was lowered to 0.5, so balancing is practised more.
- **What happened** (98.3M steps from scratch): **0/100**, but the robot got much higher.
  - From every fall it reached the same pose: hands and feet on the floor, hips at about
    0.5 m, head down.
  - Started standing, it **balanced** (13 of 20 stood the full 8 s).
  - So it learned both ends of a get-up, but not the move between them.
- **Why:** with the pelvis horizontal, `orientation` paid only about 0.02 per step, too
  little to make it straighten up.

### v3 = v2 + lift_torso (runs 3 and 4)

| term | formula | weight |
| --- | --- | --- |
| **lift_torso** (new) | rise · feet_under · (1 − g_z)/2 | **3** |

All other terms are unchanged from v2.

- **Idea:** pay for raising the torso *while the feet stay under the pelvis*.
  - (1 − g_z)/2 is 0.5 with the pelvis horizontal and 1 when upright, so unlike
    `orientation` its slope is not zero in run 2's all-fours pose.
  - Multiplying by feet_under and rise keeps sitting cheap.
  - Its value in typical poses: sitting 0.07, all-fours 0.27, upright squat 0.48,
    standing 1.
- **Per-step reward under v3** (positive terms, measured on real poses):

  | pose | reward per step |
  | --- | --- |
  | sitting (run 1) | 0.81 |
  | all-fours (run 2) | 2.91 |
  | upright squat | 4.37 |
  | standing | 10.99 |

  The step from all-fours to the squat grew from 0.59 under v2 to 1.46 under v3.
- **What happened:** see the table below. The robot now gets up.

## 7. Runs and results

| run | reward | started from | training falls | steps | test result (100 falls) |
| --- | --- | --- | --- | --- | --- |
| 1 main / twin | v1 | scratch | all / back only | 65.5M each | 0 / 0 |
| 2 main / twin | v2 | scratch | all / back only | 98.3M each | 0 / 0 |
| 3 main / twin | v3 | own run-2 weights | all / back only | +98.3M each | **53 / 79** (CHECK FAIL) |
| 4 A `twin_more` | v3 | run-3 twin | back only | +49.2M | **99** |
| 4 B `twin_all` | v3 | run-3 twin | all | +49.2M | **99** (best) |

**Corrected falls** (after the generator fix, same seeds): main 60, twin 88, A 100, B 100.

**Total training behind the best policy (B):**
- 98.3M steps of run 2 (v2), then 98.3M of run 3 (v3) and 49.2M of run 4 (v3).
- That is about 246M steps, roughly 7.5 GPU-hours on Kaggle.

**Why B is the best:**
- It gets up equally often as A (both 99, or 100 on the corrected falls).
- **It stands calmer:**
  - joint speed: 0.07 vs 0.20 rad/s;
  - drift after standing: 0.02 vs 0.14 m.
- **It gets up faster from face down:** 0.96 vs 1.44 s.
- **It survives larger sideways pushes** (`scenarios.py`).

**Takeaways for the presentation:**
1. **The reward shape decided what was learned.** Each failure was a local optimum the
   reward allowed: sitting in v1, all-fours in v2. Each fix removed one plateau.
2. **More training closed the face-down gap.** The twin, trained only on back falls, went
   from 18 to 35 of 36 face-down falls in run 4 without ever practising one.
3. **The success test does not see the quality of the stance.** Run-3 main "stood", but
   contorted, with joints near their limits. The stance had to be measured separately.
