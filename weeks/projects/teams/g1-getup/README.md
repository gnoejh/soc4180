# g1-getup: can PPO make the G1 stand up from a random fall? (P14)

## Files

| file | what it is |
| --- | --- |
| `getup_core.py` | **The task, written once**: model, timing, observation, reward, falls, the definition of "stood up" |
| `getup_env.py` | `G1GetUpEnv`, the task on CPU MuJoCo (Gymnasium). Used for the measurement, the demo and SB3 |
| `getup_mjx.py` | `G1GetUp`, the same task in MJX (MuJoCo Playground `MjxEnv`), for Brax PPO on a GPU |
| `train_mjx.py` | Brax PPO training plus the export to `.npz`, checked against Brax's own inference |
| `train_getup_colab.ipynb` | Colab/Kaggle notebook: install, smoke run, main run, twin, download. **Generated**; do not edit |
| `make_notebook.py` | Regenerates the notebook from the four `.py` files above |
| `notebooks/train_getup_run1..4.ipynb` | The notebook exactly as each run trained (its own copy of the four `.py` files: run 1 Go1Getup reward, run 2 v2, run 3 v3 from run 2, run 4 the twin branches). Rebuilt 2026-12-04 from the recorded code edits (rebuilding reproduces the current files exactly); a note at the top of each says what it trained |
| `policy_np.py` | Runs an exported Brax policy in numpy, so the laptop needs no JAX |
| `train_sb3.py` | The laptop route: SB3 PPO with 12 CPU processes |
| `parity_check.py` | Same start and same actions in CPU and MJX: do the two agree? |
| `project.py` | **The measurement**: 100 held-out falls per policy, `results.csv`, table, `CHECK`; `--demo`, `--video`; `--curve checkpoints/getup_mjx_steps` (stand-up rate of every policy saved during training) |
| `scenarios.py` | Fixed cases for comparing policies: lying exactly face down, exactly on the back, and pushes from the front, behind, left and right while standing. Prints a table (time to stand; largest push survived per direction); `--view twin` plays them in the viewer with the push drawn as an arrow |
| `proposal.md` | The proposal: question, prediction, twin, check rule, risks |
| `model_spec.md` | Model, network, PPO settings and the three reward versions, for the report |
| `render_frames.py` | Frame strips of each policy on the fixed starts, for the slides (`figures/`) |
| `G1_Get-Up_with_PPO_P14.pdf` | The presentation |

## How to run

From the repository root, in the course environment:

```bash
uv run weeks/projects/teams/g1-getup/project.py      # the measurement: 100 held-out falls, results.csv, CHECK
uv run weeks/projects/teams/g1-getup/scenarios.py    # fixed cases: face down, on the back, pushes
uv run weeks/projects/teams/g1-getup/project.py --demo --policy twin_all --slow 4
uv run weeks/projects/teams/g1-getup/scenarios.py --view twin_all --cases face_down on_back
```

On macOS the viewer needs MuJoCo's launcher: `uv run mjpython weeks/projects/teams/g1-getup/project.py --demo`.

**Training (GPU).** Open `train_getup_colab.ipynb` on a Colab or Kaggle GPU runtime and run it
top to bottom (Kaggle: *Save & Run All (Commit)* runs it in the background). Section 5 trains
the main run and the twin, 98.3M steps each: about 2 h 50 min per policy on Kaggle's T4 x2
(measured 10,450 steps/s at 2048 envs; Colab T4 4,800). Run 3 first needs run 2's two `.pkl`
files attached (see "Run 3"). Every evaluation saves `*_latest.*`; section 6 resumes after a
disconnect. Download `getup_checkpoints.zip` and unzip it into `checkpoints/`.

**Laptop alternative.** `uv run weeks/projects/teams/g1-getup/train_sb3.py --steps 30000000`
takes about 3 h (about 2,700 steps/s with 12 processes, measured). It was not used for the results.

**Not in the repository (size).** The `.pkl` training states (needed only to resume training)
and the `*_steps/` folders of policies saved during training (about 250 MB; `--curve` reads
them). The final policy of every run is here as an `.npz` (about 0.9 MB each), and the
`curve_*.csv` files hold the curves measured from the snapshots.

## Measured so far (laptop, before any training)

- Holding the `home` pose with this model's servos (kp 75) does **not** stand: the robot
  falls forward within 3 s. Standing needs active balance.
- First 24 test falls: 11 prone, 7 supine, 3 side, 3 other. Hold and limp both stood up
  0 of 24.
- CPU env: about 2,000-2,600 control steps/s in one process, 8 ms per reset. SB3 with 12
  processes: about 2,700 steps/s.
- `parity_check.py` (CPU MuJoCo against MJX on CPU JAX, same start and same actions):
  pelvis height within 1.7 mm and reward within 0.004 over the first 0.5 s. PASS.
- The pipeline was checked end to end with a 20k-step Brax run on CPU JAX (locked versions:
  jax 0.11.1, brax 0.14.2, playground 0.2.0, mujoco 3.12.0). The `.npz` is 0.88 MB, numpy
  matches Brax's inference to 5e-7, and `project.py` loads it.
- Colab T4 smoke run (3M steps, 2048 envs): 566 s to the first evaluation (compilation),
  then about 4,800 steps/s; export matched Brax to 4e-7. It also exposed a bug, now fixed:
  with Brax's default `num_resets_per_eval=0` each env replays its first fall forever.

## Run 1 (2026-12-02): Go1Getup's reward learned to sit up, not to stand

- Kaggle T4 x2, 65.5M steps per policy (50M asked; Brax rounds up), 1 h 47 min each at
  11,500 steps/s. A first attempt crashed on two GPUs (the JAX 0.11 stand-in for
  `device_put_replicated` stacked both copies on GPU 0); fixed in `train_mjx.patch_jax`.
- Training curve (main / twin): eval reward 8.43 / 8.18, standing steps per episode 6.1 /
  6.2 at the end, flat after ~45M.
- `project.py` on 100 held-out falls: **mjx 0/100, twin 0/100**, hold 0/100, limp 0/100.
  CHECK FAIL. Highest pelvis per fall: median 0.21 m (max 0.50); final 0.18 m against 0.09
  m for the baselines -- **it sits up with the torso upright and stops** (seen in the demo).
- Why, from the reward: `orientation` paid in full for an upright torso at any height, and
  the way up (lean forward, pull the feet under the pelvis) lowered the reward first. Per
  step under v2's terms: lying 0.3, run 1's sitting 0.7, standing 7.9.
- Kept: `checkpoints/v1/`, `results_v1.csv`.

## Run 2: reward v2 (`getup_core.py`)

Height (weight 2), upright scaled by height, `feet_under` (feet on the floor under the
pelvis: the squat), a `stand_bonus`, `DROP_PROB` 0.5; evaluation on falls only. The
twin gets the same change, so the main-vs-twin comparison stays one change apart.

Result (2026-12-03, Kaggle T4 x2, 98.3M steps per policy, 2 h 51 min each at 10,450
steps/s):
- Training log at the end (main / twin): eval reward 14.4 / 12.1; per step height 0.58 /
  0.57, feet_under 0.82 / 0.57, upright 0.01 / 0.01; standing 0.0 / 0.0.
- `project.py`, 100 held-out falls: **mjx 0/100, twin 0/100**. Pelvis at the end: median
  0.48 m (run 1: 0.18 m); no fall above 0.56 m.
- `--curve` (50 falls per saved policy, `curve_getup_mjx_steps.csv`): final pelvis height
  0.21 m at 13M steps, 0.30 at 49M, 0.38 at 79M, **0.48 at 98M, still rising** (+0.10 m
  in the last 16M). 0 stood at every step count.
- `pose_run2.png`: from every fall type it reaches the same pose in ~2 s and holds it --
  **hands and feet on the floor, hips up at ~0.5 m, head down** (pelvis tilted 87-106
  deg). The squat worked; straightening up is not rewarded enough: upright pays only
  `rise * exp(-2 err)`, about 0.02 per step in that pose.
- Started standing (`drop_prob` 0, 20 episodes) the run-2 policy **balances**: 13/20 stood
  the whole 8 s, median 400/400 standing steps, final pelvis 0.79 m (run 1: 0/20, sits
  down to 0.18 m). So run 2 learned both ends of a get-up; the move between them is missing.
- Kept: `checkpoints/v2/`, `results_v2.csv`, `curve_v2_getup_mjx_steps.csv`.

## Run 3: reward v3, continued from run 2

- One new term, `lift_torso` = rise x feet_under x (1 - g_z)/2, weight 3: it pays for
  raising the torso while the feet stay under the pelvis. Its slope is not zero in run 2's
  pose (pelvis horizontal: 0.5), unlike `orientation`'s.
- Per-step reward under v3 on real poses (positive terms; 10 held-out falls each): run 1's
  sitting 0.81, run 2's all-fours 2.91, an upright squat (home with hips -1.2, knees 2.0,
  ankles -0.8, pelvis 0.49 m) 4.37, standing 10.99. Under v2 the step from all-fours to
  the squat was 0.59, under v3 1.46.
- Main and twin each continue from **their own** run-2 `.pkl` (`train_mjx.main(resume=...)`;
  the notebook finds them in a Kaggle Dataset input or `checkpoints/v2/`), 98.3M more steps
  each, about 2 h 50 min each on Kaggle T4 x2. The optimiser state is not saved, so Adam
  restarts; the value network meets a new reward and readjusts in the first evaluations.
- Upload for Kaggle: `checkpoints/v2/getup_mjx.pkl` and `checkpoints/v2/getup_mjx_supine.pkl`
  as one Dataset (*Add Input -> Upload*).

Result (2026-12-03, Kaggle T4 x2, 98.3M more steps per policy, 2 h 54 min each at 10,160
steps/s; files in `checkpoints/`, table in `results.csv` = `results_v3.csv`):
- Training log at the end (main / twin): standing steps per episode 140 / 221 (best main
  185 at 95M); per step height 0.71 / 0.77, upright 0.36 / 0.57, lift_torso 0.51 / 0.61.
- `project.py`, 100 held-out falls: **main 53/100, twin 79/100**, hold 0, limp 0.
  **CHECK FAIL**: main passes the 50 % line but the twin beats it by 26 points.

  | policy | stood | other | prone | side | supine | upright | median t |
  | --- | --- | --- | --- | --- | --- | --- | --- |
  | main (all falls) | 53/100 | 7/8 | **28/36** | 7/10 | 9/38 | 2/8 | 1.02 s |
  | twin (back only) | **79/100** | 8/8 | 18/36 | 9/10 | **37/38** | 7/8 | 1.28 s |

- By fall type the twin's one change does what the proposal argued, on the falls it never
  practised: main beats it on prone falls (28 vs 18 of 36). But main almost never gets up
  from the back (9/38), and the back is 38 of the 100 test falls; the twin gets up from 37.
- Once up they stay up: 2 of main's 53 and 1 of the twin's 79 are down again at 8 s.
- `--curve` (100 falls per saved policy; `curve_getup_mjx_steps.csv`,
  `curve_getup_mjx_supine_steps.csv`): main 0 until 36M, 3 % at 39M, 37 % at 46M, 40-49 %
  from 52M to 82M, 52-54 % from 85M. The twin 0 until 59M, then 1, 4, 32, 48, 62 % from
  62M to 75M and 63-79 % after, still rising at the end (75 % at 95M, 79 % at 98M).
- The prediction (`proposal.md` section 2, `project.py` `PREDICTION`) was not filled in
  and dated on disk when this measurement ran: `project.py` printed the TODO text.
- After standing up (50 held-out falls): the twin stands like `home` (joints 0.09 rad RMS
  from it, pelvis tilt 1.3 deg); main stands contorted (1.21 rad RMS; left hip pitch 2.98
  rad, past its 2.88 stop; hip yaw and roll near their limits) and leans 10.3 deg. The
  success test cannot tell the two apart. `posture` only pays within ~13 deg of vertical,
  which the twin reaches and main mostly does not.
- Kept: `checkpoints/v3/` (both policies, `run3_twin.pkl` = the twin's `.pkl` for run 4),
  `results_v3.csv`, `curve_v3_*.csv`.
- Lineage: v1 from scratch, not continued; v2 from scratch (v2 reward); v3 main from v2
  main, v3 twin from v2 twin.

## Run 4 (after the check): two branches of the run-3 twin

Not part of the graded comparison (run 3's CHECK stands). Both branches continue from the
run-3 twin (`checkpoints/v3/run3_twin.pkl`) with reward v3 and the same budget, 49.2M steps
each (about 1 h 25 min each on Kaggle T4 x2); one change:

| branch | training falls | `project.py` row | checkpoint |
| --- | --- | --- | --- |
| A | back only (as the twin) | `twin_more` | `checkpoints/getup_twin_more.npz` |
| B | all fall types | `twin_all` | `checkpoints/getup_twin_all.npz` |

Question: does practising the face-down falls (B) beat more of the same (A)? The run-3 twin
fails 18 of 36 face-down falls and almost nothing else.

Result (2026-12-05, Kaggle T4 x2, 49.2M steps per branch, 1 h 51 min each at 8,300 steps/s;
`results.csv` = `results_v4.csv`, `curve_v4_*.csv`):
- Training log (A / B): standing steps per episode 233 / 231 at the start, 297.5 / 309.6 at
  the end (best 310 / 321); upright 0.61 -> 0.76 / 0.79.
- `project.py`, 100 held-out falls: **A 99/100, B 99/100** (run-3 twin 79, main 53).

  | policy | stood | other | prone | side | supine | upright | median t |
  | --- | --- | --- | --- | --- | --- | --- | --- |
  | twin_more (A) | 99/100 | 8/8 | 35/36 | 10/10 | 38/38 | 8/8 | 1.10 s |
  | twin_all (B) | 99/100 | 8/8 | 35/36 | 10/10 | 38/38 | 8/8 | 1.04 s |

  Different policies (stand-up times differ on 94 of 100 falls; A fails seed 10010, B seed
  10034, both face down). **The face-down gap closed without practising face-down falls**:
  A never saw one and went from 18 to 35 of 36. More training, not the new fall type, did it.
- `--curve`: A 81 % after 1.6M steps, 90 % at 8M, 95 % at 28M, 97-99 % from 33M. B 83 %,
  89 %, 95 % at 18M, 96-100 % from 23M. B reaches the top a little earlier.
- `scenarios.py` (exact starts; largest push kept per direction, 50 N steps):

  | policy | face down | on back | front | behind | left | right |
  | --- | --- | --- | --- | --- | --- | --- |
  | main | 0.72 s | 3.06 s | 100 | 50* | 100 | 150 |
  | twin (run 3) | 2.00 s | 1.12 s | 100* | <50* | 50* | 50* |
  | twin_more (A) | 1.44 s | 0.90 s | 100* | 100* | 50* | 150* |
  | twin_all (B) | 0.96 s | 0.82 s | 100* | 100* | 100* | 150* |

  \* at the next push (+50 N) it fell and got up again by itself. One trial per force.
- Standing (50 held-out falls): both like `home` (0.11 / 0.10 rad RMS, tilt 1.3 / 1.6 deg),
  but **B is calmer**: joint speed 0.07 vs 0.20 rad/s, action change 0.009 vs 0.022 per
  step, drift after standing 0.02 vs 0.14 m (median).
- So the one change (all falls vs back only) made almost no difference to getting up (99 vs
  99) and a clear one to standing still: B is the better policy, by its stance, its faster
  face-down get-up and its push limits. One seed per branch.

## Credit

The task design follows MuJoCo Playground's `Go1Getup`
(`mujoco_playground/_src/locomotion/go1/getup.py`, playground 0.2.0, Apache-2.0),
adapted to the G1. The model is Menagerie's `unitree_g1/scene_mjx.xml` (BSD-3-Clause).

## Fall generator fix (2026-12-05, after run 4)

- Found while checking hardware stress: a uniform random joint pose can put one body part
  inside another. 54 % of draws overlap by more than 1 cm at release; 8 % stay stuck after
  settling, always a shoulder inside the chest (up to 7.9 cm), pushed apart with about 9 kN
  (28 x body weight) for the whole episode. In the old test set: seeds 10010, 10025, 10030,
  10034 of the first 40. No real robot can be in such a pose.
- Fix (`getup_core.MAX_OVERLAP` = 1 cm): `getup_env` draws again until no two parts overlap
  more than that; `getup_mjx` draws 16 poses and keeps the first that passes (checked: raw
  draws 33/64 overlap, chosen 0/64; 0 of 32 full resets stuck; parity check still PASS).
  The test falls of the same seeds change: the fall-type mix is now other 12, prone 27, side
  14, supine 38, upright 9 (was 8, 36, 10, 38, 8).
- Runs 1-4 trained (and were first tested) with the old generator. The tables above stay
  as measured (`results_v3.csv`, `results_v4.csv`). On the corrected falls
  (`results.csv` = `results_clean_falls.csv`):

  | policy | old falls | corrected falls | other | prone | side | supine | upright |
  | --- | --- | --- | --- | --- | --- | --- | --- |
  | main (run 3) | 53 | 60 | 7/12 | 26/27 | 11/14 | 10/38 | 6/9 |
  | twin (run 3) | 79 | 88 | 12/12 | 20/27 | 12/14 | 37/38 | 7/9 |
  | twin_more (A) | 99 | 100 | 12/12 | 27/27 | 14/14 | 38/38 | 9/9 |
  | twin_all (B) | 99 | 100 | 12/12 | 27/27 | 14/14 | 38/38 | 9/9 |

  The ranking and the run-3 CHECK (FAIL: main 60, twin 88) are unchanged.
- `notebooks/train_getup_run1..4.ipynb` keep the old generator (as run); the working
  notebook `train_getup_colab.ipynb` now has the fix.
