# Project proposal (one page)

**Team:** g1-getup · **Members:** U2310181 · U2310173 · U2310273 · U2310281 · **Catalogue entry:** P14 (own proposal) · **Date:** TODO (YYYY-MM-DD)

## 1. The question (one sentence)

> From what fraction of random falls does a PPO policy make the simulated G1 stand back up
> within 8 s, and does training on falls from every orientation beat training on falls
> onto the back only?

The quantity that answers it: the **success rate** over 100 held-out random falls (seeds
10000-10099). A fall counts as a success if the pelvis is above 0.65 m and within 15° of
vertical for 1 s without a break.

## 2. The prediction (written before the first real run)

> We predict 40 % for the main policy and 40 % for the twin, because 40
> (for example: a back-only policy never practises rolling over from the front or the side,
> which were about half of the test falls: 11 prone, 3 side, 7 supine and 3 other in the
> first 24 test seeds).

## 3. The twin

The same training (Brax PPO, same network, same 100M-step budget, same reward, same seed) with
**one** change: the training falls are only onto the back (`fall_mode="supine"`) instead
of any orientation. Both are tested on the same 100 random falls.

Baselines on the same falls: **hold** (servos hold the pose it landed in) and **limp**
(actuation disabled). Measured on the first 24 test falls: both 0 of 24.

## 4. The experiment

- Starts from: the MJX G1 from Menagerie (`scene_mjx`: capsule contacts for the whole body,
  real torque limits). The task (`getup_core.py`) is written once for both CPU MuJoCo
  (`getup_env.py`) and MJX (`getup_mjx.py`). It follows MuJoCo Playground's `Go1Getup`
  (Apache-2.0), adapted to the G1.
- Training: Brax PPO on a Colab or Kaggle GPU (`train_getup_colab.ipynb`), 100M steps per
  policy. A laptop SB3 run (`train_sb3.py`, CPU, 12 processes) is the third row and the
  fallback.
- Measurement: `project.py`, 100 held-out falls per policy, CPU MuJoCo on the laptop.
  It writes `results.csv`, prints the table by fall type, and prints `CHECK`.
- Timing: 48 baseline episodes took 5 s on the laptop. Colab T4 smoke run: ~9 min of
  compilation, then ~4,800 steps/s; Kaggle T4 x2 11,500 steps/s (measured), so 100M (114.7M after
  Brax rounds up) takes about 2.9 h per policy. Run 1 (Go1Getup reward, 65.5M): 0/100, it sits
  up and stops; run 2 changes the reward (README, "Run 2"): 0/100, it squats onto hands and
  feet and stops. Run 3 continues each policy from its own run-2 weights for another 98.3M
  steps with one added reward term, `lift_torso` (README, "Run 3").

## 5. The check rule (draft; frozen in week 14)

> PASS if the main policy stands up from at least 50 % of the 100 test falls **and** beats
> the twin by at least 20 percentage points.

## 6. Risks and the fallback

- **Compute.** It needs a Colab or Kaggle GPU for about 6 h (2 x 100M steps; the catalogue's P16 says "ask
  first"). Fallback: the laptop SB3 run, with a smaller question, for example: "does SB3
  stand up from back-falls at all within 30M steps?"
- **Non-convergence.** Report it as a diagnosis, not a failure to hide. Look at the reward
  split by term (logged), the action std, and which fall types never succeed.
- **Sim-to-sim mismatch** between MJX training and CPU testing. `parity_check.py` compares
  the two on the same start and actions before training.
