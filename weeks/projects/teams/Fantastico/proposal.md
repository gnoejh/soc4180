# Project proposal (one page)

**Team:** <name> · **Members:** <names> · **Catalogue entry:** P8 · **Date:** <YYYY-MM-DD>

> DRAFT. Fill in the names and the date, and rewrite sections 2 and 5 in your own words
> **before the first real run** of `project.py` (a run that writes `results.csv`).
> Copy the final PREDICTION text into `project.py` as well.

## 1. The question (one sentence)

In which test worlds does the PPO push-recovery policy trained with domain randomisation
survive a larger exact sideways shove than the same PPO trained in the nominal world, and
by how much?

The quantity that answers it, and its unit: the **threshold**, the largest sideways force
(N, 0.2 s on the torso) up to which every tested force stands in at least 8 of 10
episodes, per policy and per test world.

## 2. The prediction (written before the first real run)

> We predict <PPO random's threshold is at least N N above PPO nominal's in every test
> world; the largest gap in <world>; in <world> neither policy ...>, because <reason:
> which parameters were inside the training range (friction 0.3-1.2, mass -5..+10 kg,
> kp 0.7-1.3) and which test worlds lie outside it>.

## 3. The twin

`PPO nominal_sK` against `PPO random_sK`, for each training seed K = 0, 1, 2 (all retrained here
the same way; week 9's two checkpoints are a reference): the same `G1PushEnv`, observation (42 numbers),
network (128, 128), PPO settings and 3 M steps. Exactly one thing differs: the worlds the
training episodes drew from. Both are tested on identical episodes (episode k uses seed
k: the same push moment and starting crouch). `hold` (zero action) is printed as context.

## 4. The experiment

- Starts from: `weeks/09-scale-and-robustness/lab.py` and its checkpoints
  `push_nominal.zip`, `push_random.zip`; `soc4180.envs.G1PushEnv`.
- Sweep: 5 test worlds (nominal; +15 kg; +25 kg; ice, friction 0.2; weak servos, kp 0.6)
  x 3 policies (hold, PPO nominal, PPO random) x forces 0, 60, 80, 100, 120, 140 N,
  sideways (+y). Separate tests: `--direction 0` (from behind) and `--any-direction`.
- Repeats: 3 training seeds per policy (0, 1, 2), so a difference is not one lucky training
  run; 10 test episodes per cell (seeds 0-9); a cell "stands" at >= 8 of 10.
- One episode is 5 s simulated; the whole grid takes about 3 minutes on 10 processes (Mac, 12 cores).
  Measured: yes (120 episodes in 4 s, 2026-12-04).
- Then: train one-parameter policies (`run_all.py --train-only`: mass, friction, kp, 3 M
  steps each, the same PPO settings as week 9; ~6 min each on the team Mac with 8 environments, measured 2026-12-04)
  and add them to the same grid, to say *which* of the three randomisations buys which
  robustness.

## 5. The check rule (draft; frozen in week 14)

> PASS if, for every training seed K in 0, 1, 2, PPO random_sK's threshold is >= PPO
> nominal_sK's + 20 N in every test world
> (a force stands if >= 8 of 10 episodes stand).

## 6. Risks and the fallback

- **Compute.** On the team Mac 3 M steps take ~6 min with 8 environments (measured 2026-12-04). The main question needs no training
  (week 9's checkpoints). If a one-parameter policy does not learn, we report its learning
  curve (`checkpoints/*.csv`) and diagnose it rather than claim a result.
- **Knife edges.** Thresholds near a 10 N step may flip between laptops. We judge by
  margins of >= 20 N and print every count.
- **Direction.** Random-direction pushes are harder and mix strengths away; they are a
  separate test, never the main table.
