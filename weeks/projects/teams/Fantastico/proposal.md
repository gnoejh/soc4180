# Project proposal (one page)

**Team:** Fantastico · **Members:** Arman Mannapov (A), Maxkamov Shoxrux (B), Muhammad (C), <name of D> · **Catalogue entry:** P8 · **Date:** 2026-12-04

## 1. The question (one sentence)

In which test worlds does the PPO push-recovery policy trained with domain randomisation
survive a larger exact sideways shove than the same PPO trained in the nominal world, and
by how much?

The quantity that answers it, and its unit: the **threshold**, the largest sideways force
(N, 0.2 s on the torso) up to which every tested force stands in at least 8 of 10
episodes, per policy and per test world.

## 2. The prediction (written 2026-12-04, before the first real run)

> We predict that, for every training seed K, **PPO random_sK's threshold is at least
> 20 N above PPO nominal_sK's in four test worlds: nominal, heavy (+15 kg), ice
> (friction 0.2) and weak servos (kp 0.6)**. The largest gap, about 40 N, will be with
> +15 kg. With +25 kg the gap will be below 20 N, because both policies fall at low
> forces there.
>
> **Why.** The policy sees 42 numbers and never the mass, the friction or the servo
> gain. PPO random therefore learned one response that has to work across the whole
> training range (mass -5..+10 kg, friction 0.3-1.2, kp 0.7-1.3). PPO nominal is fitted
> to one world only. A response built for that range should carry a little past its
> edges: +15 kg is 5 kg past the heaviest training torso, friction 0.2 is 0.1 below the
> most slippery and kp 0.6 is 0.1 below the softest servos. It should also help a
> little in the nominal world. Mass is the change PPO nominal has never felt at all, so
> the gap should be largest there; week 9 measured about +40 N with +15 kg and +20 N in
> the nominal world. +25 kg is 15 kg past the edge. No policy has felt anything like it,
> and the kp-500 servos sag more under the extra load, so we expect both policies to
> fall early and no clear gap.
>
> Before writing this prediction we had seen week 9's numbers (catalogue, P8), a trial
> run of one episode per cell, and the training curves of the 15 retrained policies
> (`checkpoints/*.csv`).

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

## 5. The check rule (frozen 2026-12-04, before the first evaluation)

> PASS if, for every training seed K in 0, 1, 2, PPO random_sK's threshold is >= PPO
> nominal_sK's + 20 N in each of nominal, heavy (+15 kg), ice (friction 0.2) and weak
> servos (kp 0.6). A force stands if >= 8 of 10 episodes stand.

That is 3 seeds x 4 worlds = 12 comparisons, and all 12 must hold. `SEEDS`, `MARGIN = 20`,
`STAND_FRACTION = 0.8` and `CHECK_WORLDS` in `project.py` say the same.

- **20 N** is one step of the force grid, the smallest difference the grid can show.
  The course judges by margins of at least this size.
- **8 of 10** forgives one or two unlucky push moments. A 6-of-10 rule would count
  near coin flips as "stands".
- **+25 kg is left out** because our prediction is that there is no gap there. If it
  were in the rule, the rule would contradict the prediction. Its thresholds are still
  printed and reported.
- A gap of exactly one grid step (as in week 9's nominal world) can fail for one seed.
  A `FAIL` will be reported as a `FAIL`, with its diagnosis.

## 6. Risks and the fallback

- **Compute.** On the team Mac 3 M steps take ~6 min with 8 environments (measured 2026-12-04). All 15 policies (5 worlds x
  3 seeds) are trained and committed. If a one-parameter policy does not learn, we report its learning
  curve (`checkpoints/*.csv`) and diagnose it rather than claim a result.
- **Knife edges.** Thresholds near a 10 N step may flip between laptops. We judge by
  margins of >= 20 N and print every count.
- **Direction.** Random-direction pushes are harder and mix strengths away; they are a
  separate test, never the main table.
