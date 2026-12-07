# P8 report: learned push recovery, which randomisation helps

**Team:** Fantastico · **Members:** Arman Mannapov (A), Maxkamov Shoxrux (B), Muhammad (C),
Arjin (D) · **Catalogue entry:** P8 · **Proposal and prediction:** 2026-12-04

## 1. The question and the prediction

Copied exactly as dated in `proposal.md` (2026-12-04). The question did not
change.

**The question.** In which test worlds does the PPO push-recovery policy trained with
domain randomisation survive a larger exact sideways shove than the same PPO trained in
the nominal world, and by how much?

The quantity that answers it, and its unit: the **threshold**, the largest sideways force
(N, 0.2 s on the torso) up to which every tested force stands in at least 8 of 10
episodes, per policy and per test world.

**The prediction (written 2026-12-04, before the first real run).**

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

## 2. The setup

**The robot and the task.** The Unitree G1 humanoid (MuJoCo Menagerie) in the course's
`soc4180.envs.G1PushEnv`. Every episode starts in a bent-knee crouch (each leg joint
nudged by up to 0.02 rad) and lasts 5 s. Decisions are made at 50 Hz, so an episode
is 250 decisions. At a random moment between 1 s and 3 s a horizontal force pushes
the torso (`xfrc_applied` on `torso_link`) for 0.2 s, ten decisions. In training, the
size is uniform in 0-200 N and the direction is uniform over 360 degrees. The episode ends early, as a
fall, when the torso tilts past sin(tilt) > 0.7 (44.4 degrees).

**What the policy sees and does.**

| | |
| --- | --- |
| sees (42 numbers) | gravity in the body frame (3), torso gyro (3), the 12 leg joint angles minus the crouch, the 12 leg joint velocities, its own previous action (12) |
| does **not** see | the torso mass, the floor friction, the servo stiffness, the push (size, direction, moment), its own height or velocity (`privileged=False`) |
| does | 12 numbers in [-1, 1]; each leg servo's target = crouch + 0.3 rad x action. The arms and waist hold the crouch; the servos are MuJoCo position actuators (kp 500) |
| reward per decision | 1.5 exp(-v^2/0.25) for standing still (v = forward pelvis velocity) + 0.5 x uprightness + 0.5 alive - 0.01 sum(a^2) - 0.05 sum((a - a_prev)^2): at most 2.5, so at most 625 per episode |

**The learner.** PPO from stable-baselines3. The actor and the critic are each a network
42 -> 128 -> 128 (tanh), and the actor outputs 12 means. `log_std_init = -2`, so
the exploration std starts at 0.135. This is week 8's lesson: with std 1.0 the
sampled robot falls before the push arrives, and PPO learns only about falling.
Each update uses 4,096 steps (8 environments x 512, as week 9's 16 x 256), with
batch 1024, 5 epochs, learning rate 3e-4 and gamma 0.99. Everything else is SB3's
default (GAE lambda 0.95, clip 0.2). Each policy trains for 3 M steps (3,002,368:
733 updates), on the CPU. Every setting is recorded in
`checkpoints/push_{world}_s{seed}.json`.

**Five training worlds.** Each training episode draws its world from one of these
uniform ranges (`project.py`, `training_worlds()`). The ranges are week 9's
`RANDOM_WORLD`.

| training world | friction scale | torso mass added | servo stiffness (kp) scale |
| --- | --- | --- | --- |
| `nominal` | 1.0 | 0 kg | 1.0 |
| `random` | 0.3-1.2 | -5..+10 kg | 0.7-1.3 |
| `mass` | 1.0 | -5..+10 kg | 1.0 |
| `friction` | 0.3-1.2 | 0 kg | 1.0 |
| `kp` | 1.0 | 0 kg | 0.7-1.3 |

When kp is scaled by k, the servo damping is scaled by sqrt(k), so every joint keeps its damping ratio.

**Three seeds per world: 15 policies.** Seeds 0, 1 and 2. A seed sets the network's
first weights, PPO's sampled actions and every environment's random stream (worker i
of seed K resets with seed 1000 K + i). Three seeds show whether a difference survives
a different training run.

**Where it ran.** On the team Mac (Apple M4 Pro, 12 cores, 24 GB), 2026-12-04, one
command: `run_all.py --train-only --seeds 0 1 2`. Each policy took 5.1-5.5 min,
79 min for all 15 (`logs/train_*.log`). Week 9's checkpoints took ~16 min each
(`seconds` in their csv).

**Where the code came from.** Week 9's `lab.py` and its two checkpoints. The SB3
call that made them is week 9's training script (`git show
7e79ce0:weeks/12-robustness/robust.py`), copied with the same settings. The shape
comes from the project template (`templates/project_template.py`). `light_vec.py`
is ours. It runs the environment workers without importing torch: SB3's own
workers committed ~1.8 GB each and ran a 16 GB Windows laptop out of memory (see
the team README).

![Learning curves](training.png)

**Did every policy learn?** Yes. `plot_training.py` reads `checkpoints/*.csv` and
prints `logs/plot_training.log`. Every one of the 15 curves rises from 103-143
decisions at 0.1 M steps to a plateau by ~1 M steps:

- final training episode length: 164-186 of 250;
- mean over the last 500 k steps: 166.8-177.6;
- week 9's two checkpoints, for reference: 172.8 and 173.4.

No world and no seed stands apart.

The plateau sits well below 250 for two reasons:
- training shoves reach 200 N in any direction;
- shoves from the front or back are far harder than sideways ones. In the nominal
  test world, every one of the six twin policies already fails at 60 N when shoved
  from behind (threshold 0 N in `logs/evaluate_back.log`); sideways, the same six
  hold 60-80 N.

So many training episodes end in a fall whatever the policy does. Each training
world is also scored only in its own worlds. **The training curves therefore
cannot rank the policies.** The evaluation can: identical, exact sideways shoves
in the same five test worlds (section 4).

## 3. The twin

**`PPO random_sK` against `PPO nominal_sK`, for each seed K = 0, 1, 2.** Within a
pair, everything is the same:
- the environment code, observation, action and reward;
- the network and every PPO setting;
- the 3 M steps and the 8 environments;
- the seed K, so the same first weights.

Exactly one thing differs: the world dict each training episode draws from.
`random` draws friction x0.3-1.2, torso mass -5..+10 kg and kp x0.7-1.3 anew every
episode; `nominal` holds them at 1.0, 0 kg and 1.0.

The pair is closer still. `NOMINAL_WORLD` is written as ranges of zero width,
(1, 1) and (0, 0), so the nominal environment uses the same random numbers as the
random one. As a result, the k-th training episode of worker i gets **the same push**
(moment, size, direction) and the same starting crouch in both twins. Checked:
50 of 50 episodes identical for worker 0 of seed 0. The policy's own sampled
actions still differ (they come from torch, and the two policies drift apart).
Only the world differs.

**Why this answers the question.** Both twins are tested on identical episodes:
the same test worlds and forces, and episode k uses seed k (the same push moment
and crouch). So a difference in threshold within a pair can only come from the
training worlds. Pairing by seed keeps the training-run noise inside each
comparison instead of adding it. The three pairs show whether the difference
repeats. This is why the CHECK asks for every seed, not for an average
(section 5).

**The other three policies are twins of `random` too.** `mass`, `friction` and `kp`
each keep one of `random`'s three ranges and hold the other two at nominal. The
setup is otherwise identical, including the identical pushes. Compared with
`nominal_sK`, each one says which randomisation buys what (section 6). Week 9's
`PPO nominal` / `PPO random` are a reference only, not part of the twin: they were
trained on another machine with 16 environments.

## 4. The results

**Where the numbers come from.** One run of `run_all.py --eval-only` on 2026-12-04
(Windows 11, Intel Core i5-13420H, 8 cores / 12 threads, 16 GB; 3 evaluation processes
chosen by `light_vec.pick_jobs` from free memory): 5 test worlds x 18 policies (`hold`,
week 9's two checkpoints, our 15) x 6 forces x 10 episodes = **5,400 episodes in 296 s**,
written to `results.csv`; the full printout is `logs/evaluate.log`. Every table below is
printed from `results.csv` by `plot.py` (`logs/plot.log`), which recomputes the
thresholds with `project.py`'s own `threshold()`; nothing was typed by hand.

Each cell is 10 episodes (seeds 0-9: the same push moment and starting crouch for every
policy). A force *stands* if at least 8 of 10 episodes stand; the **threshold** is the
largest force up to which every tested force stands. "-" means the policy does not stand
in 8 of 10 episodes **even with no push**, so it has no threshold at all (it is not 0 N).

### 4.1 The thresholds of the twin, seed by seed (sideways push, the main test)

Gap = random_sK - nominal_sK. The CHECK needs a gap of at least +20 N in every CHECK
world for every seed.

| test world | nominal_s0 | random_s0 | gap | nominal_s1 | random_s1 | gap | nominal_s2 | random_s2 | gap | in CHECK |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| nominal | 60 | 80 | +20 ok | 60 | 80 | +20 ok | 80 | 60 | -20 NOT | yes |
| heavy (+15 kg) | 100 | 80 | -20 NOT | 80 | 100 | +20 ok | 100 | 80 | -20 NOT | yes |
| heavy (+25 kg) | - | 60 | n/a | - | 60 | n/a | 80 | 80 | +0 | no |
| ice (friction 0.2) | 80 | 100 | +20 ok | 80 | 80 | +0 NOT | 100 | 80 | -20 NOT | yes |
| weak servos (kp 0.6) | 60 | 80 | +20 ok | 60 | 80 | +20 ok | 60 | 0 | -60 NOT | yes |

**6 of the 12 comparisons hold.** Seed 1 passes 3 of 4 (ice is a tie at 80 N), seed 0
passes 3 of 4 (with +15 kg it is the *nominal* policy that is 20 N stronger), and seed 2
fails all four: there `random_s2` is weaker than `nominal_s2` in every CHECK world.

![thresholds](thresholds.png)

*Figure: `thresholds.png` (`plot.py`). Grey PPO nominal_sK, blue PPO random_sK, hatched
week 9's two checkpoints; the red line is where random_sK had to reach (nominal_sK + 20 N);
a cross is "no threshold" (falls with no push).*

### 4.2 The counts behind them, the three seeds pooled

Episodes stood out of 30 (10 episodes x 3 training seeds) per cell. This is the table to
read when a threshold looks like a knife edge.

| test world | policy (3 seeds pooled) | 0 N | 60 N | 80 N | 100 N | 120 N | 140 N |
| --- | --- | --- | --- | --- | --- | --- | --- |
| nominal | PPO nominal_s0-2 | 30/30 | 30/30 | 17/30 | 0/30 | 0/30 | 0/30 |
| nominal | PPO random_s0-2 | 30/30 | 30/30 | 21/30 | 0/30 | 0/30 | 0/30 |
| heavy (+15 kg) | PPO nominal_s0-2 | 28/30 | 30/30 | 30/30 | 24/30 | 1/30 | 0/30 |
| heavy (+15 kg) | PPO random_s0-2 | 30/30 | 30/30 | 30/30 | 13/30 | 0/30 | 0/30 |
| heavy (+25 kg) | PPO nominal_s0-2 | 10/30 | 10/30 | 10/30 | 6/30 | 2/30 | 0/30 |
| heavy (+25 kg) | PPO random_s0-2 | 30/30 | 29/30 | 15/30 | 5/30 | 0/30 | 0/30 |
| ice (friction 0.2) | PPO nominal_s0-2 | 30/30 | 30/30 | 28/30 | 17/30 | 1/30 | 0/30 |
| ice (friction 0.2) | PPO random_s0-2 | 30/30 | 30/30 | 30/30 | 19/30 | 3/30 | 0/30 |
| weak servos (kp 0.6) | PPO nominal_s0-2 | 30/30 | 30/30 | 1/30 | 0/30 | 0/30 | 0/30 |
| weak servos (kp 0.6) | PPO random_s0-2 | 30/30 | 20/30 | 20/30 | 0/30 | 0/30 | 0/30 |

What the counts say, world by world:

- **Nominal.** No clear difference: 21/30 against 17/30 at 80 N, and both 0/30 from
  100 N. One grid step separates the seeds in either direction.
- **Heavy (+15 kg).** The opposite of the prediction: at 100 N nominal stands 24/30,
  random 13/30. The predicted gap of about +40 N is not there in any seed.
- **Heavy (+25 kg)** (not in the CHECK). The only large, consistent difference: two of
  three nominal policies (`nominal_s0`, `nominal_s1`) fall with **no push** (0/10 each),
  every random policy stands unpushed (30/30) and at 60 N (29/30). The prediction said
  "no clear gap" here; at 0-60 N there is one, in random's favour. From 80 N on both
  are weak (15/30 and 10/30).
- **Ice (friction 0.2).** Almost equal: 19/30 against 17/30 at 100 N.
- **Weak servos (kp 0.6).** At 80 N random 20/30 against nominal 1/30, a real gap for
  seeds 0 and 1 (10/10 against 1/10 and 0/10). `random_s2` falls in every episode at
  60 N (0/10) while the other two random seeds stand 10/10: one training seed carries the
  whole failure.

### 4.3 The spread between training seeds is as large as the margin

The same training world, a different seed, moves a threshold by 20 N or more:
`nominal_s0/s1/s2` give 60/60/80 N in the nominal world; `random_s0/s1/s2` give
80/100/80 N with +15 kg and 80/80/0 N with weak servos. The CHECK margin is 20 N, one
grid step. So a single seed cannot decide the question, which is why the rule asked for
every seed; with three seeds the honest summary is "no consistent gap in the four CHECK
worlds".

### 4.4 Week 9's two checkpoints, re-measured on this machine (reference only)

| test world | PPO nominal (week 9) | PPO random (week 9) | gap |
| --- | --- | --- | --- |
| nominal | 80 | 100 | +20 |
| heavy (+15 kg) | 80 | 120 | +40 |
| heavy (+25 kg) | 0 | 100 | +100 |
| ice (friction 0.2) | 80 | 100 | +20 |
| weak servos (kp 0.6) | 60 | 80 | +20 |

Week 9's pair reproduces the course's numbers (catalogue P8: +40 N with +15 kg, +20 N
nominal) and *would* meet the margin in all four CHECK worlds. Our 15 retrained policies
do not. The pair differs from ours in more than the training world (another machine, 16
environments x 256 steps per update against our 8 x 512 on the team Mac, one seed each),
so this table is context, not a twin; why the retrained gap is smaller is §6's question.

### 4.5 The one-parameter policies (the stretch), thresholds in N

| test world | mass_s0 | mass_s1 | mass_s2 | friction_s0 | friction_s1 | friction_s2 | kp_s0 | kp_s1 | kp_s2 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| nominal | 80 | 80 | 80 | 80 | 80 | 80 | 80 | 80 | 80 |
| heavy (+15 kg) | 120 | 100 | 100 | 100 | 100 | - | 100 | 60 | 100 |
| heavy (+25 kg) | - | 60 | 80 | 60 | 0 | - | - | - | 0 |
| ice (friction 0.2) | 120 | 80 | 80 | 120 | 100 | 100 | 100 | 80 | 100 |
| weak servos (kp 0.6) | 80 | 80 | 60 | 80 | 60 | 80 | 60 | 60 | 60 |

(from the full table in `logs/evaluate.log`.) Two things stand out. With **+25 kg** the
mass family holds up best: pooled over the three seeds, mass stands 26/30 unpushed and
26/30 at 60 N, friction 20/30 and 16/30, kp 14/30 and 6/30 (`friction_s2` already fails
with +15 kg: 5/10 unpushed, 0/10 from 60 N). And the **kp** policies are *not* the best with weak servos (60-60-60 N,
against 80-80-60 N for mass): randomising the servo gain during training did not buy
robustness to weaker servos. Whether this is a pattern or seed noise needs §6's run.

### 4.6 The extra tests (separate files, not the main table)

Both use the same 18 policies, worlds, forces and 10 episodes per cell; only the push
direction changes (`results_back.csv`, `logs/evaluate_back.log`, 5,400 episodes in
208 s; `results_any.csv`, `logs/evaluate_any.log`, 5,400 episodes in 212 s; tables in
`logs/plot_back.log`, `logs/plot_any.log`; figures `thresholds_back.png`,
`thresholds_any.png`).

| test | CHECK comparisons that hold | what it shows |
| --- | --- | --- |
| sideways, +y (main) | 6 of 12 | see above |
| from behind, +x (`--direction 0`) | 0 of 12 | in the nominal world all six twin policies have threshold 0 N (60 N pooled: nominal 7/30, random 8/30); with +15 kg nominal stands more at 80 N (29/30 against 20/30) |
| random direction (`--any-direction`) | 3 of 12 | pooled counts within 6 episodes of 30 of each other everywhere except +25 kg, where random stands unpushed 30/30 and nominal 10/30 |

**Why these are not the main table.** The policies were trained and the question was
asked for sideways shoves. A push from behind is a different task: the crouched G1 falls
from 60 N forwards/backwards even in the nominal world (week 8 found front/back pushes on
the crouch to be a knife edge and used sideways pushes for that reason), so almost every threshold is 0 or 60 N and a 20 N margin cannot
show. A random direction mixes sideways and front/back pushes in each cell, so it
averages a strong case with a weak one; the course warns that such a test once made
randomisation look useless (`project.py`, TRAP). Neither changes the main answer: no
test direction shows random_sK consistently 20 N above nominal_sK, and every direction
shows random's advantage at +25 kg with no or small pushes.

**In one sentence:** the CHECK fails, 6 of 12; retrained with three seeds, domain
randomisation gives no consistent 20 N gain against a sideways shove in the nominal,
+15 kg, ice or weak-servo worlds, and its one clear benefit is that it still stands
with +25 kg, where two of three nominal policies fall without being pushed.

## 5. The check

**The rule, as committed before any evaluation** (commit `cb02008`,
2026-12-04 22:32 +0500; `git log` is the evidence):

> PASS if, for every training seed K in 0, 1, 2, PPO random_sK's threshold is >= PPO
> nominal_sK's + 20 N in each of nominal, heavy (+15 kg), ice (friction 0.2) and weak
> servos (kp 0.6). A force stands if >= 8 of 10 episodes stand.

In `project.py`: `SEEDS = (0, 1, 2)`, `MARGIN = 20.0`, `STAND_FRACTION = 0.8`,
`CHECK_WORLDS = ("nominal", "heavy (+15 kg)", "ice (friction 0.2)", "weak servos (kp 0.6)")`.
That is 3 seeds x 4 worlds = 12 comparisons, and all 12 must hold.

Why the rule looks like this:

- **20 N** is one step of the force grid (0, 60, 80, ..., 140 N), the smallest
  difference the grid can show. The course judges by margins of at least this size.
- **8 of 10 episodes** forgives one or two unlucky push moments, while a 6-of-10 rule
  would count near coin flips as "stands".
- **We compare thresholds, not the time of a fall.** A fall is chaotic: a tiny change
  moves where and when the robot lands, and different machines give different seconds.
  Which force first knocks the robot over carries across machines.
- **+25 kg is not in the rule**, because the prediction says there is no gap there. Its
  thresholds are still printed in §4.

**What the script printed** (`logs/evaluate.log`: the 12 comparison lines and the last
line, copied as printed):

```text
seed 0  nominal                PPO random_s0 80 N   PPO nominal_s0 60 N   ok
seed 0  heavy (+15 kg)         PPO random_s0 80 N   PPO nominal_s0 100 N   NOT
seed 0  ice (friction 0.2)     PPO random_s0 100 N   PPO nominal_s0 80 N   ok
seed 0  weak servos (kp 0.6)   PPO random_s0 80 N   PPO nominal_s0 60 N   ok

seed 1  nominal                PPO random_s1 80 N   PPO nominal_s1 60 N   ok
seed 1  heavy (+15 kg)         PPO random_s1 100 N   PPO nominal_s1 80 N   ok
seed 1  ice (friction 0.2)     PPO random_s1 80 N   PPO nominal_s1 80 N   NOT
seed 1  weak servos (kp 0.6)   PPO random_s1 80 N   PPO nominal_s1 60 N   ok

seed 2  nominal                PPO random_s2 60 N   PPO nominal_s2 80 N   NOT
seed 2  heavy (+15 kg)         PPO random_s2 80 N   PPO nominal_s2 100 N   NOT
seed 2  ice (friction 0.2)     PPO random_s2 80 N   PPO nominal_s2 100 N   NOT
seed 2  weak servos (kp 0.6)   PPO random_s2 0 N   PPO nominal_s2 60 N   NOT

CHECK FAIL  (rule: for every seed in [0, 1, 2], PPO random_sK's threshold >= PPO nominal_sK's + 20 N in nominal, heavy (+15 kg), ice (friction 0.2), weak servos (kp 0.6); a force stands if >= 80% of 10 episodes stand)
```

**Verdict: FAIL. 6 of the 12 comparisons hold.**

- **Seed 2 fails in all four worlds.** `random_s2` is 20 N below `nominal_s2` in the
  nominal world, with +15 kg and on ice (60 against 80 N, 80 against 100 N, 80 against
  100 N). With weak servos it has 0 N against 60 N.
- **Seed 0 fails with +15 kg** (80 against 100 N).
- **Seed 1 ties on ice** (80 = 80 N).
- **The six that hold** hold by exactly one grid step, +20 N, and none by more.

**The parts of the prediction outside the rule**, checked against the same table (§4.1,
§4.2):

- *"The largest gap, about 40 N, with +15 kg."* **Wrong.** The three gaps are -20, +20
  and -20 N. Pooled over the seeds, at 100 N nominal stands 24/30 and random 13/30.
- *"With +25 kg the gap is below 20 N, because both fall at low forces."* **Half right.**
  - Seed 2 shows no gap (80 = 80 N).
  - From 80 N up, both policies are weak (pooled at 80 N: random 15/30, nominal 10/30).
  - But `nominal_s0` and `nominal_s1` fall with no push at all (0/10, no threshold),
    while `random_s0` and `random_s1` hold 60 N. That is the clearest difference in the
    whole table, and it is in the world where we predicted none.

We made the prediction from week 9's single pair. Re-measured here, that pair still shows
+20 N in the nominal world and +40 N with +15 kg (§4.4). With three retrained seeds per
policy, though, a threshold moves by 20 N from one seed to the next (§4.3), and 20 N is
exactly the gap we predicted. The FAIL stands as a FAIL. Section 6 tests whether the
torso mass explains it: it does not.

## 6. Why

**The hypothesis.** The policy sees 42 numbers and never the torso mass, the friction or
the servo gain (`privileged=False`). So PPO random cannot tell which body it has: it
learned one "blind" response that has to work for the whole training range (mass
-5..+10 kg), while PPO nominal is fitted to one body. Two things should follow, and a run
can check both:

- **(a)** the gap random_sK - nominal_sK grows as the torso gets heavier, in every seed;
- **(b)** in heavy worlds `mass_sK` (the policy that randomised only the mass) is close to
  `random_sK` or better, while `friction_sK` and `kp_sK`, which never felt a different
  mass, are not.

**The run that tested it.** `why_mass.py` is a separate file (`project.py` stays frozen
with the prediction) and imports its `run_episode()` and `threshold()` unchanged. Six
worlds that differ in one thing, the torso mass: +0, +5, +10, +15, +20 and +25 kg
(friction 1.0, kp 1.0). The same 18 policies, the same sideways pushes of 0, 60, ..., 140 N
and 10 episodes per cell: 6 x 18 x 6 x 10 = **6,480 episodes in 276 s** on 6 processes
(`logs/why_mass_run.log`), written to `results_mass.csv`. The tables below are printed
from that csv by `why_mass.py --from-csv` (`logs/why_mass.log`). The run agrees with
`results.csv`: in the three worlds the two files share (nominal = +0 kg, heavy +15 kg,
heavy +25 kg) all 3 x 1,080 episodes have the same outcome, stood or fell.

*A correction.* The first printout of the table by policy family (b) averaged only the
seeds that have a threshold and silently dropped the seeds that fall with no push (the
"-" cells). At +25 kg it showed nominal at 80 N, but that was `nominal_s2` alone;
`nominal_s0` and `nominal_s1` have no threshold. Table (b) now lists every seed, and
`logs/why_mass_run.log` keeps the first printout as it was.

**(a) The gap random_sK - nominal_sK** (N; n/a = nominal has no threshold):

| torso mass | seed 0 | seed 1 | seed 2 |
| --- | --- | --- | --- |
| +0 kg | +20 | +20 | -20 |
| +5 kg | +20 | +20 | -20 |
| +10 kg | +20 | +20 | -20 |
| +15 kg | -20 | +20 | -20 |
| +20 kg | n/a | +20 | -20 |
| +25 kg | n/a | n/a | +0 |

**(b) The threshold of each seed (s0/s1/s2), N** ("-" = falls even with no push):

| torso mass | nominal | random | mass | friction | kp |
| --- | --- | --- | --- | --- | --- |
| +0 kg | 60/60/80 | 80/80/60 | 80/80/80 | 80/80/80 | 80/80/80 |
| +5 kg | 80/80/80 | 100/100/60 | 100/100/80 | 100/100/80 | 80/80/100 |
| +10 kg | 80/80/100 | 100/100/80 | 100/100/80 | 100/100/0 | 100/80/100 |
| +15 kg | 100/80/100 | 80/100/80 | 120/100/100 | 100/100/- | 100/60/100 |
| +20 kg | -/60/100 | 80/80/80 | 120/100/100 | 80/100/- | 80/0/80 |
| +25 kg | -/-/80 | 60/60/80 | -/60/80 | 60/0/- | -/-/0 |

**(c) The counts behind the "-"**: episodes that stand with no push, out of 30 (10 episodes
x 3 seeds pooled):

| torso mass | nominal | random | mass | friction | kp |
| --- | --- | --- | --- | --- | --- |
| +15 kg | 28 | 30 | 30 | 25 | 30 |
| +20 kg | 20 | 30 | 30 | 20 | 30 |
| +25 kg | 10 | 30 | 26 | 20 | 14 |

**Verdict on (a): not confirmed.** The gap does not grow with mass in any seed. Every
number in the table is -20, 0 or +20 N, one grid step, and the sign belongs to the seed:
seed 0 and seed 1 give +20 N and seed 2 gives -20 N at +0, +5 and +10 kg, and with +15 kg
seed 0 turns to -20 N. No cell is above +20 N. What does grow with mass is something the
gap cannot show: the nominal policies stop standing at all. Without a push, pooled over the
seeds, nominal stands 28/30 with +15 kg, 20/30 with +20 kg and 10/30 with +25 kg, while
random stands 30/30 in all three. This is two seeds out of three, not all: `nominal_s0`
falls in every unpushed episode with +20 kg, `nominal_s0` and `nominal_s1` with +25 kg,
and `nominal_s2` stands up to 80 N even with +25 kg. So the claim that nominal is fitted to
one mass holds from +20 kg up and for two seeds; up to +15 kg nominal handles the extra
weight about as well as random does (thresholds 100/80/100 against 80/100/80 N).

**Verdict on (b): partly.** `mass_sK` is at or above `random_sK` in all three seeds with
+15 kg (120/100/100 against 80/100/80 N) and with +20 kg (120/100/100 against 80/80/80 N);
with +25 kg it is not (`mass_s0` has no threshold, `mass_s1` and `mass_s2` tie random at
60 and 80 N). `friction_sK` and `kp_sK` are *not* far from random with +15 kg (at 100 N in
two seeds each); they come apart from +20 kg up and with +25 kg: unpushed, pooled,
random stands 30/30, mass 26/30, friction 20/30, kp 14/30, nominal 10/30. So the
randomisation that matters for a heavy body is the mass range, as predicted. The
prediction that `kp` and `friction` are far from random is true only from +20 kg.
One more thing the table shows: with +15 and +20 kg `mass_sK` is 20-40 N above
`random_sK` in five of six seed-and-mass cells (the exception is seed 1 with +15 kg:
100 = 100). A guess for why, **labelled a hypothesis, no run tested it**: `random` also
has to fit the friction and servo ranges with the same blind response, and that costs it
some strength with a heavy torso.

**Ice and weak servos** (from `results.csv`, thresholds s0/s1/s2, N):

| test world | nominal | random | friction | kp | mass |
| --- | --- | --- | --- | --- | --- |
| ice (friction 0.2) | 80/80/100 | 100/80/80 | 120/100/100 | 100/80/100 | 120/80/80 |
| weak servos (kp 0.6) | 60/60/60 | 80/80/0 | 80/60/80 | 60/60/60 | 80/80/60 |

On ice `friction_sK` is at or above `nominal_sK` in every seed (+40, +20, 0 N). With
weak servos the `kp` policies are exactly as strong as nominal (60/60/60 N, gap 0 in all
seeds): randomising the servo gain bought nothing against weaker servos, while
`friction_sK` (+20, 0, +20 N) and `mass_sK` (+20, +20, 0 N) did better than it. We have
not run anything that explains why; that is a hypothesis too.

**What this means for the FAIL (§5).** Mass does not explain it: at no mass does
random_sK reach +20 N over nominal_sK in all three seeds. The same training world with a
different seed moves a threshold by 20 N (§4.3), and the sign of the gap in this sweep
follows the seed, not the mass. What the sweep adds is one thing we can state with counts:
domain randomisation, and above all its mass range, keeps the robot standing when the
torso is much heavier than the nominal one. The limits: three seeds, 10 episodes per cell,
a 20 N grid, and one pushing direction.

## 7. What we would run next

The CHECK failed, and §4.3 and §6 show why three seeds could not settle it: a threshold
moves by 20 N from one training seed to the next, and in the mass sweep the sign of the
gap follows the seed, not the torso mass. That a smaller real gap hides under this noise
is a hypothesis, and the first experiment tests it. The second follows the clearest
result of §6: the mass range is what keeps a heavy robot standing.

1. **Ten seeds and a 10 N grid, the same twin.**
   - *The run.* Train `nominal` and `random` with seven more seeds, 3-9, and change
     nothing else. That is 14 policies, about 75 min on the team Mac at 5.1-5.5 min
     each. Test all ten pairs with forces from 60 to 140 N in 10 N steps, 10 episodes
     per cell.
   - *Prediction.* The median gap random_sK - nominal_sK over the ten seeds is 0 N
     (within ±10 N) in the nominal world and on ice, and at most 0 N with +15 kg. With
     weak servos (kp 0.6) the gap is at least +20 N in at least 7 of the 10 seeds.
   - *Reason.* Today's pooled counts are within 4 of 30 episodes at every force in the
     nominal world and on ice. With +15 kg nominal is ahead (24/30 against 13/30 at
     100 N), and in §6's sweep every gap is -20, 0 or +20 N. With weak servos random
     is ahead at 80 N, 20/30 against 1/30, but one random seed of three (`random_s2`)
     already falls at 60 N.
2. **Widen the mass range to +25 kg, in `random` and in `mass`.**
   - *The run.* Train `random` and `mass` again with the torso mass drawn from
     -5..+25 kg instead of -5..+10 kg, and change nothing else (`random` keeps its
     friction and kp ranges; 3 M steps; seeds 0-2). That is 6 policies, about half an
     hour on the team Mac. Test them on §6's mass sweep (+0 to +25 kg) and in the five
     test worlds.
   - *Prediction.* With +25 kg the new `random` is at least 20 N above today's
     `random_sK` in every seed (today 60, 60 and 80 N), and in the nominal world it is
     at most 20 N lower (today 80, 80 and 60 N). With +20 and +25 kg the new `mass` is
     at or above the new `random` in every seed.
   - *Reason.* A mass range that ends at +10 kg carried `mass_sK` past its edge, to
     120/100/100 N with +20 kg, but not to +25 kg (-/60/80 N, §6). A range that reaches
     +25 kg should move that edge. The second half tests §6's hypothesis that `random`
     pays for its friction and servo ranges when the torso is heavy: today `mass_sK` is
     at or above `random_sK` in every seed with +15 and +20 kg.

## Appendix: reproduce

All commands run from the repository root, branch `fantastico`, after
`uv sync --extra rl` (Python 3.12; `uv.lock` pins mujoco 3.12.0, torch 2.14.0,
stable-baselines3 2.9.0, gymnasium 1.3.0). On Windows use `.venv\Scripts\python.exe`.

| step | command | time, machine |
| --- | --- | --- |
| train the 15 policies (5 worlds x seeds 0-2) | `caffeinate -i .venv/bin/python weeks/projects/teams/Fantastico/run_all.py --train-only --seeds 0 1 2` | 5.1-5.5 min per policy, 78.9 min in all (`checkpoints/*.csv`); team Mac, 12 cores, 24 GB, 8 environments (`logs/train_*.log`), 2026-12-04 |
| **regenerate `results.csv`**, the table and `CHECK` | `.venv/bin/python weeks/projects/teams/Fantastico/run_all.py --eval-only` | 5,400 episodes in 296 s (6.6 min with setup); Windows 11, i5-13420H, 8 cores / 12 threads, 16 GB, 3 processes (`logs/evaluate.log`), 2026-12-04 |
| pushes from behind | `.venv/bin/python weeks/projects/teams/Fantastico/project.py --no-viewer --direction 0 --out weeks/projects/teams/Fantastico/results_back.csv` | 5,400 episodes in 208 s, same machine, 4 processes (`logs/evaluate_back.log`), 2026-12-04 |
| pushes in a random direction | `.venv/bin/python weeks/projects/teams/Fantastico/project.py --no-viewer --any-direction --out weeks/projects/teams/Fantastico/results_any.csv` | 5,400 episodes in 212 s, same machine, 4 processes (`logs/evaluate_any.log`), 2026-12-04 |
| §4's tables and figures | `.venv/bin/python weeks/projects/teams/Fantastico/plot.py` (add `--csv results_back.csv --png thresholds_back.png`, or `_any`, for the extra tests) | a few seconds; reads the csv only (`logs/plot*.log`) |
| why: the mass sweep | `.venv/bin/python weeks/projects/teams/Fantastico/why_mass.py` (then `... why_mass.py --from-csv weeks/projects/teams/Fantastico/results_mass.csv` reprints the tables without simulating) | 6,480 episodes in 276 s, 6 processes (`logs/why_mass_run.log`); D's laptop, Windows 11; tables in `logs/why_mass.log` |
| the demo (replay only, `results.csv` untouched) | `.venv/bin/mjpython weeks/projects/teams/Fantastico/project.py --replay "PPO random_s0" --world "weak servos (kp 0.6)" --force 80`, then the same with `"PPO nominal_s0"` | world and force picked from `results.csv` (random_s0 stands 10/10 at 80 N, nominal_s0 1/10; both 10/10 at 60 N); recorded by B on the team Mac |

The trained policies are committed (`checkpoints/push_{world}_s{seed}.zip`, ~575 kB each),
so the evaluation needs no training. Falls are chaotic: another machine can move a
threshold that sits on a grid step, so compare margins, not the third decimal.

## Sources and AI

- **Course code we started from:** the project template
  `weeks/projects/templates/project_template.py`; week 9's lab
  `weeks/09-scale-and-robustness/lab.py` (`WORLDS`, `PUSHES`) and its checkpoints
  `push_nominal.zip`, `push_random.zip` (kept as a reference); the old training script
  (`git show 7e79ce0:weeks/12-robustness/robust.py`); the course package `soc4180`
  (`soc4180.envs.G1PushEnv`). Course code is used as the course allows.
- **Outside software, as locked in `uv.lock`:** MuJoCo (Apache-2.0); the Unitree G1
  model from MuJoCo Menagerie (BSD-3-Clause); stable-baselines3 (MIT); PyTorch
  (BSD-3-Clause); Gymnasium (MIT); NumPy (BSD-3-Clause); Matplotlib 3.11.1, used by
  `plot.py` and `plot_training.py` and installed with `mediapy` (the Matplotlib licence,
  BSD-compatible, based on the PSF licence); psutil (BSD-3-Clause), used by
  `light_vec.py` and `run_all.py` only if it is installed.
- **AI assistance:** code and text were written with the help of Claude (AI assistant,
  Anthropic). Each member can explain every line of their own part, and every number in
  this report comes from our own `results*.csv`, `logs/` and `checkpoints/*.csv`.
- **Who did what:** A, Arman: the question, the prediction, the CHECK, §1, §5, §7, the
  assembly of the report. B, Shoxrux: training of the 15 policies, §2-3, the
  presentation. C, Muhammad: the evaluation, §4. D, Arjin: `why_mass.py`, §6, the demo.
