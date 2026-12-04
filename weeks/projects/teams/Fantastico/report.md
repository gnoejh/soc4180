# P8 report: learned push recovery, which randomisation helps

**Team:** Fantastico · **Members:** Arman Mannapov (A), Maxkamov Shoxrux (B), Muhammad (C),
<name of D> · **Catalogue entry:** P8 · **Proposal and prediction:** 2026-12-04

> **Для команды (удалить перед сдачей).** Кто пишет что, по `ROLES.md`: A — §1, §5, §7,
> Appendix, «Sources and AI», сборка; B — §2-3; C — §4; D — §6. Каждый пишет только под
> своим заголовком, перед push делает `git pull --rebase`. Каждое число берётся из
> `results*.csv`; падения сравниваются по порогам и счётчикам, а не по секундам.
> **Осталось A после оценки C:** вставить строки CHECK в §5, проверить каждое число отчёта
> по csv, убрать строки «(пишет …)» и этот блок.

## 1. The question and the prediction

*(пишет A)* Copied exactly as dated in `proposal.md` (2026-12-04). The question did not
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

*(пишет B)* The robot and the scene (`G1PushEnv`: the crouched G1, the push on the torso);
what the policy sees (42 numbers, `privileged=False`) and what it does **not** see (mass,
friction, kp, the push); the network and PPO settings; the five training worlds with their
ranges; 3 seeds; 3 M steps; the training time on the team Mac (`logs/train_*.log`); where
the code came from. Figure: `training.png` (`plot_training.py`).

## 3. The twin

*(пишет B)* What exactly differs between `PPO random_sK` and `PPO nominal_sK` (only the
worlds the training episodes drew from) and why that one change answers the question.

## 4. The results

*(пишет C — Muhammad)*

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

### 4.7 For §5: the CHECK lines as printed (`logs/evaluate.log`)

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

**In one sentence:** the CHECK fails, 6 of 12; retrained with three seeds, domain
randomisation gives no consistent 20 N gain against a sideways shove in the nominal,
+15 kg, ice or weak-servo worlds, and its one clear benefit is that it still stands
with +25 kg, where two of three nominal policies fall without being pushed.

## 5. The check

*(пишет A)* **The rule, as committed before any evaluation** (commit `cb02008`,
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

**What the script printed** (`logs/evaluate.log`, the comparison lines and the last line):

```text
<вставить из logs/evaluate.log: 12 строк "seed K  <world> ... ok/NOT" и последнюю строку "CHECK PASS/FAIL (rule: ...)">
```

**Verdict:** <PASS / FAIL>. <Одна-две фразы: какие сравнения не выполнились (seed, мир,
пороги из таблицы C). FAIL пишем как FAIL; объяснение — в §6 у D, с прогоном, который его
проверил.>

## 6. Why

*(пишет D)* The hypothesis (the policy cannot see mass, so random learned one "blind"
response; nominal is fitted to one mass), the run that tested it (`why_mass.py`:
torso mass 0, +5, ..., +25 kg -> `results_mass.csv`, `logs/why_mass.log`), and the
result: does the gap random_sK - nominal_sK grow with mass in every seed; in the heavy
worlds is `mass_sK` close to `random_sK` while `friction_sK` and `kp_sK` are not. Without
a run behind it, a claim is labelled a hypothesis.

## 7. What we would run next

*(пишет A; проверить после результатов C, что эти шаги всё ещё логичны)*

1. **Widen the mass range to the test world.** Train `random` again with the torso mass
   drawn from -5..+25 kg instead of -5..+10 kg (friction and kp ranges, 3 M steps and
   seeds 0-2 unchanged), and test it on the same grid against today's `random_sK`.
   *Prediction:* with +25 kg its threshold is at least 20 N higher in every seed, and in
   the nominal world it is at most 20 N lower. *Reason:* a range that contains the test
   world covers the case that is now beyond the edge, and a wider range asks one blind
   response to cover more bodies, which can cost a little in the middle.
2. **Let the policy infer the world it is in.** Give the random policy its last 5
   observations instead of one (5 x 42 numbers; the same training otherwise). *Prediction:*
   at least 20 N more than today's `random_sK` with +15 kg and on ice, in every seed, and
   no change in the nominal world. *Reason:* one frame cannot show mass or friction, but
   a few frames show how the body answers its own action: a heavier torso accelerates
   less, and a sliding foot moves where it should not. The policy could then adapt
   instead of using one response for every world.

## Appendix: reproduce

*(пишет A)* All commands run from the repository root, branch `fantastico`, after
`uv sync --extra rl` (Python 3.12; `uv.lock` pins mujoco 3.12.0, torch 2.14.0,
stable-baselines3 2.9.0, gymnasium 1.3.0). On Windows use `.venv\Scripts\python.exe`.

| step | command | time, machine |
| --- | --- | --- |
| train the 15 policies (5 worlds x seeds 0-2) | `caffeinate -i .venv/bin/python weeks/projects/teams/Fantastico/run_all.py --train-only --seeds 0 1 2` | 5.1-5.5 min per policy, 78.9 min in all (`checkpoints/*.csv`); team Mac, 12 cores, 24 GB, 8 environments (`logs/train_*.log`), 2026-12-04 |
| **regenerate `results.csv`**, the table and `CHECK` | `.venv/bin/python weeks/projects/teams/Fantastico/run_all.py --eval-only` | 5,400 episodes in 296 s (6.6 min with setup); Windows 11, i5-13420H, 8 cores / 12 threads, 16 GB, 3 processes (`logs/evaluate.log`), 2026-12-04 |
| pushes from behind | `.venv/bin/python weeks/projects/teams/Fantastico/project.py --no-viewer --direction 0 --out weeks/projects/teams/Fantastico/results_back.csv` | 5,400 episodes in 208 s, same machine (`logs/evaluate_back.log`), 2026-12-04 |
| pushes in a random direction | `.venv/bin/python weeks/projects/teams/Fantastico/project.py --no-viewer --any-direction --out weeks/projects/teams/Fantastico/results_any.csv` | 5,400 episodes in 212 s, same machine, 4 processes (`logs/evaluate_any.log`), 2026-12-04 |
| §4's tables and figures | `.venv/bin/python weeks/projects/teams/Fantastico/plot.py` (add `--csv results_back.csv --png thresholds_back.png`, or `_any`, for the extra tests) | a few seconds; reads the csv only (`logs/plot*.log`) |
| why: the mass sweep | `.venv/bin/python weeks/projects/teams/Fantastico/why_mass.py` | <D> |
| the demo (replay only, `results.csv` untouched) | `.venv/bin/mjpython weeks/projects/teams/Fantastico/project.py --replay "PPO random_s0" --world "<world>" --force <N>`, then the same with `"PPO nominal_s0"` | <D> |

The trained policies are committed (`checkpoints/push_<world>_s<seed>.zip`, ~575 kB each),
so the evaluation needs no training. Falls are chaotic: another machine can move a
threshold that sits on a grid step, so compare margins, not the third decimal.

## Sources and AI

*(пишет A)*

- **Course code we started from:** the project template
  `weeks/projects/templates/project_template.py`; week 9's lab
  `weeks/09-scale-and-robustness/lab.py` (`WORLDS`, `PUSHES`) and its checkpoints
  `push_nominal.zip`, `push_random.zip` (kept as a reference); the old training script
  (`git show 7e79ce0:weeks/12-robustness/robust.py`); the course package `soc4180`
  (`soc4180.envs.G1PushEnv`). Course code is used as the course allows.
- **Outside software, as locked in `uv.lock`:** MuJoCo (Apache-2.0); the Unitree G1
  model from MuJoCo Menagerie (BSD-3-Clause); stable-baselines3 (MIT); PyTorch
  (BSD-3-Clause); Gymnasium (MIT); NumPy (BSD-3-Clause).
- **AI assistance:** code and text were written with the help of Claude (AI assistant,
  Anthropic). Each member can explain every line of their own part, and every number in
  this report comes from our own `results*.csv`.
