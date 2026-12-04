# P8 report: learned push recovery, which randomisation helps

**Team:** Fantastico · **Members:** Arman Mannapov (A), Maxkamov Shoxrux (B), <name of C>,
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

*(пишет C)* The table of counts from `logs/evaluate.log`, with the number of runs behind
each cell (10 episodes x 3 training seeds); the table of thresholds; `thresholds.png`
(`plot.py`). The extra tests (from behind, `results_back.csv`; random direction,
`results_any.csv`) separately, with why they are not the main table. Give A the exact
`CHECK` lines for §5.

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
| **regenerate `results.csv`**, the table and `CHECK` | `.venv/bin/python weeks/projects/teams/Fantastico/run_all.py --eval-only` | <время и машина из `logs/evaluate.log`, C> |
| pushes from behind | `.venv/bin/python weeks/projects/teams/Fantastico/project.py --no-viewer --direction 0 --out weeks/projects/teams/Fantastico/results_back.csv` | <C> |
| pushes in a random direction | `.venv/bin/python weeks/projects/teams/Fantastico/project.py --no-viewer --any-direction --out weeks/projects/teams/Fantastico/results_any.csv` | <C> |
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
