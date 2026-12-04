# P12. Words to actions: when should the agent refuse?

**Team Entropy:** Nigmanxodjayev Turgunpulat (team leader), Axmedov Jasurbek, Sayfillayev Sardorbek, Yorqulov Abdulvoris.

Catalogue entry **P12**. The Unitree G1 in MuJoCo is told things like *"look at the scarlet
ball, then raise the hand on that side"*. We extend the course's verifying agent with a new word
and a new skill, measure when it should refuse, and then let it **learn** when to refuse with
reinforcement learning (PPO): first what to report, then when to stop looking. Every count has an
exact confidence interval, and the learned refusal is checked against the theory (Chow's rule).

## What is where

```text
project/
├── P12_presentation.pptx      the presentation: 16 slides, speaker notes, the demo video in slide 5
└── p12-words-to-actions/
    ├── README.md              this file
    ├── proposal.md            the question and dated predictions, written before the runs
    ├── report.md              the report (Part 1: 1-6; Part 2, RL: 7; Part 3, sequential RL: 8; statistics: 9)
    ├── presentation.md        the talk script: minute by minute, and the questions to expect
    ├── results.csv            Part 1's dated run: one row per scene and agent (where the course expects it)
    │
    ├── project.py             Part 1: three agents x seven conditions x 20 scenes, the CHECK
    ├── rl.py                  Part 2: the refusal MDP, PPO (24 policies), the baseline, evaluation, live check
    ├── stop.py                Part 3: when to stop looking, decided every 0.1 s; PPO with a curriculum, the oracle
    ├── analysis.py            exact intervals, calibration, Chow's rule, risk-coverage (no simulation)
    ├── why.py                 the measurements behind Part 1's explanations
    ├── demo.py                the captioned demo: live window, interactive mode, the video
    ├── plot.py, rl_plot.py    the figures
    ├── make_slides.py         builds ../P12_presentation.pptx
    ├── reproduce.py           everything in one command, one summary of every CHECK
    ├── test_p12.py            the tests: python -m unittest test_p12
    │
    ├── results/               WHAT WE MEASURED (every other number the report quotes) and the figures
    │   ├── confidence_sweep.csv, run_log.txt, why*.csv        Part 1
    │   ├── rl_results.csv, rl_training.csv, rl_log.txt, rl_live*   Part 2, version 2
    │   ├── fresh/             Part 1 on 100 fresh scenes (401-500), code frozen (report 2c)
    │   ├── reruns/            Part 1 re-run on the presenting laptop: MuJoCo 4.0.1 and the course environment
    │   ├── rl_v1/             Part 2, version 1 (under-trained) and its diagnosis (report 7.2)
    │   ├── stop_results.csv, stop_training.csv, stop_log.txt, stop_live_log.txt   Part 3, version 2
    │   ├── stop_v1/           Part 3, version 1 ("refuse on the first picture", report 8.2)
    │   ├── analysis_*         the statistics (report 9)
    │   ├── v1/                Part 1, version 1, before the three fixes (report 2b)
    │   └── figures/
    └── data/                  WHAT THE SCRIPTS NEED: HeatNet (heatnet.pt), the RL caches and trained
                               policies (models/ Part 2, models_stop/ Part 3; version 1's as *_v1), the
                               scene caches, the demo video.
                               Plain re-runs land here, never over results.csv or results/
```

## The answer, in one paragraph

**Part 1.** Over the 140 scenes of the dated run the verifying agent said "done" wrongly **0** times;
the twin, the same agent without its check, **44** times, and with the ball behind the robot it raised
a hand **20 times out of 20**; trusting the network's confidence, 12 times. On **700 fresh scenes**
(code frozen, course environment): **1, 208 and 73**, and **0, 100 and 36** hands for a missing ball.
The verifier's errors are mostly false *refusals*, the safe kind, in dim light. `CHECK PASS` on all
four runs. **Part 2 (RL).** Our first PPO version **failed**: it stopped at "always refuse", which an
outside review caught by comparing it with a simple threshold; we kept it, diagnosed it, and fixed it
(confidence on a stretched scale, longer training). With pixel evidence, PPO now matches the verifier
at every price lambda (19/20 and 0 false "done"; **99/100 and 0 on fresh scenes**). With confidence
only, safety has a price: the best threshold at lambda 10 makes no false "done" but keeps only **45 of
100** real balls. PPO still stalls at the highest prices (13 of 24 policies match the threshold), and it
learned to trust near-certain confidence, a blind spot of its training data. The refusal rule is
**refuse when P(correct) < lambda / (1 + lambda)**; a second sense is what makes P(correct) knowable.
**Part 3 (sequential RL).** Deciding every 0.1 s instead of after a fixed 2 s turn, PPO with pixel evidence
decides in **0.29 s instead of 2 s**, 98/100 correct and 0 false "done" on fresh scenes, earning **87 % of an
oracle's reward** (the fixed schedule: 20 %). Its first version failed (21 of 24 policies learned "refuse on the
first picture"); a curriculum over lambda fixed it (24/24 beat the best simple rule; live MuJoCo agrees 40/40).
**Theory.** The network's confidence is not a probability (calibration error 0.19); with a calibrated P(correct),
Chow's optimal reject rule (1970) gives exactly what PPO learned with evidence. "0 of 100" means at most 3.6 %
(95 % CI); verifier against twin, p = 2e-59. Of fifteen dated predictions, **10 held, 4 failed, 1 is unclear**.

## Requirements checklist

**The course's project rules**

| rule | where it is met |
| --- | --- |
| Use RL | Part 2: Stable-Baselines3 PPO (as in week 8) learns DONE / REFUSE / LOOK from reward; 24 policies against a simple-rule baseline ([`rl.py`](rl.py), report 7). Part 3: a 31-step optimal-stopping MDP, the G1 deciding every 0.1 s of its turn; 24 policies with a lambda curriculum, against the best sequential rule and an oracle ([`stop.py`](stop.py), report 8). PPO decides what the G1 reports and when, not its motors (report 10) |
| Use the G1 | the Unitree G1 in MuJoCo (`soc4180.agent.Body`): it turns its waist and raises an arm; every result is a G1 scene |
| Python | every script; `python reproduce.py` runs all of it |
| Coding for all | the code is split into parts that one member each can own and explain: see *Who coded what* below |
| No overlap in topic | catalogue entry P12 only: words to actions, refusal; no walking, no other entry's task |
| 10-minute presentation + demo | [`../P12_presentation.pptx`](../P12_presentation.pptx) (16 slides, speaker notes), [`presentation.md`](presentation.md) (minute by minute), live demo `python demo.py --interactive`, recorded fallback: the video inside slide 5 |

**The P12 topic**

| the topic asks | what we did | where |
| --- | --- | --- |
| Extend the verifying agent with a **new word** | "scarlet" taught as a synonym of red (`SYNONYMS`); "crimson" deliberately not | `project.py` section 2; `new_word`, `unknown_word` |
| ... or a **new skill** | "raise the hand on that side" (`raise_side`): acts on what the look found | `project.py` section 5 |
| **Measure when it should refuse** | 7 conditions x 20 scenes x 3 agents, then 100 fresh scenes; the refusal rule p < lambda / (1 + lambda), learned by PPO and by a threshold | `results.csv`, `results/fresh/`, `results/rl_results.csv` |
| Start from `lab.py` (`colour_of`, `obey`, `--say`) and `soc4180.agent` (`Body`, `raise_arm`, `parse`, `run`) | the scene is `lab.py`'s; `Body`, `parse`, `raise_arm`, `Eyes` are used as they are; `obey`'s plan-then-skills loop is `run_scene` (stop at the first failing step, as `run` does); `colour_of`'s RGB test was **replaced** by a hue test after we measured it misreading shaded balls (report section 2b); `--say` in `project.py`, `rl.py` and `demo.py` | `project.py` sections 3-6 |
| **Twin**: the agent without its verification step | `twin`: one change, the check removed; same scenes and the same movement | `project.py` `look()` |
| **Stretch**: a two-step instruction | "look at the red ball, then raise the hand on that side": `two_step`, `two_step_absent` | report section 4 |
| **Trap**: trusting the network's confidence; measure refusals on scenes without the ball | the `confidence` agent, the threshold sweep, and the confidence-only PPO agent and threshold: safe only by refusing 55 % of real balls | `results/confidence_sweep.csv`, report sections 4, 6, 7 |

## How the code is built

```text
project.py   Part 1. The scene, language (SYNONYMS, make_plan), the skills (turn, look, raise_side),
             the colour check (hue_counts, colour_at), lights(), run_scene(), play(). Everything
             else imports this: one scene runner, one colour check, one way to dim the lights.
stop.py      Part 3. The same scenes observed every 0.1 s (build) -> StopEnv -> PPO with a lambda curriculum
             (train_chain) -> the schedule, the best sequential rule and the oracle (evaluate) -> live().
analysis.py  Clopper-Pearson intervals, Fisher's test, calibration (ECE), Chow's rule, risk-coverage.
rl.py        Part 2. sense() -> observation() -> the gymnasium env (make_env) -> PPO (train) ->
             evaluate() on test seeds -> live() in MuJoCo. Its agent plugs into project.run_scene
             through look_fn, so it is scored exactly like Part 1's agents.
demo.py      Recorder (runs a scene, annotates every frame) -> captions() -> the viewer or the video.
why.py       the explanations (H1: RGB vs hue on the same pictures; H2: confidence before the turn).
plot.py, rl_plot.py      figures from the CSVs only: no simulation.
reproduce.py runs every script as a reader would, and summarises every CHECK.
test_p12.py  python -m unittest test_p12
```

Rules we kept: the robot only senses its camera and its waist angle (the simulator's truth is used
for scoring only); every number in the report comes from a CSV a script wrote; the first machine's
`results.csv` and `results/` are never overwritten by a re-run; every predicted number was written
down, dated, before the run that measured it.

## Who coded what (coding for all)

Fill in before the talk, one row per member. Each member
should be able to explain their part's code and run it.

| part | files and functions | member |
| --- | --- | --- |
| Part 1: the new word and skill, the turn, the hue check, the agents and the CHECK | `project.py`, `why.py` | [name] |
| Part 2: what to report, the MDP, PPO, the baselines, evaluation, the live check | `rl.py`, `rl_plot.py` | [name] |
| Part 3 and the statistics: when to stop looking, the curriculum, Chow's rule, the intervals | `stop.py`, `analysis.py` | [name] |
| The demo, figures, slides, tests | `demo.py`, `plot.py`, `make_slides.py`, `test_p12.py`, `reproduce.py` | [name] |

## Run it

Open a terminal in this folder (`p12-words-to-actions`). The simulation needs the course's
environment (`soc4180`, MuJoCo 3.12, torch, stable-baselines3: `uv sync --extra rl` in the course
repository). Inside the course repository, put `uv run --extra rl` in front of each command below;
elsewhere, use that environment's Python (`<course repo>\.venv\Scripts\python.exe`) in place of
`python`. Every number made for version 2 of Part 2 was run that way, in the course environment.

**The demo for the talk**: four captioned clips, live in a window (the verifier refuses,
the twin raises a hand for a missing ball, the verifier raises the correct hand, the PPO agent
refuses). It draws the network's gaze ray, a halo on the named ball and the robot's own 64 x 64
view. Space pauses, `n` skips to the next clip, `q` or Esc quits. The window shows exactly the
frames of the demo video in slide 5 (`data/demo.mp4`); `--mujoco` uses MuJoCo's own viewer instead (orbit with the mouse):

```powershell
python demo.py
```

**Interactive**: type any instruction at the `say>` prompt in the terminal and the robot acts it
out in the window, captioned. Commands: `:agent verify|twin|confidence|rl`, `:hide`, `:show`,
`:light 0.3`, `:seed 7`, `:again`, `:quit`. Good ones to try in front of an audience: `look at
the scarlet ball` (the new word), `look at the crimson ball` (refused), then `:hide` and
`:agent twin`:

```powershell
python demo.py --interactive
```

One instruction, looping (any agent, ball hidden or not, any light):

```powershell
python demo.py --say "look at the green ball" --agent confidence --hide
```

Check everything in one command (tests, both experiments, figures, video, slides, one summary). The
simulation steps run in the course environment; this one command is the exception to the rule above,
because the slides need python-pptx, which the course environment does not have, so start it with a
Python that has python-pptx and pass the course environment's Python:

```powershell
python reproduce.py --sim-python <course repo>\.venv\Scripts\python.exe
```

```powershell
python -m unittest test_p12
```

The same as a video, `data/demo.mp4` (already made; it is inside slide 5). After re-making it, rebuild
the PowerPoint so slide 5 carries the new one:

```powershell
python demo.py --video
```

```powershell
python make_slides.py
```

The plain replays from each part's own script:

```powershell
python project.py --demo-only
```

```powershell
python rl.py --demo
```

Any instruction:

```powershell
python project.py --say "look at the scarlet ball, then raise the hand on that side"
```

```powershell
python rl.py --say "look at the crimson ball"
```

Part 3, one instruction decided tick by tick, and the statistics:

```powershell
python stop.py --say "look at the scarlet ball" --seed 3
```

```powershell
python analysis.py
```

The full experiments (Part 1 about 2 minutes; Part 3 `python stop.py` about 15 minutes; a re-run writes to `data/`, so `results/` is kept as
the report quotes it. Part 2 about 15 minutes):

```powershell
python project.py --no-viewer
```

```powershell
python rl.py
```

The figures:

```powershell
python plot.py; python rl_plot.py
```
