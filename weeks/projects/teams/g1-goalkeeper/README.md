# G1 goalkeeper

Term project, catalogue entry P14 (our own proposal). A ball is shot at the goal and the
simulated G1 puts a palm in its way. Rules and grading: [the project README](../../README.md).

| file | what it is |
| --- | --- |
| [`project.py`](project.py) | the experiment: the shot, the keeper, its twin, the sweep, `results.csv`, the table, the `CHECK` line, the replay |
| [`proposal.md`](proposal.md) | the one-page proposal (draft; the prediction is still empty) |
| [`report.md`](report.md) | the report template, to fill in |
| [`checklist.md`](checklist.md) | what is checked before we present |
| `results.csv` | written by `project.py`; not there until someone runs it |

## Run it

```bash
uv run weeks/projects/teams/g1-goalkeeper/project.py --no-viewer        # the sweep, headless
uv run weeks/projects/teams/g1-goalkeeper/project.py --replay yours --speed 6 --aim 0.4 1.0
```

On a Mac the replay window needs `mjpython` instead of `python`; `--no-viewer` works anywhere.

## The set-up

- The G1 stands at the origin facing +x. The ball (radius 0.06 m, 0.4 kg) starts 3 m in
  front and is thrown to cross the **hand plane** (x = 0.30 m) at an aim point (y, z).
- **Conceded**: the ball gets behind the keeper (x < -0.25 m) inside the goal mouth
  (|y| < 0.75 m, z < 1.5 m) within 2.5 s. Anything else is **saved**.
- **yours**: is given the ball's position and velocity at the shot and must get a hand
  in its way (ours to write).
- **twin**: the same robot and the same shots; it stands still.

## What is written and what is not

`project.py` is a frame. Complete: the twin, the goal rule, `run_once`, the sweep, the
table, the `CHECK` line and the replay. **Empty, for us to write:** `throw` (the shot),
`crossing` (where the ball will cross the hand plane) and `yours` (the keeper). Until
they are written the script stops with `NotImplementedError` and names the function.

Nothing has been measured yet, so there is no baseline: the first sweep is ours.

## Questions we could ask (pick one in week 12)

1. **Reaction delay** (the draft in `proposal.md`): how long can the keeper wait before
   reaching and still beat the twin?
2. **Arm speed**: how short can `REACH_SECONDS` be before the keeper falls, and how long
   before it arrives too late?
3. **Noisy eyes**: the keeper reads the true ball state. How much noise on the measured
   velocity can it take?
4. **A wider goal**: the arms reach roughly 0.5-0.6 m to each side (estimated from
   the arm length, not measured). Does leaning or a side
   step before the reach save shots at y 0.6-0.7 m?

## Tasks for four people

Everyone works in this folder. Each person owns one part of `project.py`, so two people
rarely edit the same lines.

### Person 1: the shot and the goal (section 3 of `project.py`)

- Owns `throw`, `run_once`, the goal rule and the list of shots (`AIMS`, `SPEEDS`, `JITTER`).
- **Write `throw`** (it is empty): the projectile maths and the ball's `qpos`/`qvel`.
- Check the throw: print where an untouched ball really crosses the hand plane and
  compare with the aim (remove the robot's influence by aiming wide).
- Decide and justify the goal mouth and the 2.5 s window; add low shots (z 0.3-0.6 m)
  and say whether they are in or out of the experiment.
- Add the columns the report needs to `results.csv` (flight time, which hand, palm
  distance to the ball at the crossing).
- Deliverable: a shot table everyone trusts, and one paragraph "how a shot is made".

### Person 2: the keeper (section 2 of `project.py`)

- Owns `yours`, `crossing`, `REACH_SECONDS`, `DELAY`.
- **Write `crossing` and `yours`** (both are empty), simplest version first: predict the
  crossing point and reach it with the hand on that side.
- Read `reach` and `_reach_pose` in `src/soc4180/actions.py` and be able to explain the
  arm IK line by line in the presentation.
- After the first sweep, find out which shots are conceded and why (which aim points,
  how far the palm was from the ball), and whether a fast reach makes the keeper fall.
- Build whatever the chosen question needs: the delay, a faster or slower reach, noise on
  the ball state, or a lean before the reach.
- Deliverable: the keeper code, and a table of where on the goal it saves and where not.

### Person 3: the twin, the sweep and the check (section 4 of `project.py`)

- Owns `main`: the sweep, the table, the `CHECK` rule, the seeds.
- Make sure the twin differs from `yours` in exactly one thing, and stays that way when
  Person 2 changes the keeper.
- Add the sweep over the question's variable (for example `--delays 0 0.1 0.2 ...`) and
  run 3 seeds; report saves out of 18 per cell and the spread between seeds.
- Freeze the `CHECK` rule in a commit **before** the final runs (week 14), then do the
  final runs and commit `results.csv`.
- Deliverable: the final `results.csv`, the table, and the `CHECK` line.

### Person 4: the proposal, the report and the demo

- Owns `proposal.md`, `report.md`, `checklist.md` and the slides.
- Get the team to write and date the prediction **before** the first real sweep; hand in
  the proposal.
- Write the report from `results.csv` only: every number in it must be in that file.
- Prepare the demo: two replays that tell the story (a save and a goal with the same
  shot, `yours` and then `twin`), and test them on the laptop used for the talk.
- Run `checklist.md` before the presentation and collect the questions the instructor
  might ask; make sure each member can answer for their part.
- Deliverable: the proposal, the report, the slides, and a rehearsed demo.

### Together

| week | what | who |
| --- | --- | --- |
| 12 | choose the question, write the prediction; `throw`, `crossing`, `yours` written and a first small sweep runs | all; Person 4 hands in the proposal |
| 13 | the real experiment and a first sweep; check-in 1 (runs headless in class) | Persons 1, 2 build; Person 3 runs |
| 14 | 3 seeds, margins, the `CHECK` rule frozen and committed; check-in 2 | Person 3 leads; Person 2 explains the failures |
| 15 | final runs, report draft, demo rehearsal | Person 4 leads; all review |
| final slot | the presentation | all |
