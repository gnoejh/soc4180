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
uv run python weeks/projects/teams/g1-goalkeeper/train.py                 # train the imitation policy
uv run weeks/projects/teams/g1-goalkeeper/project.py --no-viewer        # the sweep, headless
uv run weeks/projects/teams/g1-goalkeeper/project.py --replay yours --speed 6 --aim 0.4 1.0
uv run weeks/projects/teams/g1-goalkeeper/project.py --replay trained --speed 6 --aim 0.4 1.0
```

Training needs PyTorch from the `rl` extra (`uv sync --extra rl`). On a Mac the replay
window needs `mjpython` instead of `python`; `--no-viewer` works anywhere.

## The set-up

- The G1 stands at the origin facing +x. The ball (radius 0.06 m, 0.4 kg) starts 3 m in
  front and is thrown to cross the **hand plane** (x = 0.30 m) at one of 36 aim points:
  six y positions from -0.5 to 0.5 m and six heights from 0.3 to 1.2 m. The low shots
  (0.3, 0.45 and 0.6 m) are in the experiment; they test coverage below the keeper's hands.
- **Conceded**: the ball centre crosses x = -0.25 m within 2.5 s, with |y| < 0.75 m and
  0 <= z < 1.5 m. This is an operational 1.5 m by 1.5 m goal opening, centred on the
  robot; the 2.5 s window is longer than the slowest unobstructed shot's 1.08 s flight
  to the line, so deflections have time to resolve. Anything else is **saved**.
- **yours**: is given the ball's position and velocity at the shot and reaches to intercept.
- **twin**: the same robot and the same shots; it stands still.

## What is written and what is not

`project.py` contains the analytical `yours` keeper, the `trained` keeper and the twin.
`train.py` learns arm joint targets from reachable IK demonstrations and saves the policy
in `policy.pt`. The trained keeper predicts an initial arm pose and refines it against
MuJoCo's current kinematics before moving. Person 1 has implemented `throw`, the goal
rule, and per-shot measurements (flight time, nearest hand, and palm distance at the
predicted crossing time). The sweep writes those fields to `results.csv`; no full results
file exists until the team records its prediction and runs the planned experiment.

No keeper-vs-twin baseline has been measured yet; the wide-shot check only validates the
free-flight trajectory.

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
- **Implemented:** `throw` solves the projectile velocity and writes the ball's
  free-joint `qpos`/`qvel`; it rejects invalid aims, speeds, or models without a ball.
- **Verified before the first sweep:** at 6 m/s, an untouched wide shot aimed at
  (y, z) = (2.0, 1.0) m crossed at the 50 Hz control-tick interpolation
  (0.300, 2.000, 0.996) m, within 5 mm of the requested point.
- **Decided:** the centre-based opening is 1.5 m wide by 1.5 m high and shots are watched
  for 2.5 s; low shots at z = 0.3, 0.45 and 0.6 m are included.
- **Implemented:** `results.csv` includes the free-flight time, nearest hand at the
  predicted crossing time, and that hand's distance from the ball at that time.
- Deliverable: a shot table everyone trusts, and one paragraph "how a shot is made".

### Person 2: the keeper (section 2 of `project.py`)

- Owns `yours`, `crossing`, `REACH_SECONDS`, `DELAY`.
- The basic `crossing` and `yours` functions are implemented; continue with the chosen
  experiment variable (delay, reach speed, state noise, or lean).
- The `trained` controller is a supervised imitation of the IK reach; regenerate its
  policy with `train.py` after changing the demonstrations or network.
- Read `reach` and `_reach_pose` in `src/soc4180/actions.py` and be able to explain the
  arm IK line by line in the presentation.
- After the first sweep, find out which shots are conceded and why (which aim points,
  how far the palm was from the ball), and whether a fast reach makes the keeper fall.
- Build whatever the chosen question needs: the delay, a faster or slower reach, noise on
  the ball state, or a lean before the reach.
- Deliverable: the keeper code, and a table of where on the goal it saves and where not.

### Person 3: the twin, the sweep and the check (section 4 of `project.py`, up to the CHECK line)

- Owns the experiment half of `main`: the sweep, the seeds, writing `results.csv`, the
  printed table and the `CHECK` rule.
- Make sure the twin differs from `yours` in exactly one thing, and stays that way when
  Person 2 changes the keeper.
- Add the sweep over the question's variable (for example `--delays 0 0.1 0.2 ...`) and
  run 3 seeds; report saves out of 36 per cell and the spread between seeds.
- Freeze the `CHECK` rule in a commit **before** the final runs (week 14), then do the
  final runs and commit `results.csv`.
- Deliverable: the final `results.csv`, the table, and the `CHECK` line.

### Person 4: the figures and the demo (a new `figures.py`, and the replay at the end of `main`)

- Owns `figures.py` (new, to write) and the replay block at the end of `main` (after the
  `CHECK` line). Reads `results.csv`; never runs the experiment itself, so Person 3 and
  Person 4 do not edit the same lines.
- Write `figures.py`: it reads `results.csv` and draws the report's figures with
  matplotlib (in the lock file), for example saves against the question's variable,
  one line for `yours` and one for the twin, and a goal-mouth map of saved and conceded
  aim points. The project rules require every figure to be drawn by a script in our
  folder.
- Add a way to choose the demo shots from `results.csv`: find a shot that `yours` saves
  and the twin concedes, and replay it twice (`--replay yours`, then `--replay twin`).
- Test the replay on the laptop used for the talk (on a Mac the window needs `mjpython`).
- Deliverable: `figures.py`, the figures it draws, and two rehearsed replays.

### Everyone: the documents

The writing is shared so that each person explains their own code.

| document | who |
| --- | --- |
| `proposal.md` (with the dated prediction, **before** the first real sweep) | all agree on it; Person 3 hands it in |
| report: setup (the shot, the goal rule) | Person 1 |
| report: the keeper, and why shots are conceded | Person 2 |
| report: the twin, the results table, the `CHECK` line | Person 3 |
| report: the figures; putting the report together | Person 4 |
| slides | each person makes the slides for their own part |
| `checklist.md` before the presentation | Person 4 runs it, all fix |

Every number in the report must be in `results.csv`.

### Together

| week | what | who |
| --- | --- | --- |
| 12 | choose the question, write the prediction; `throw`, `crossing`, `yours` written and a first small sweep runs | all; Person 3 hands in the proposal |
| 13 | the real experiment and a first sweep; check-in 1 (runs headless in class) | Persons 1, 2 build; Person 3 runs; Person 4 draws the first figure from that sweep |
| 14 | 3 seeds, margins, the `CHECK` rule frozen and committed; check-in 2 | Person 3 leads; Person 2 explains the failures; Person 4 picks the demo shots |
| 15 | final runs, report draft, demo rehearsal | each writes their report section; Person 4 assembles it and runs the demo |
| final slot | the presentation | all |
