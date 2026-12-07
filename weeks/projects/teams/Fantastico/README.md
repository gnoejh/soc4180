# P8: learned push recovery, which randomisation helps

| file | what it is |
| --- | --- |
| `run_all.py` | **the whole project in one command**: checks the setup, trains, evaluates |
| `project.py` | the experiment: test worlds x policies x exact pushes -> `results.csv`, the table, thresholds, `CHECK`, a replay; `--train` trains one policy |
| `light_vec.py` | torch-free worker processes (see *Memory* below) |
| `proposal.md` | the proposal draft (fill in names, date, prediction before the first real run) |
| `results.csv` | written by the evaluation (one row per episode); `results_back.csv`, `results_any.csv`: the extra tests |
| `plot.py` | reads a results file, prints report §4's tables, saves `thresholds.png` (`--csv`, `--png` for the extra tests) |
| `checkpoints/` | trained policies `push_<world>_s<seed>.zip`, learning curve `.csv`, settings `.json` (~575 kB each, commit them) |
| `logs/` | the output of every training run and of the evaluation |
| `report.md` | to write in week 15, from `../../templates/report.md` |

## What you need

Nothing beyond the course environment: `uv sync --extra rl` once and week 9's
checkpoints, which are in the repository. No GPU. Run every command **from the
repository root** with the project venv (`.venv/bin/python`; the viewer on macOS needs
`.venv/bin/mjpython`), **one command at a time** (`run_all.py` refuses a second copy).

On macOS the process count is fixed at 8 training environments and 10 evaluation
processes (`light_vec.pick_envs`/`pick_jobs`: free memory reads too low there). Measured on the team Mac
(12 cores, 24 GB, 2026-12-04): 200k training steps in 0.4 min with 8 environments, so
~6 min per 3 M-step policy; 120 evaluation episodes in 4 s on 10 processes.

## Order of work (macOS)

```bash
cd <repository root>
P=weeks/projects/teams/Fantastico
```

1. **Write the prediction and freeze the CHECK**, before any evaluation: `PREDICTION` in
   `project.py` and section 2 of `proposal.md`, with a number and a reason, dated; delete
   the word DRAFT; set `SEEDS`, `YOURS`, `TWIN`, `MARGIN`, `STAND_FRACTION`, `CHECK_WORLDS`.
   Commit both (`git log` is the evidence). `run_all.py` refuses to evaluate while the
   prediction starts with DRAFT.

2. **Train** (plug the laptop in, keep it awake: `caffeinate -i` in front of the command):

   ```bash
   caffeinate -i .venv/bin/python $P/run_all.py --train-only --seeds 0 1 2
   ```

   Five worlds (`mass`, `friction`, `kp`: each randomises ONE of week 9's three ranges;
   then `random` and `nominal` again, so every policy in the comparison was trained the
   same way) x three seeds = 15 policies, ~1.5 h. One seed only: `--seeds 0` (~30 min).
   Week 9's two checkpoints stay in the table as a reference. Interrupted? Run the same
   command again: finished policies are skipped, an unfinished one resumes from its last
   save (every 200k steps).

3. **Evaluate** (~3 min) -> `results.csv`, the table, `CHECK`:

   ```bash
   .venv/bin/python $P/run_all.py --eval-only
   ```

4. **Extra tests** (separate files, never the main table):

   ```bash
   .venv/bin/python $P/project.py --no-viewer --direction 0 --out $P/results_back.csv
   .venv/bin/python $P/project.py --no-viewer --any-direction --out $P/results_any.csv
   ```

5. **Demo** (replay only: no grid, `results.csv` untouched):

   ```bash
   .venv/bin/mjpython $P/project.py --replay "PPO random_s0" --world "heavy (+15 kg)" --force 100
   .venv/bin/mjpython $P/project.py --replay "PPO nominal_s0" --world "heavy (+15 kg)" --force 100
   ```

## Memory (why `light_vec.py` exists)

Measured on this 16 GB laptop (2026-12-03). Windows refuses memory beyond RAM + page file,
and only ~8-10 GB of that is free with the usual programs open.

- One G1 environment process commits ~0.9 GB (MuJoCo 0.4 + the G1 model).
- stable-baselines3's own `SubprocVecEnv` workers also load torch with its CUDA libraries:
  ~1.8 GB each. Sixteen of them crashed the first runs (`qhull error ... insufficient
  memory`, `EOFError`). The trigger was SB3 sending the `Monitor` class to each worker
  (`is_wrapped`): unpickling it imports torch. `light_vec.py`'s workers never import it.
- The number of environments is chosen from free memory at start (16, 8, 4, 2) and
  printed. `n_steps = 4096 / envs`, so every PPO update sees 4,096 steps, as week 9's
  16 x 256. It is recorded in `checkpoints/<policy>.json`.
- The evaluation runs the policies in numpy (`light_vec.numpy_policy`, identical to
  `predict(deterministic=True)` to 1.2e-7), so its workers need no torch either.
