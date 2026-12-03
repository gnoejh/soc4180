# Project proposal (one page)

**Team:** g1-goalkeeper · **Members:** <name 1>, <name 2>, <name 3>, <name 4> · **Catalogue entry:** P14 (our own) · **Date:** <YYYY-MM-DD>

## 1. The question (one sentence)

> How much reaction delay can the G1 goalkeeper afford: at each shot speed, what is the
> longest delay between the shot and the start of the reach at which it still saves
> clearly more shots than a keeper that stands still?

The quantity that answers it, and its unit: the longest reaction delay (s) at which
`yours` saves at least 3 more of 18 shots than the twin, per shot speed (m/s).

*(This is a draft. The team may replace it with another goalkeeper question from
`README.md`, section "Questions we could ask".)*

## 2. The prediction (written before the first real run)

> We predict <number + unit>, because <the reason, from a lecture, a measurement or the
> physics>.

**Not written yet. Nobody runs a sweep until this line is filled in and dated.**

## 3. The twin

The same robot, the same shots (speed, aim, seed); the twin stands still. Only the
keeper's reach differs.

## 4. The experiment

- Starts from: `project.py` in this folder (the actions library `soc4180.actions`,
  shaped like `templates/project_template.py`)
- Sweep: reaction delay `DELAY` 0 .. 0.6 s, at shot speeds 3, 4, 6, 8, 10 m/s, over 18
  aim points (y -0.5 .. 0.5 m, z 0.8 .. 1.2 m)
- Repeats: 3 seeds (each seed moves every aim by up to 3 cm)
- One shot takes about <seconds>; the whole sweep takes about <minutes>. Measured in week 12: yes / no.

## 5. The check rule (draft; frozen in week 14)

> PASS if, at every speed up to 6 m/s and with no delay, ours saves at least 3 more of
> 18 shots than the twin, in every seed, and the keeper falls in none of them.

## 6. Risks and the fallback

- The save is decided by a contact, so one shot is chaotic: we count saves out of 18
  per cell and never compare single shots.
- A fast reach may tip the robot over. If it
  does at the speeds we care about, the fallback question is "how fast can the arm move
  before the keeper falls?".
- The keeper reads the ball's true position and velocity. If we add a camera or noise
  and it stops working, the fallback is the delay question with the true state.
