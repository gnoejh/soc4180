# Project proposal (one page)

**Team:** g1-goalkeeper · **Members:** Ismoilova Oqila, Jumanov Kamronbek, Akbarov Temur, Abdulazizova Nilufarbonu · **Catalogue entry:** P14 (our own) · **Date:** 2026-12-06

## 1. The question

> At each shot speed, what is the longest reaction delay between the shot and the start of
> the reach at which the G1 goalkeeper still saves at least 3 more of 36 shots than a
> keeper that stands still?

We measure the longest reaction delay (in seconds) at which the keeper still saves at least
3 more of 36 shots than the twin, separately for each shot speed (in m/s).
A cell (one speed and one delay) passes only if this holds in every seed **and the keeper
falls in none of its shots**: a save that ends with the keeper on the floor does not count
(decided by the team on 2026-12-06, before the first full sweep, the same as the check rule
in section 5).

## 2. The prediction (written before the first real run)

> We predict **0.15 s at 6 m/s**, because the ball starts 3.0 m from the robot and must reach
> the hand plane at x = 0.30 m, so it travels 2.7 m in 2.7 / 6 = 0.45 s, and the arm needs
> about 0.30 s to arrive. 0.45 − 0.30 = 0.15 s.
>
> The same rule at every speed, longest delay ≈ 2.7 / speed − 0.30 s:
>
> | Shot speed (m/s) | Flight to the hand plane (s) | Predicted longest delay (s) |
> | --- | --- | --- |
> | 3 | 0.90 | 0.60 |
> | 4 | 0.68 | 0.38 |
> | **6** | **0.45** | **0.15** |
> | 8 | 0.34 | 0.04 |
> | 10 | 0.27 | none: the ball arrives before the arm (0.27 < 0.30 s) |
>
> This assumes the arm's travel time is the only limit. Aim points the arm cannot reach
> should end the same way for both keepers at every delay (conceded, or blocked by the
> body), so we expect them not to move the predicted delay. If they leave fewer than 3 shots for the keeper to win, the margin
> cannot be met at any delay (see the risks).

Two rows can only be confirmed, not refuted from above: at 3 m/s the prediction equals the
top of the sweep (0.6 s), so the sweep can show "at least 0.6 s" but nothing longer; at
10 m/s "none" means `yours` should not beat the twin by 3 even at delay 0.

Written 2026-12-06, before the first real sweep.

## 3. The twin

The same run with exactly one thing changed: `yours` reaches a palm to the predicted
crossing point, and the twin does not move its arm. Everything else (robot, shot speed,
aim, seed, the 2.5 s window) stays the same. The twin does not depend on the delay, so it
is run once per speed, aim and seed and compared with `yours` at every delay.

## 4. The experiment

- Starts from: `project.py` in this folder (the actions library `soc4180.actions`,
  shaped like `templates/project_template.py`).
- Sweep: reaction delay `DELAY` from 0 to 0.6 s in steps of 0.05 s (13 values), at shot
  speeds 3, 4, 6, 8, 10 m/s, over 36 aim points (y −0.5 .. 0.5 m; z 0.3, 0.45, 0.6, 0.8,
  1.0, 1.2 m). The 0.05 s step is fine enough to resolve the 0.04 s prediction at 8 m/s.
- Repeats: 3 seeds (each seed moves every aim by up to 3 cm), so a result that holds in
  every seed is not one lucky set of aims.
- Size: 13 delays × 5 speeds × 36 aims × 3 seeds = 7,020 shots of `yours`, plus
  5 × 36 × 3 = 540 shots of the twin.
- One shot simulates 2.5 s. Measured on 2026-12-06 (week 12): a small run at 6 m/s,
  seed 0, delay 0 (36 shots of `yours` + 36 of the twin = 72 shots) took **27 s** of
  wall-clock time on an Ubuntu 24.04 laptop (Intel Core i5-11400H), about **0.37 s per
  shot**. Every shot simulates the same 2.5 s whatever the speed or delay, so the full
  sweep of 7,560 shots should take about 7,560 × 0.37 s ≈ **47 min**. That fits on one
  laptop, so we keep all five speeds and the 0.05 s delay step; the fallback (3, 6,
  10 m/s and a 0.1 s step) is not needed.

## 5. The check rule 

> PASS if, at 6 m/s with `DELAY` = 0.15 s (our predicted longest delay), `yours` saves at
> least 3 more of 36 shots than the twin in every seed, and the keeper falls in none of
> them.

The margin of 3 is provisional. The first small run measures how many shots the twin
saves and how much that count varies between seeds; if the spread is close to 3, we
raise the margin before the rule is frozen.

## 6. Risks and the fallback

- **The keeper may not beat the twin even at delay 0.** In a test of the reach alone
  (ball removed), the palm got within 5 cm of only 10 of 36 aim points: the low shots
  (z 0.3, 0.45 m) and the highest (z 1.2 m) were never reached. If `yours` does not save
  at least 3 more than the twin at delay 0, there is no delay to measure; we then
  measure which aim points the keeper can save (the reachable region) and report that,
  or improve the reach coverage first.
  Tested on 2026-12-06 at 6 m/s, seed 0, delay 0: `yours` saved 22 of 36 and the
  twin 8 (margin 14, no falls), so at 6 m/s the question is measurable.
- The save is decided by a contact, so one shot is chaotic: we count saves out of 36
  per cell and never compare single shots.
- A fast reach may tip the robot over. If it does at the speeds we care about, the
  fallback question is "how fast can the arm move before the keeper falls?".
- Compute: 7,560 shots may be too slow on a laptop. The fallback is fewer speeds
  (3, 6, 10 m/s) and a 0.1 s delay step, timed before the full run.
