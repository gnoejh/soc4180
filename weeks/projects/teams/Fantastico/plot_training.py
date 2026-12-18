"""P8, role B: the learning curves of the 15 trained policies -> training.png.

    .venv/bin/python weeks/projects/teams/Fantastico/plot_training.py

It reruns nothing. It reads checkpoints/push_<world>_s<seed>.csv (one row every 100k
steps, written by project.py --train: steps, seconds, episode_length, episode_return)
and draws the mean training episode length against steps: one colour per training
world, one line per seed. Week 9's two checkpoints are drawn dashed as a reference.
It prints, per policy, the final episode length and the mean over the last 500k steps.

An episode is 250 decisions (5 s at 50 Hz). Training pushes reach 200 N in any
direction and forward/back shoves are much harder than sideways ones, so the curves
level off well below 250; the evaluation uses exact sideways shoves instead.
"""

from __future__ import annotations

import csv
import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = pathlib.Path(__file__).resolve().parent
WEEK9 = HERE.parents[2] / "09-scale-and-robustness" / "checkpoints"
WORLDS = {"nominal": "tab:gray", "random": "tab:red", "mass": "tab:blue",
          "friction": "tab:green", "kp": "tab:orange"}
SEEDS = (0, 1, 2)


def curve(path: pathlib.Path):
    with path.open(encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    return [float(r["steps"]) for r in rows], [float(r["episode_length"]) for r in rows]


def main() -> None:
    fig, ax = plt.subplots(figsize=(9, 5))
    print(f"{'policy':<20} {'final':>6} {'last 500k':>10}   (episode length, of 250)")
    for world, colour in WORLDS.items():
        for seed in SEEDS:
            path = HERE / "checkpoints" / f"push_{world}_s{seed}.csv"
            if not path.exists():
                print(f"{path.name}: missing")
                continue
            steps, length = curve(path)
            ax.plot([s / 1e6 for s in steps], length, color=colour, lw=1.2, alpha=0.85,
                    label=world if seed == SEEDS[0] else None)
            tail = length[-5:]
            print(f"{world + '_s' + str(seed):<20} {length[-1]:>6.0f} {sum(tail) / len(tail):>10.1f}")
    for name in ("nominal", "random"):
        path = WEEK9 / f"push_{name}.csv"
        if path.exists():
            steps, length = curve(path)
            ax.plot([s / 1e6 for s in steps], length, color="black", lw=1, ls="--", alpha=0.6,
                    label="week 9 (nominal, random)" if name == "nominal" else None)
            print(f"{'week 9 ' + name:<20} {length[-1]:>6.0f} {sum(length[-5:]) / 5:>10.1f}")
    ax.axhline(250, color="black", lw=0.8, ls=":")
    ax.text(0.02, 245, "episode = 250 decisions (5 s)", va="top", fontsize=8)
    ax.set_xlabel("training steps (millions)")
    ax.set_ylabel("mean training episode length (decisions)")
    ax.set_title("PPO on G1PushEnv: 5 training worlds x 3 seeds, 3 M steps each")
    ax.set_ylim(0, 260)
    ax.set_xlim(0, 3.0)
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    out = HERE / "training.png"
    fig.savefig(out, dpi=150)
    print(f"saved {out.relative_to(HERE.parents[3])}")


if __name__ == "__main__":
    main()
