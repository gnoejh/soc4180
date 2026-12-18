"""P8, role C: the tables and the figure of section 4, read from results*.csv only.

    .venv\\Scripts\\python.exe weeks\\projects\\teams\\Fantastico\\plot.py
    .venv\\Scripts\\python.exe weeks\\projects\\teams\\Fantastico\\plot.py --csv results_back.csv --png thresholds_back.png

It reruns nothing. It reads one results file (one row per episode), recomputes every
threshold with project.py's own `threshold()` (the same FORCES and STAND_FRACTION), and

  1. prints the threshold table of the twin, seed by seed, with the gap random - nominal
     and whether it meets the CHECK margin (markdown, pasted into report.md section 4);
  2. prints the counts of the twin pooled over the three seeds (30 runs per cell);
  3. saves `thresholds.png`: one panel per test world, the threshold of every seed of
     PPO nominal_sK and PPO random_sK side by side, week 9's two checkpoints as a
     reference, and the CHECK margin drawn above each nominal bar.

A threshold of "-" (the robot did not stand in 8 of 10 even without a push) is drawn as
a bar of height 0 with a cross, never as a number.
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent


def load_project():
    sys.path.insert(0, str(HERE))
    spec = importlib.util.spec_from_file_location("p8_project", HERE / "project.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def read_rows(path: pathlib.Path) -> list[dict]:
    with path.open(encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    for r in rows:
        r["force_N"] = float(r["force_N"])
        r["fell"] = int(r["fell"])
    return rows


def episodes_per_cell(rows) -> int:
    return len({r["episode"] for r in rows})


def stood(rows, world, policy, force) -> int:
    return sum(1 for r in rows if r["world"] == world and r["policy"] == policy
               and r["force_N"] == force and not r["fell"])


def fmt(th) -> str:
    return "-" if th is None else f"{th:g}"


def threshold_table(P, rows, n) -> list[str]:
    seeds = P.SEEDS
    head = "| test world | " + " | ".join(f"nominal_s{k} | random_s{k} | gap" for k in seeds) + " | in CHECK |"
    out = [head, "|" + " --- |" * (1 + 3 * len(seeds) + 1)]
    for w in P.TEST_WORLDS:
        cells = []
        for k in seeds:
            y = P.threshold(rows, w, P.YOURS.format(k), n)
            t = P.threshold(rows, w, P.TWIN.format(k), n)
            if y is None or t is None:                     # "-" is "falls unpushed", not 0 N
                gap = "n/a"
                if w in P.CHECK_WORLDS:
                    gap += " ok" if (y is not None) else " NOT"
            else:
                g = (y or 0) - (t or 0)
                mark = "ok" if (y is not None and (t is None or y >= t + P.MARGIN)) else "NOT"
                gap = f"{g:+g} {mark}" if w in P.CHECK_WORLDS else f"{g:+g}"
            cells += [fmt(t), fmt(y), gap]
        out.append(f"| {w} | " + " | ".join(cells) + f" | {'yes' if w in P.CHECK_WORLDS else 'no'} |")
    return out


def pooled_table(P, rows, n) -> list[str]:
    seeds = P.SEEDS
    out = ["| test world | policy (3 seeds pooled) | " + " | ".join(f"{f:g} N" for f in P.FORCES) + " |",
           "|" + " --- |" * (2 + len(P.FORCES))]
    for w in P.TEST_WORLDS:
        for label, pat in (("PPO nominal_s0-2", P.TWIN), ("PPO random_s0-2", P.YOURS)):
            counts = [sum(stood(rows, w, pat.format(k), f) for k in seeds) for f in P.FORCES]
            out.append(f"| {w} | {label} | " + " | ".join(f"{c}/{n * len(seeds)}" for c in counts) + " |")
    return out


def check_lines(P, rows, n) -> tuple[list[str], int, int]:
    lines, ok_count, total = [], 0, 0
    for k in P.SEEDS:
        yours, twin = P.YOURS.format(k), P.TWIN.format(k)
        for w in P.CHECK_WORLDS:
            y, t = P.threshold(rows, w, yours, n), P.threshold(rows, w, twin, n)
            ok = y is not None and (t is None or y >= t + P.MARGIN)
            ok_count += ok
            total += 1
            lines.append(f"seed {k}  {w:22s} {yours} {y} N   {twin} {t} N   {'ok' if ok else 'NOT'}")
    return lines, ok_count, total


def figure(P, rows, n, png: pathlib.Path, title: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    worlds = list(P.TEST_WORLDS)
    fig, axes = plt.subplots(1, len(worlds), figsize=(3.0 * len(worlds), 3.6), sharey=True)
    c_nom, c_rnd = "#8a8f98", "#2f6fdf"
    top = max(P.FORCES)
    for ax, w in zip(axes, worlds):
        xs, hs, cols, labels, missing = [], [], [], [], []
        x = 0
        for k in P.SEEDS:
            for pat, col, tag in ((P.TWIN, c_nom, "nom"), (P.YOURS, c_rnd, "rnd")):
                th = P.threshold(rows, w, pat.format(k), n)
                xs.append(x); hs.append(0 if th is None else th); cols.append(col)
                labels.append(f"{tag}\ns{k}"); missing.append(th is None)
                x += 1
            x += 0.6
        for ref, col in (("PPO nominal", c_nom), ("PPO random", c_rnd)):
            th = P.threshold(rows, w, ref, n)
            xs.append(x); hs.append(0 if th is None else th); cols.append(col)
            labels.append(("nom" if "nominal" in ref else "rnd") + "\nwk9"); missing.append(th is None)
            x += 1
        bars = ax.bar(xs, hs, color=cols, width=0.8)
        for b, miss, lab in zip(bars, missing, labels):
            if "wk9" in lab:
                b.set_hatch("//"); b.set_alpha(0.55)
            cx = b.get_x() + b.get_width() / 2
            if miss:
                ax.plot(cx, 4, "x", color="k")
            else:                                          # the number itself, so a 0 N bar is visible
                ax.text(cx, b.get_height() + 2, f"{b.get_height():g}", ha="center", va="bottom", fontsize=6)
        # the CHECK margin: where random_sK has to reach (twin + MARGIN), drawn over each random bar
        if w in P.CHECK_WORLDS:
            for i, k in enumerate(P.SEEDS):
                t = P.threshold(rows, w, P.TWIN.format(k), n)
                if t is not None:
                    xr = xs[2 * i + 1]
                    ax.plot([xr - 0.4, xr + 0.4], [t + P.MARGIN] * 2, color="#d23c3c", lw=1.6)
        ax.set_xticks(xs, labels, fontsize=7)
        ax.set_title(w + ("" if w in P.CHECK_WORLDS else "\n(not in CHECK)"), fontsize=9)
        ax.set_ylim(0, top + 10)
        ax.set_yticks(P.FORCES)
        ax.grid(axis="y", alpha=0.3)
    axes[0].set_ylabel(f"threshold, N (>= {P.STAND_FRACTION:.0%} of {n} stand)")
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    fig.legend(handles=[Patch(color=c_nom, label="PPO nominal_sK"), Patch(color=c_rnd, label="PPO random_sK"),
                        Patch(facecolor="white", edgecolor="k", hatch="//", label="week 9 reference"),
                        Line2D([], [], color="#d23c3c", label=f"CHECK: nominal_sK + {P.MARGIN:g} N"),
                        Line2D([], [], marker="x", ls="", color="k", label="no threshold (falls unpushed)")],
               loc="lower center", ncol=5, fontsize=8, frameon=False)
    fig.suptitle(title, fontsize=10)
    fig.tight_layout(rect=(0, 0.08, 1, 0.95))
    fig.savefig(png, dpi=150)
    print(f"\nsaved {png}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--csv", default="results.csv", help="results file in the team folder")
    ap.add_argument("--png", default="thresholds.png", help="figure to write in the team folder")
    args = ap.parse_args(argv)

    P = load_project()
    path = HERE / args.csv
    rows = read_rows(path)
    n = episodes_per_cell(rows)
    direction = rows[0]["direction"]
    where = {"90.0": "sideways (+y)", "0.0": "from behind (+x)", "any": "random direction"}.get(direction, direction)
    print(f"{path.name}: {len(rows)} episodes, {n} per cell, push {where}\n")

    print("thresholds (N); gap = random_sK - nominal_sK; CHECK needs a gap >= "
          f"{P.MARGIN:g} N in every CHECK world for every seed\n")
    print("\n".join(threshold_table(P, rows, n)))
    print(f"\nepisodes stood, the three seeds pooled ({n} x {len(P.SEEDS)} runs per cell)\n")
    print("\n".join(pooled_table(P, rows, n)))
    lines, ok, total = check_lines(P, rows, n)
    print("\n" + "\n".join(lines))
    print(f"\n{ok} of {total} comparisons ok -> CHECK {'PASS' if ok == total else 'FAIL'}")
    figure(P, rows, n, HERE / args.png, f"P8: push threshold per test world, push {where} "
           f"({path.name}, {n} episodes per cell)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
