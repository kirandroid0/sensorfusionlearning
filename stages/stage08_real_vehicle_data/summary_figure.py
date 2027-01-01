"""
The README's figure: the five fixes where they were chosen and where they were tested.

It only reads the saved results of Stages 8.8, 8.11 and 8.12. Run from any folder;
the output is results/stage08/summary.png.
"""

import csv
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "common"))

from paths import RESULTS

FOLDER = RESULTS / "stage08"
FIXES = ("parked_hold", "gps_quality", "gyro_noise", "accel_noise", "slope")
NO_FIXES, BEST_SET = ("0",) * 5, ("1", "1", "1", "0", "1")
MODES = ("standard", "robust")
BARS = (("No fixes", "#8a8984"), ("Best set", "#2a78d6"),
        ("Best set, told when the car stands (not a fair test)", "#eb6834"))


def read(name):
    with (FOLDER / name).open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def typical_error(rows, mode):
    """Geometric mean over the drives of the 95% error, in metres."""
    errors = [float(r["error_95_m"]) for r in rows if r["mode"] == mode]
    return float(np.exp(np.mean(np.log(errors))))


def summary():
    """{mode: {place: [one error per bar]}}"""
    def combination(rows, fixes):
        return [r for r in rows if tuple(r[f] for f in FIXES) == fixes]

    japan, hong_kong = read("separate_causes/runs.csv"), read("hong_kong/runs.csv")
    true_stops = [r for r in read("hong_kong_causes/runs.csv")
                  if r["variant"] == "best set, true stops"]
    return {mode: {
        "Japan": [typical_error(combination(japan, fixes), mode)
                  for fixes in (NO_FIXES, BEST_SET)],
        "Hong Kong": [typical_error(combination(hong_kong, fixes), mode)
                      for fixes in (NO_FIXES, BEST_SET)]
                     + [typical_error(true_stops, mode)]} for mode in MODES}


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink, muted, surface = "#0b0b0b", "#52514e", "#fcfcfb"
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), sharey=True,
                             layout="constrained", facecolor=surface)
    for ax, (mode, places) in zip(axes, summary().items()):
        for group, errors in enumerate(places.values()):
            # Centre each group on its tick, whether it has two bars or three.
            x = group + 0.27 * (np.arange(len(errors)) - (len(errors) - 1) / 2)
            for position, error, (label, color) in zip(x, errors, BARS):
                ax.bar(position, error, width=0.25, color=color,
                       label=label if group == 1 else None)
                ax.annotate(f"{error:.0f} m", (position, error), (0, 4),
                            textcoords="offset points", ha="center", color=ink)
        ax.set_xticks((0, 1), ("Japan, 6 drives\nfixes chosen here",
                               "Hong Kong, 3 drives\nnever seen before"), color=ink)
        ax.set_title(f"{mode.title()} mode", loc="left", color=ink)
        ax.set_facecolor(surface)
        ax.set_axisbelow(True)
        ax.grid(True, axis="y", color="#e1e0d9", linewidth=0.8)
        ax.tick_params(length=0, labelcolor=muted)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color("#c3c2b7")
    axes[0].set_ylabel("95% of position errors are below (m)", color=muted)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center",
               ncols=3, frameon=False, labelcolor=ink)
    fig.savefig(FOLDER / "summary.png", dpi=130)
    print(summary())


if __name__ == "__main__":
    main()
