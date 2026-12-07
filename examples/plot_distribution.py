"""Plot checkpoints printed by distribution_learning.py --compare."""
import argparse
import json
import re
from pathlib import Path
from statistics import mean, stdev

import matplotlib.pyplot as plt
import numpy as np


def read_runs(path):
    runs = {}
    points = []
    for line in path.read_text().splitlines():
        sample = re.fullmatch(r"step (\d+) p (\[.*?\]) siblings .*", line)
        if sample:
            points.append((int(sample[1]), json.loads(sample[2])))
        summary = re.fullmatch(r"seed (\d+) method (\S+) target (\[.*?\]) initial (\[.*?\]) learned (\[.*?\])", line)
        if summary:
            seed, method, target, initial, final = summary.groups()
            if [step for step, _ in points] != [0, 39, 79, 159]:
                raise ValueError("Expected four pre-update checkpoints per run")
            np.testing.assert_allclose(points[0][1], json.loads(initial))
            key = (int(seed), method)
            if key in runs:
                raise ValueError(f"Duplicate run {key}")
            runs[key] = (np.array(json.loads(target)), points + [(160, json.loads(final))])
            points = []
    expected = {(seed, method) for seed in (17, 23, 41) for method in ("sibpo", "single-match")}
    if set(runs) != expected or points:
        raise ValueError("Expected the complete output of --compare")
    return runs


def plot(runs, output):
    fig, (curves, bars) = plt.subplots(1, 2, figsize=(10, 4.2), layout="constrained")
    target, points = runs[17, "sibpo"]
    steps = [step for step, _ in points]
    x = np.arange(len(target))
    bars.bar(x - .3, target, .2, label="Target", color="#253744")
    bars.bar(x - .1, points[0][1], .2, label="Initial", color="#a5adb4")
    for index, (method, label, color) in enumerate([
        ("sibpo", "SibPO", "#007c79"), ("single-match", "Single match", "#bc572b")
    ]):
        tvs, final = [], []
        for seed in (17, 23, 41):
            q, samples = runs[seed, method]
            np.testing.assert_array_equal(q, target)
            probabilities = np.array([p for _, p in samples])
            tv = np.abs(probabilities - q).sum(axis=1) / 2
            tvs.append(tv)
            final.append(probabilities[-1])
            curves.plot(steps, tv, color=color, alpha=.35, linewidth=1)
            print(f"{label} seed {seed}: TV {tv[-1]:.6f}")
        curves.plot(steps, np.mean(tvs, axis=0), "o-", color=color, label=label)
        bars.bar(x + .1 + index * .2, np.mean(final, axis=0), .2, label=label, color=color)
        distances = [tv[-1] for tv in tvs]
        print(f"{label} final TV: mean {mean(distances):.6f}, sample SD {stdev(distances):.6f}")
    curves.set(xlabel="Completed updates", ylabel="Total variation distance", title="Learning from one recorded outcome")
    bars.set(xticks=x, xticklabels=["1", "2", "3"], xlabel="Outcome", ylabel="Probability",
             title="Distribution after 160 updates")
    for ax in (curves, bars):
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(frameon=False)
    fig.savefig(output, dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    plot(read_runs(args.log), args.output)
