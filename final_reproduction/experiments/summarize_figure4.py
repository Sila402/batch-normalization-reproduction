"""Combine the per-seed Figure 4 results into mean ± standard deviation.

Reads results/figure4/lr<lr>_seed<N>/figure4_summary.csv (written by
figure4.py) for every requested seed and writes, to
results/figure4/lr<lr>_mean/:

    figure4_mean.png          the three panels of Fig. 4, averaged over seeds
    figure4_mean_by_step.csv  mean and sample std of every quantity per step
    figure4_window.csv        one number per seed and model for a step window
                              (default 500..5000), then mean ± sample std

Panels (a) and (b): the shaded band runs from the seed-mean of the minimum
to the seed-mean of the maximum over step lengths, as in the per-seed plots.
Panel (c): seed-mean of the maximum ratio, with a ±1 sample-std band.

Why a window? Without data augmentation the training loss reaches ~1e-4
after a few thousand steps. From then on both networks sit at a minimum
of the training batch and the measured differences no longer say much
about the optimisation landscape. The window keeps the part of training
in which the two networks are still being optimised.

Run from the repository root:
    python -m final_reproduction.experiments.summarize_figure4
"""

import argparse
import csv
from pathlib import Path
from statistics import mean, stdev

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

RESULTS = Path(__file__).resolve().parents[1] / "results" / "figure4"
MODELS = {
    "with_bn": ("Standard + BatchNorm", "tab:red"),
    "without_bn": ("Standard", "tab:blue"),
}
QUANTITIES = ("loss_min", "loss_max", "grad_change_min", "grad_change_max",
              "beta_max")


def read_seed(folder):
    path = folder / "figure4_summary.csv"
    if not path.is_file():
        raise FileNotFoundError(f"missing {path}")
    data = {}
    with path.open(newline="") as file:
        for row in csv.DictReader(file):
            data.setdefault(row["model"], {})[int(row["step"])] = {
                q: float(row[q]) for q in QUANTITIES}
    return data


def stats(values):
    return mean(values), (stdev(values) if len(values) > 1 else 0.0)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--lr", type=float, default=0.1)
    parser.add_argument("--window", type=int, nargs=2, default=[500, 5000],
                        metavar=("FIRST", "LAST"))
    parser.add_argument("--results", type=Path, default=RESULTS)
    args = parser.parse_args()

    seeds = sorted(set(args.seeds))
    runs = {s: read_seed(args.results / f"lr{args.lr}_seed{s}") for s in seeds}
    out_dir = args.results / f"lr{args.lr}_mean"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Only steps that every seed measured.
    by_model = {}
    for model in MODELS:
        steps = sorted(set.intersection(*(set(runs[s][model]) for s in seeds)))
        by_model[model] = {
            step: {q: stats([runs[s][model][step][q] for s in seeds])
                   for q in QUANTITIES}
            for step in steps
        }

    path = out_dir / "figure4_mean_by_step.csv"
    with path.open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["model", "step", "n_seeds"] + [
            f"{q}_{k}" for q in QUANTITIES for k in ("mean", "std")])
        for model, rows in by_model.items():
            for step, values in rows.items():
                writer.writerow([model, step, len(seeds)] + [
                    v for q in QUANTITIES for v in values[q]])
    print("Saved:", path)

    first, last = args.window
    measures = {
        "loss_range": lambda r: r["loss_max"] - r["loss_min"],
        "grad_change_max": lambda r: r["grad_change_max"],
        "beta_max": lambda r: r["beta_max"],
    }
    path = out_dir / "figure4_window.csv"
    with path.open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["model", "measure", "first_step", "last_step"]
                        + [f"seed_{s}" for s in seeds] + ["mean", "std"])
        for model in MODELS:
            for name, measure in measures.items():
                per_seed = [
                    mean(measure(r) for step, r in runs[s][model].items()
                         if first <= step <= last)
                    for s in seeds]
                avg, spread = stats(per_seed)
                writer.writerow([model, name, first, last, *per_seed,
                                 avg, spread])
                print(f"{model:10s} {name:16s} steps {first}-{last}: "
                      f"{avg:.3f} ± {spread:.3f}")
    print("Saved:", path)

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    for model, (label, color) in MODELS.items():
        rows = by_model[model]
        steps = list(rows)
        for ax, key in ((axes[0], "loss"), (axes[1], "grad_change")):
            ax.fill_between(steps, [rows[s][f"{key}_min"][0] for s in steps],
                            [rows[s][f"{key}_max"][0] for s in steps],
                            color=color, alpha=0.3, label=label)
        m = [rows[s]["beta_max"][0] for s in steps]
        sd = [rows[s]["beta_max"][1] for s in steps]
        axes[2].plot(steps, m, color=color, label=label)
        axes[2].fill_between(steps, [a - b for a, b in zip(m, sd)],
                             [a + b for a, b in zip(m, sd)],
                             color=color, alpha=0.15)
    titles = [("(a) loss landscape", "Loss"),
              ("(b) gradient predictiveness", "ℓ2 change in gradient"),
              ("(c) \"effective\" β-smoothness", "max ||Δg|| / ||Δθ||")]
    for ax, (title, ylabel) in zip(axes, titles):
        ax.set_title(title)
        ax.set_xlabel("Steps")
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.3)
    axes[0].set_yscale("log")
    axes[0].legend()
    fig.suptitle(f"VGG, lr = {args.lr}, mean over seeds "
                 f"{', '.join(map(str, seeds))} "
                 "((a), (b): mean min–max band; (c): mean ± sample SD)")
    fig.tight_layout()
    path = out_dir / "figure4_mean.png"
    fig.savefig(path, dpi=200)
    plt.close(fig)
    print("Saved:", path)


if __name__ == "__main__":
    main()
