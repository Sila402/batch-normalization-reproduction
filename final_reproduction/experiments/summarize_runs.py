"""Summarize matched VGG runs and reproduce the accuracy panels of Figures 1 and 2."""

import argparse
import csv
from math import isfinite
from pathlib import Path
from statistics import mean, stdev

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

RESULTS = Path(__file__).resolve().parents[1] / "results"
MODELS = {
    "without_bn": ("Standard", "#BC5A00", "--"),
    "with_bn": ("BatchNorm", "#1764AB", "-"),
    "noisy_bn": ("Noisy BatchNorm", "#198257", "-."),
}
METRICS = ("train_loss", "train_accuracy", "test_accuracy")
SEEDS = (0, 1, 2)
EVAL_EVERY = 100


def read_run(path, steps):
    """Read one complete run and enforce the trainer's evaluation grid."""
    with path.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        if not set(("step", *METRICS)).issubset(reader.fieldnames or ()):
            raise ValueError(f"{path}: expected step and the three trainer metrics")
        values = {metric: [] for metric in METRICS}
        observed_steps = []
        for row in reader:
            try:
                observed_steps.append(int(row["step"]))
                for metric in METRICS:
                    value = float(row[metric])
                    if not isfinite(value) or value < 0 or (
                        metric != "train_loss" and value > 100
                    ):
                        raise ValueError(f"out-of-range {metric}")
                    values[metric].append(value)
            except (TypeError, ValueError) as error:
                raise ValueError(f"{path}, row {reader.line_num}: {error}") from error

    if observed_steps != steps:
        last_step = observed_steps[-1] if observed_steps else "none"
        raise ValueError(
            f"{path}: last step {last_step}, expected every {EVAL_EVERY} "
            f"steps from {steps[0]} to {steps[-1]} with no duplicates"
        )
    return values


def load_runs(roots, lr, seeds, steps):
    """Resolve each canonical run name across one or more supplied roots."""
    runs = {model: {} for model in MODELS}
    problems = []
    for model in MODELS:
        for seed in seeds:
            relative_path = Path(f"{model}_lr{lr}_seed{seed}") / "metrics.csv"
            candidates = {
                (root / relative_path).resolve() for root in roots
                if (root / relative_path).is_file()
            }
            if not candidates:
                problems.append(f"missing {relative_path}")
                continue
            try:
                sources = [read_run(path, steps) for path in sorted(candidates)]
                if any(source != sources[0] for source in sources[1:]):
                    raise ValueError(f"conflicting copies of {relative_path}")
                runs[model][seed] = sources[0]
            except (OSError, ValueError) as error:
                problems.append(str(error))
    if problems:
        raise ValueError("\n".join(problems))
    return runs


def mean_and_std(values):
    return mean(values), stdev(values) if len(values) > 1 else None


def write_summary(runs, seeds, steps, lr, output):
    # Compute the average of the last ten test evaluations within each
    # run before aggregating across independent seeds.
    definitions = {
        "final_train_loss": lambda run: run["train_loss"][-1],
        "final_train_accuracy_pct": lambda run: run["train_accuracy"][-1],
        "final_test_accuracy_pct": lambda run: run["test_accuracy"][-1],
        "mean_last10_test_accuracy_pct": lambda run: mean(run["test_accuracy"][-10:]),
    }
    path = output / "summary.csv"
    seed_columns = [f"seed_{seed}" for seed in seeds]
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(["model", "lr", "step", "metric", "n", *seed_columns, "mean", "std"])
        for model, model_runs in runs.items():
            for metric, measure in definitions.items():
                values = [measure(model_runs[seed]) for seed in seeds]
                average, spread = mean_and_std(values)
                writer.writerow([model, lr, steps[-1], metric, len(seeds),
                                 *values, average, spread])
    return path


def plot_accuracy(ax, runs, steps, models, metric):
    for model in models:
        label, color, linestyle = MODELS[model]
        series = [run[metric] for run in runs[model].values()]
        estimates = [mean_and_std(point) for point in zip(*series)]
        averages, spreads = zip(*estimates)
        ax.plot(steps, averages, label=label, color=color, linestyle=linestyle,
                linewidth=1.8)
        if spreads[0] is not None:
            ax.fill_between(steps, [m - s for m, s in estimates],
                            [m + s for m, s in estimates], color=color, alpha=0.14)
    ax.set(xlabel="Training step", xlim=(0, steps[-1]), ylim=(0, 102))
    ax.set_xticks([round(steps[-1] * index / 3) for index in range(4)])
    ax.xaxis.set_major_formatter(FuncFormatter(lambda step, _: f"{step:,.0f}"))
    ax.grid(axis="y", color="#DCE3EB", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, loc="lower right")


def figure_subtitle(seeds, lr):
    seed_label = f"Seed {seeds[0]}" if len(seeds) == 1 else "Seeds " + ", ".join(map(str, seeds))
    spread_label = "Mean ± sample SD" if len(seeds) > 1 else "Single run"
    return f"CIFAR-10 · LR {lr} · {seed_label} · {spread_label}"


def write_figure1(runs, steps, subtitle, output):
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.1), sharey=True, layout="constrained")
    fig.suptitle(f"Figure 1(a–b) · Training and test accuracy\n{subtitle}")
    for ax, metric, label in zip(axes, ("train_accuracy", "test_accuracy"),
                                 ("(a) Training", "(b) Test")):
        plot_accuracy(ax, runs, steps, ("without_bn", "with_bn"), metric)
        ax.set_title(label, loc="left")
    axes[0].set_ylabel("Accuracy (%)")
    fig.savefig(output / "figure1_accuracy.png", dpi=200)
    plt.close(fig)


def write_figures(runs, seeds, steps, lr, output):
    subtitle = figure_subtitle(seeds, lr)
    write_figure1(runs, steps, subtitle, output)
    fig, ax = plt.subplots(figsize=(7.4, 4.4), layout="constrained")
    fig.suptitle(f"Figure 2 · Training accuracy with noisy BatchNorm\n{subtitle}")
    plot_accuracy(ax, runs, steps, MODELS, "train_accuracy")
    ax.set_ylabel("Training accuracy (%)")
    fig.savefig(output / "figure2_training_accuracy.png", dpi=200)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-root", type=Path, action="append",
                        help="Directory containing run folders. Repeat to combine sources.")
    parser.add_argument("--out", type=Path, default=RESULTS / "multi_seed")
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    parser.add_argument("--lr", type=float, default=0.1)
    parser.add_argument("--steps", type=int, default=15000)
    args = parser.parse_args()
    if min(args.seeds) < 0 or len(set(args.seeds)) != len(args.seeds):
        parser.error("seeds must be distinct nonnegative integers")
    if not isfinite(args.lr) or args.lr <= 0:
        parser.error("--lr must be positive and finite")
    if args.steps < 10 * EVAL_EVERY or args.steps % EVAL_EVERY:
        parser.error("--steps must be a multiple of 100 and at least 1000")

    # Match the names emitted by train_figure1.py, which formats a float.
    lr = str(args.lr)
    seeds = sorted(args.seeds)
    steps = list(range(EVAL_EVERY, args.steps + 1, EVAL_EVERY))
    roots = args.runs_root or [RESULTS / "runs"]
    try:
        runs = load_runs(roots, lr, seeds, steps)
    except ValueError as error:
        parser.exit(2, f"Cannot summarize requested runs:\n{error}\n")
    args.out.mkdir(parents=True, exist_ok=True)
    print(write_summary(runs, seeds, steps, lr, args.out))
    write_figures(runs, seeds, steps, lr, args.out)
    print(f"Saved accuracy plots to {args.out}")


if __name__ == "__main__":
    main()
