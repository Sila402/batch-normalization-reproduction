"""Figures and numbers of the report, from the CSVs in results/.

No training and no GPU. Reads the per-seed CSVs of seeds 0, 1 and 2
and writes, to results/report/ (as PDF for LaTeX and PNG for viewing):

    accuracy      report Fig. 1: training/test accuracy, noisy BatchNorm
    activations   report Fig. 2: activation distribution, conv layer 3
    ics           report Fig. 3: internal covariate shift, conv layers 5 and 8
    landscape     report Fig. 4: loss, gradient change, effective smoothness

It also prints every mean +- sample standard deviation used in the
report, including the ICS averages over steps 500-5000.

Run from the repository root:
    python -m final_reproduction.experiments.make_report_figures
"""

import argparse
import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

RESULTS_ROOT = Path(__file__).resolve().parents[1] / "results"

parser = argparse.ArgumentParser(description="Figures and numbers of the report.")
parser.add_argument("--results-root", type=Path, default=RESULTS_ROOT)
parser.add_argument("--out-dir", type=Path, default=None)
args = parser.parse_args()

RES = args.results_root
OUT = args.out_dir or RES / "report"
OUT.mkdir(parents=True, exist_ok=True)
SEEDS = (0, 1, 2)
STYLE = {"without_bn": ("Standard", "#c8590a", "--"),
         "with_bn": ("BatchNorm", "#1f6fb5", "-"),
         "noisy_bn": ("Noisy BatchNorm", "#2a8f6a", "-.")}
plt.rcParams.update({"font.size": 9, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True,
                     "grid.alpha": 0.25, "legend.frameon": False,
                     "axes.titlesize": 9.5, "pdf.fonttype": 42})


def rows(path):
    with open(RES / path, newline="") as f:
        return list(csv.DictReader(f))


def band(ax, x, per_seed, model, log=False):
    a = np.array(per_seed)
    m, s = a.mean(0), a.std(0, ddof=1)
    label, color, ls = STYLE[model]
    ax.plot(x, m, color=color, ls=ls, lw=1.6, label=label)
    ax.fill_between(x, m - s, m + s, color=color, alpha=0.18, lw=0)


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf")
    fig.savefig(OUT / f"{name}.png", dpi=200)
    plt.close(fig)


def pm(v, d=2):
    return f"{mean(v):.{d}f} +- {stdev(v):.{d}f}"


# ---- Fig. 1(a,b) and Fig. 2: accuracy ----
runs = {m: [rows(f"runs/{m}_lr0.1_seed{s}/metrics.csv") for s in SEEDS] for m in STYLE}
fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.5))
for ax, key, models, title, xmax in (
        (axes[0], "train_accuracy", ("without_bn", "with_bn"), "(a) Training", 15000),
        (axes[1], "test_accuracy", ("without_bn", "with_bn"), "(b) Test", 15000),
        (axes[2], "train_accuracy", tuple(STYLE), "(c) Training, noisy BatchNorm", 6000)):
    for m in models:
        x = [int(r["step"]) for r in runs[m][0]]
        band(ax, x, [[float(r[key]) for r in run] for run in runs[m]], m)
    ax.set(title=title, xlabel="Training step", xlim=(0, xmax), ylim=(0, 102))
    ax.set_xticks(np.linspace(0, xmax, 4))
    ax.legend(loc="lower right", fontsize=7.5)
axes[0].set_ylabel("Accuracy (%)")
fig.tight_layout()
save(fig, "accuracy")

print("Accuracy")
for m in STYLE:
    last10 = [mean(float(r["test_accuracy"]) for r in run[-10:]) for run in runs[m]]
    at = lambda st: [float(r["train_accuracy"]) for run in runs[m] for r in run if int(r["step"]) == st]
    first80 = [next(int(r["step"]) for r in run if float(r["train_accuracy"]) >= 80) for run in runs[m]]
    print(f"  {m}: last10 test {pm(last10)} | final test {pm([float(r[-1]['test_accuracy']) for r in runs[m]])}"
          f" | train@2000 {pm(at(2000))} | train@15000 {pm(at(15000))} | first>=80% {pm(first80, 0)}")

# ---- Fig. 1(c): activation distribution, layer 3 ----
act = [rows(f"figure1c/lr0.1_seed{s}/activation_percentiles_pre_bn.csv") for s in SEEDS]
fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.4), sharey=True)
for ax, m in zip(axes, ("without_bn", "with_bn")):
    sel = [[r for r in a if r["model"] == m and r["layer"] == "3"] for a in act]
    x = [int(r["step"]) for r in sel[0]]
    q = {k: np.mean([[float(r[k]) for r in s] for s in sel], axis=0)
         for k in ("p5", "p25", "p50", "p75", "p95", "mean")}
    c = STYLE[m][1]
    ax.fill_between(x, q["p5"], q["p95"], color=c, alpha=0.18, lw=0, label="5–95 percentile")
    ax.fill_between(x, q["p25"], q["p75"], color=c, alpha=0.40, lw=0, label="25–75 percentile")
    ax.plot(x, q["p50"], color=c, lw=1.6, label="median")
    ax.plot(x, q["mean"], color="black", ls="--", lw=1.1, label="mean")
    ax.set(title=STYLE[m][0], xlabel="Training step", xlim=(0, 15000), ylim=(-4.2, 3.6))
    ax.set_xticks([0, 5000, 10000, 15000])
    ax.legend(fontsize=7, ncol=2, loc="upper left")
axes[0].set_ylabel("Activation value")
fig.tight_layout()
save(fig, "activations")
print("Activations, conv layer 3 (mean, std)")
for m in ("without_bn", "with_bn"):
    for st in ("0", "15000"):
        v = [r for a in act for r in a if r["model"] == m and r["layer"] == "3" and r["step"] == st]
        print(f"  {m} step {st}: mean {pm([float(r['mean']) for r in v])}, std {pm([float(r['std']) for r in v])}")

# ---- Fig. 3: ICS ----
ics = [rows(f"figure3/lr0.1_seed{s}/ics.csv") for s in SEEDS]
fig, axes = plt.subplots(2, 2, figsize=(6.6, 3.9), sharex=True)
for i, layer in enumerate(("5", "8")):
    for j, (key, lab) in enumerate((("relative_l2_difference", "Relative $\\ell_2$ difference"),
                                    ("cosine", "Cosine similarity"))):
        ax = axes[i, j]
        for m in ("without_bn", "with_bn"):
            sel = [[r for r in a if r["model"] == m and r["layer"] == layer] for a in ics]
            band(ax, [int(r["step"]) for r in sel[0]], [[float(r[key]) for r in s] for s in sel], m)
        ax.set(title=f"Conv layer {layer} (ideal {1 if j else 0})", ylabel=lab, xlim=(0, 15000))
        ax.set_xticks([0, 5000, 10000, 15000])
        if i:
            ax.set_xlabel("Training step")
axes[0, 1].legend(fontsize=7.5)
fig.tight_layout()
save(fig, "ics")
print("ICS, mean over steps 500-5000")
for layer in range(2, 11):
    line = []
    for key in ("relative_l2_difference", "cosine"):
        for m in ("without_bn", "with_bn"):
            line.append(f"{key[:3]} {m} " + pm([mean(float(r[key]) for r in a if r["model"] == m
                        and int(r["layer"]) == layer and 500 <= int(r["step"]) <= 5000) for a in ics]))
    print(f"  layer {layer}: " + " | ".join(line))

# ---- Fig. 4: landscape ----
f4 = [rows(f"figure4/lr0.1_seed{s}/figure4_summary.csv") for s in SEEDS]
fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.5))
for m in ("without_bn", "with_bn"):
    sel = [[r for r in a if r["model"] == m] for a in f4]
    x = [int(r["step"]) for r in sel[0]]
    get = lambda k: np.mean([[float(r[k]) for r in s] for s in sel], axis=0)
    label, c, ls = STYLE[m]
    for ax, k in ((axes[0], "loss"), (axes[1], "grad_change")):
        ax.fill_between(x, get(k + "_min"), get(k + "_max"), color=c, alpha=0.35, lw=0, label=label)
        ax.plot(x, get(k + "_max"), color=c, ls=ls, lw=1.0)
    band(axes[2], x, [[float(r["beta_max"]) for r in s] for s in sel], m)
for ax, t, y in zip(axes, ("(a) Loss landscape", "(b) Gradient predictiveness", "(c) Effective $\\beta$-smoothness"),
                    ("Loss", "$\\ell_2$ change of gradient", "max $\\|\\Delta g\\| / \\|\\Delta\\theta\\|$")):
    ax.set(title=t, ylabel=y, xlabel="Training step", xlim=(0, 15000))
    ax.set_xticks([0, 5000, 10000, 15000])
    ax.axvspan(500, 5000, color="0.5", alpha=0.10, lw=0)
axes[0].set_yscale("log")
axes[1].set_ylim(0, 30)
axes[0].legend(fontsize=7.5)
fig.tight_layout()
save(fig, "landscape")


def f4_stats(select):
    for m in ("without_bn", "with_bn"):
        out = defaultdict(list)
        n = []
        for a in f4:
            sel = [r for r in a if r["model"] == m and select(r)]
            n.append(len(sel))
            out["loss range"].append(mean(float(r["loss_max"]) - float(r["loss_min"]) for r in sel))
            out["grad change"].append(mean(float(r["grad_change_max"]) for r in sel))
            out["beta"].append(mean(float(r["beta_max"]) for r in sel))
        print(f"  {m} (snapshots per seed {n}): " + ", ".join(f"{k} {pm(v)}" for k, v in out.items()))

print("Landscape, steps 500-5000")
f4_stats(lambda r: 500 <= int(r["step"]) <= 5000)
print("Landscape, snapshots with batch loss in [0.1, 1), step >= 500")
f4_stats(lambda r: int(r["step"]) >= 500 and 0.1 <= float(r["loss_at_step"]) < 1)
