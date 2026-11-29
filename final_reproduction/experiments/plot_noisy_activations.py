"""Reproduce the activation-distribution panels of Figure 2 from snapshots."""

import argparse
import csv
from math import isfinite
from pathlib import Path

import numpy as np
import torch
from numpy.core.multiarray import _reconstruct
from torch import nn
from torchvision import datasets, transforms

from final_reproduction.experiments.summarize_runs import MODELS, RESULTS
from final_reproduction.experiments.train_figure1 import (
    BATCH_SIZE,
    DATA_ROOT,
    DEVICE,
    SNAPSHOT_EVERY,
)
from final_reproduction.models.vgg import VGGA

from matplotlib import pyplot as plt
from matplotlib.ticker import FuncFormatter

LAYERS = (2, 5, 8)
PROBE_SEED = 2026


def snapshot_paths(root, seed, lr, steps):
    snapshots = {
        model: [
            root / f"{model}_lr{lr}_seed{seed}" / "checkpoints" / f"step_{step:06d}.pt"
            for step in steps[1:]
        ]
        for model in MODELS
    }
    missing = [path for paths in snapshots.values() for path in paths if not path.is_file()]
    if missing:
        raise ValueError(f"{len(missing)} snapshots missing. First missing file: {missing[0]}")
    return snapshots


def probe_images():
    dataset = datasets.CIFAR10(
        str(DATA_ROOT), train=True, download=True, transform=transforms.ToTensor()
    )
    generator = torch.Generator().manual_seed(PROBE_SEED)
    indices = torch.randperm(len(dataset), generator=generator)[:BATCH_SIZE]
    return torch.stack([dataset[index][0] for index in indices.tolist()]).to(DEVICE)


def build_model(model_name, seed, lr, step, path):
    torch.manual_seed(seed)
    use_bn = model_name != "without_bn"
    noisy_bn = model_name == "noisy_bn"
    model = VGGA(use_batchnorm=use_bn, noisy_bn=noisy_bn)
    if path is not None:
        # Training checkpoints also hold NumPy's MT19937 RNG state.
        numpy_rng_types = [
            (_reconstruct, "numpy.core.multiarray._reconstruct"),
            (_reconstruct, "numpy._core.multiarray._reconstruct"),
            np.ndarray, np.dtype, type(np.dtype("uint32")),
        ]
        with torch.serialization.safe_globals(numpy_rng_types):
            state = torch.load(path, map_location="cpu", weights_only=True)
        config = state["config"]
        if (state["step"], config["seed"], config["learning_rate"],
                config["use_bn"], config.get("noisy_bn", False)) != (
                step, seed, lr, use_bn, noisy_bn):
            raise ValueError(f"{path}: checkpoint configuration does not match the requested run")
        model.load_state_dict(state["model"])
    return model.to(DEVICE).train()


@torch.no_grad()
def capture_activations(model, images, channels, step):
    """Capture one fixed channel per layer, across images and spatial positions."""
    relus = [module for module in model.features if isinstance(module, nn.ReLU)]
    values = {}

    def capture(layer, channel):
        def hook(module, inputs):
            # ReLU is in-place. Copy the selected activations before it runs.
            values[layer] = inputs[0][:, channel].detach().to("cpu", copy=True).numpy().ravel()
        return hook

    hooks = [
        relus[layer - 1].register_forward_pre_hook(capture(layer, channel))
        for layer, channel in channels.items()
    ]
    try:
        torch.manual_seed(PROBE_SEED + step)
        model(images)
    finally:
        for hook in hooks:
            hook.remove()
    if any(not np.isfinite(values[layer]).all() for layer in channels):
        raise ValueError(f"Non-finite activations at step {step}")
    return values


def write_activation_outputs(samples, channels, seed, lr, steps, out):
    path = out / "figure2_activation_stats.csv"
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(["model", "seed", "lr", "layer", "channel", "step", "mean",
                         "activation_std", "p05", "median", "p95"])
        for model, captured in samples.items():
            for step, layers in zip(steps, captured):
                for layer, values in layers.items():
                    percentiles = np.percentile(values, [5, 50, 95])
                    writer.writerow([model, seed, lr, layer, channels[layer], step,
                                     values.mean(), values.std(), *percentiles])

    fig, axes = plt.subplots(len(LAYERS), len(MODELS), figsize=(10.5, 7.2),
                             sharex=True, sharey="row", layout="constrained")
    fig.suptitle(f"Figure 2 · Activation distributions during training\n"
                 f"CIFAR-10 · LR {lr} · Seed {seed} · One channel per layer")
    for row, layer in enumerate(LAYERS):
        for col, (model, (label, color, _)) in enumerate(MODELS.items()):
            ax = axes[row, col]
            values = [layers[layer] for layers in samples[model]]
            p05, p25, p50, p75, p95 = np.array([
                np.percentile(sample, [5, 25, 50, 75, 95]) for sample in values
            ]).T
            ax.fill_between(steps, p05, p95, color=color, alpha=0.18)
            ax.fill_between(steps, p25, p75, color=color, alpha=0.35)
            ax.plot(steps, p50, color=color, linewidth=1.5)
            ax.set_xlim(0, steps[-1])
            ax.grid(axis="y", alpha=0.2)
            ax.set_axisbelow(True)
            ax.spines[["top", "right"]].set_visible(False)
            if row == 0:
                ax.set_title(label)
            if col == 0:
                ax.set_ylabel(f"Conv {layer}\nActivation")
            if row == len(LAYERS) - 1:
                ax.set_xlabel("Training step")
                ax.set_xticks(np.linspace(0, steps[-1], 4))
                ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:,.0f}"))
    fig.supxlabel("Lines show medians. Shading shows the 25–75% and 5–95% ranges.",
                  fontsize=10)
    fig.savefig(out / "figure2_activations.png", dpi=200)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-root", type=Path, default=RESULTS / "runs")
    parser.add_argument("--out", type=Path, default=RESULTS / "multi_seed")
    parser.add_argument("--seed", type=int, default=2)
    parser.add_argument("--lr", type=float, default=0.1)
    parser.add_argument("--steps", type=int, default=15000)
    parser.add_argument("--snapshot-every", type=int, default=SNAPSHOT_EVERY,
                        help="Use every Nth step from the saved snapshots.")
    args = parser.parse_args()
    if args.seed < 0 or not isfinite(args.lr) or args.lr <= 0:
        parser.error("--seed must be nonnegative and --lr must be positive and finite")
    interval = args.snapshot_every
    if interval < SNAPSHOT_EVERY or interval % SNAPSHOT_EVERY:
        parser.error(f"--snapshot-every must be a positive multiple of {SNAPSHOT_EVERY}")
    if args.steps < interval or args.steps % interval:
        parser.error("--steps must be a positive multiple of --snapshot-every")
    steps = list(range(0, args.steps + 1, interval))
    try:
        snapshots = snapshot_paths(args.runs_root, args.seed, args.lr, steps)
    except ValueError as error:
        parser.exit(2, f"{error}\n")

    images = probe_images()
    generator = np.random.default_rng(PROBE_SEED)
    convs = [module for module in VGGA().features if isinstance(module, nn.Conv2d)]
    channels = {layer: generator.integers(convs[layer - 1].out_channels) for layer in LAYERS}
    samples = {model: [] for model in MODELS}
    for name, paths in snapshots.items():
        for step, path in zip(steps, [None, *paths]):
            model = build_model(name, args.seed, args.lr, step, path)
            samples[name].append(capture_activations(model, images, channels, step))
        print(f"Measured {name} at {len(steps)} checkpoints (including initialization).")
    args.out.mkdir(parents=True, exist_ok=True)
    write_activation_outputs(samples, channels, args.seed, args.lr, steps, args.out)
    print(f"Saved activation figure and statistics to {args.out}")


if __name__ == "__main__":
    main()
