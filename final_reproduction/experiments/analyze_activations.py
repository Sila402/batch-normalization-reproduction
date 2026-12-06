"""Figure 1(c): how the input distribution of a layer changes during
training, with and without BatchNorm.

No training happens here. For every saved snapshot (step 0, 500, ...,
15000) we load the weights, run one fixed batch of training images
through the network and record the activations of a chosen conv layer.
We then save percentiles of those activations to a CSV and plot them
over training steps, as in Santurkar et al. (2018), Fig. 1(c).

Which tensor? The paper only says "sampled activations of a given
layer". We use the output of the conv layer, i.e. the value *before*
BatchNorm in the BN network and before the ReLU in the standard
network (--point pre_bn, default). This is the distribution that BN
receives and that "internal covariate shift" is about; the output of a
BN layer is normalized by construction, so measuring after BN would
look stable regardless of training. This choice is our interpretation.
--point conv_input measures the tensor entering the conv layer instead
(after BN/ReLU/pooling of the previous layer).

We also report the fraction of "dead" channels after the ReLU of the
same layer: channels that are exactly zero for all images and positions.

Run from the repository root:
    python -m final_reproduction.experiments.analyze_activations
"""

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn
from torchvision import datasets, transforms

from final_reproduction.models.vgg import VGGA

ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = ROOT.parent / "data"
RESULTS_ROOT = ROOT / "results"
OUTPUT_DIR = RESULTS_ROOT / "figure1c"
POINT_LABELS = {
    "pre_bn": "conv output (before BN / ReLU)",
    "conv_input": "conv input (after BN, ReLU, pooling)",
}

# Fixed seed for choosing images/batches, so every training seed
# is measured on the same data.
DATA_SEED = 42
NUM_IMAGES = 1000
PERCENTILES = [5, 25, 50, 75, 95]

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def fixed_batch():
    """The same NUM_IMAGES training images for every snapshot."""
    data = datasets.CIFAR10(
        root=str(DATA_ROOT), train=True, download=True,
        transform=transforms.ToTensor(),
    )
    generator = torch.Generator().manual_seed(DATA_SEED)
    indices = torch.randperm(len(data), generator=generator)[:NUM_IMAGES]
    images = torch.stack([data[i][0] for i in indices.tolist()])
    return images.to(DEVICE)


def initial_model(use_bn, seed):
    """Step 0. train_figure1.py calls set_seed() and then builds the
    model, so the same seed gives exactly the same starting weights."""
    torch.manual_seed(seed)
    return VGGA(use_batchnorm=use_bn).to(DEVICE)


def load_snapshot(path, use_bn):
    model = VGGA(use_batchnorm=use_bn).to(DEVICE)
    state = torch.load(path, map_location=DEVICE, weights_only=False)
    model.load_state_dict(state["model"])
    return model


@torch.no_grad()
def layer_activations(model, images, layer, point):
    """Activations of conv layer number `layer` (1-based).

    point = "pre_bn":     output of the k-th Conv2d (forward hook).
    point = "conv_input": tensor entering the k-th Conv2d (pre-hook).

    Also returns the fraction of channels of the k-th ReLU output that
    are zero for every image and position ("dead" on this batch).
    """
    convs = [m for m in model.features if isinstance(m, nn.Conv2d)]
    relus = [m for m in model.features if isinstance(m, nn.ReLU)]
    captured = {}

    def conv_output_hook(module, inputs, output):
        captured["x"] = output.detach().flatten().cpu()

    def conv_input_hook(module, inputs):
        captured["x"] = inputs[0].detach().flatten().cpu()

    def relu_hook(module, inputs, output):
        # Channel is dead if its maximum over images and positions is 0.
        per_channel_max = output.detach().amax(dim=(0, 2, 3))
        captured["dead"] = (per_channel_max <= 0).float().mean().item()

    if point == "pre_bn":
        h1 = convs[layer - 1].register_forward_hook(conv_output_hook)
    else:
        h1 = convs[layer - 1].register_forward_pre_hook(conv_input_hook)
    h2 = relus[layer - 1].register_forward_hook(relu_hook)

    # Train mode: BatchNorm uses the statistics of this batch, as it
    # does during training. The model is thrown away afterwards, so the
    # running_mean / running_var updates do not matter.
    model.train()
    model(images)
    h1.remove()
    h2.remove()
    return captured["x"].numpy(), captured["dead"]


def get_run_dir(results_root, model_name, lr, seed):
    """Same folder layout as train_figure1.py and figure4.py.

    Seed 42 / LR 0.1 lives in results/with_bn and results/without_bn.
    Every other run lives in <results_root>/runs/<model>_lr<lr>_seed<seed>.
    On Colab, pass the parent of the Drive `runs` folder as results_root.
    """
    if seed == 42 and lr == 0.1:
        return results_root / model_name
    return results_root / "runs" / f"{model_name}_lr{lr}_seed{seed}"


def default_out_dir(results_root, lr, seed):
    """Seed 42 keeps its original output folder; other seeds get their own."""
    if seed == 42 and lr == 0.1:
        return OUTPUT_DIR
    return results_root / OUTPUT_DIR.name / f"lr{lr}_seed{seed}"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--layers", type=int, nargs="+", default=[3, 6])
    parser.add_argument("--point", choices=list(POINT_LABELS),
                        default="pre_bn")
    parser.add_argument("--seed", type=int, default=42,
                        help="Training seed of the runs to analyse.")
    parser.add_argument("--results-root", type=Path, default=RESULTS_ROOT,
                        help="Folder that contains runs/ (on Colab: "
                             "/content/drive/MyDrive/BatchNorm_Reproduction).")
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--lr", type=float, default=0.1,
                        help="Learning rate of the runs (folder name only).")
    args = parser.parse_args()
    out_dir = args.out_dir or default_out_dir(
        args.results_root, args.lr, args.seed)

    out_dir.mkdir(parents=True, exist_ok=True)
    print("Seed:", args.seed, "| output:", out_dir, flush=True)
    images = fixed_batch()
    rows = []

    for name, use_bn in [("with_bn", True), ("without_bn", False)]:
        ckpt_dir = get_run_dir(
            args.results_root, name, args.lr, args.seed) / "checkpoints"
        snapshots = sorted(ckpt_dir.glob("step_*.pt"))
        if not snapshots:
            raise FileNotFoundError(f"No snapshots in {ckpt_dir}")

        entries = [(0, None)] + [
            (int(p.stem.split("_")[1]), p) for p in snapshots
        ]

        for step, path in entries:
            model = (initial_model(use_bn, args.seed) if path is None
                     else load_snapshot(path, use_bn))
            for layer in args.layers:
                acts, dead = layer_activations(
                    model, images, layer, args.point)
                values = np.percentile(acts, PERCENTILES)
                rows.append({
                    "model": name, "point": args.point,
                    "layer": layer, "step": step,
                    "dead_channel_fraction": dead,
                    "mean": float(acts.mean()), "std": float(acts.std()),
                    **{f"p{p}": float(v) for p, v in zip(PERCENTILES, values)},
                })
            print(f"{name} step {step} done", flush=True)
            del model

    csv_path = out_dir / f"activation_percentiles_{args.point}.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print("Saved:", csv_path)

    # One figure per layer: left = with BN, right = without BN.
    for layer in args.layers:
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
        for ax, name, title in [
            (axes[0], "with_bn", "Standard + BatchNorm"),
            (axes[1], "without_bn", "Standard"),
        ]:
            r = [x for x in rows if x["model"] == name and x["layer"] == layer]
            steps = [x["step"] for x in r]
            ax.fill_between(steps, [x["p5"] for x in r],
                            [x["p95"] for x in r], alpha=0.2,
                            color="tab:blue", label="5–95 percentile")
            ax.fill_between(steps, [x["p25"] for x in r],
                            [x["p75"] for x in r], alpha=0.4,
                            color="tab:blue", label="25–75 percentile")
            ax.plot(steps, [x["p50"] for x in r], color="tab:blue",
                    label="median")
            ax.plot(steps, [x["mean"] for x in r], color="black",
                    linestyle="--", label="mean")
            ax.set_title(f"{title}: conv layer {layer}")
            ax.set_xlabel("Training steps")
            ax.grid(alpha=0.3)
        axes[0].set_ylabel("Activation value")
        axes[1].legend()
        fig.suptitle(POINT_LABELS[args.point])
        fig.tight_layout()
        path = out_dir / f"layer{layer}_{args.point}_distribution.png"
        fig.savefig(path, dpi=200)
        plt.close(fig)
        print("Saved:", path)


if __name__ == "__main__":
    main()
