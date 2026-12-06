"""Figure 4: optimization landscape of VGG with and without BatchNorm
(Santurkar et al. 2018, "How Does Batch Normalization Help Optimization?").

No training happens here. For every saved snapshot (step 0, 500, ...,
15000) we load the weights and, at that point of training:

  1. compute the loss L and the gradient g on the training batch of
     that step,
  2. move along the gradient, theta' = theta - eta * g, for several
     step lengths eta in [1/2, 4] x learning rate (Appendix A.2.2; with
     lr = 0.1 this is [0.05, 0.4], the cap given in the Fig. 4 caption),
  3. at every theta' record
        loss            L(theta')                       -> Fig. 4(a)
        grad change     ||g(theta') - g||_2             -> Fig. 4(b)
        beta            ||g(theta') - g|| / ||eta * g|| -> Fig. 4(c)
  4. the model weights are put back before the next eta.

Fig. 4(a) and (b) shade the min..max range over eta at every step.
Fig. 4(c) plots the "effective" beta-smoothness: the maximum of beta
over eta.

BatchNorm: the measurement runs in train mode, so BatchNorm uses the
statistics of the batch, as it did during training. Every forward pass
in train mode also updates running_mean / running_var /
num_batches_tracked, so we copy those buffers before the measurement
and restore them afterwards. The snapshot on disk is never modified.

Run from the repository root:
    python -m final_reproduction.experiments.figure4

On Colab, with snapshots on Drive:
    python -m final_reproduction.experiments.figure4 \
        --results-root /content/drive/MyDrive/BatchNorm_Reproduction/runs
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

# Must match train_figure1.py.
SEED = 42
BATCH_SIZE = 128

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# =========================================
# RUNS AND SNAPSHOTS
# =========================================

def get_run_dir(results_root, model_name, lr, seed):
    """Same folder layout as train_figure1.py."""
    if seed == 42 and lr == 0.1 and model_name in ("with_bn", "without_bn"):
        return results_root / model_name
    return results_root / "runs" / f"{model_name}_lr{lr}_seed{seed}"


def list_snapshots(run_dir):
    ckpt_dir = run_dir / "checkpoints"
    snapshots = sorted(ckpt_dir.glob("step_*.pt"))
    if not snapshots:
        raise FileNotFoundError(f"No snapshots in {ckpt_dir}")
    return [(int(p.stem.split("_")[1]), p) for p in snapshots]


def build_model(model_name):
    use_bn = model_name in ("with_bn", "noisy_bn")
    noisy_bn = model_name == "noisy_bn"
    return VGGA(use_batchnorm=use_bn, noisy_bn=noisy_bn).to(DEVICE)


def initial_model(model_name, seed):
    """Step 0. train_figure1.py calls set_seed() and then builds the
    model, so the same seed gives exactly the same starting weights."""
    torch.manual_seed(seed)
    return build_model(model_name)


def load_snapshot(path, model_name):
    model = build_model(model_name)
    # Only load checkpoints created by this project.
    state = torch.load(path, map_location="cpu", weights_only=False)
    model.load_state_dict(state["model"])
    return model, state


# =========================================
# BATCH OF A TRAINING STEP
# =========================================

def load_train_data():
    return datasets.CIFAR10(
        root=str(DATA_ROOT), train=True, download=True,
        transform=transforms.ToTensor(),
    )


def make_batch(train_data, indices):
    batch = [train_data[i] for i in indices]
    images = torch.stack([item[0] for item in batch]).to(DEVICE)
    labels = torch.tensor([item[1] for item in batch],
                          dtype=torch.long, device=DEVICE)
    return images, labels


def step_batch_indices(state, seed, n_train):
    """Indices of the training batch used at the snapshot's step.

    A snapshot is saved right after optimizer.step(), so `position`
    points just past the batch of that step. Batches start at multiples
    of BATCH_SIZE inside the epoch's `order`. For step 0 (no snapshot)
    we use the first batch of training, rebuilt from the seed.
    """
    if state is None:
        generator = torch.Generator()
        generator.manual_seed(seed)
        order = torch.randperm(n_train, generator=generator)
        return order[:BATCH_SIZE].tolist()

    order = state["order"]
    position = state["position"]
    start = ((position - 1) // BATCH_SIZE) * BATCH_SIZE
    return order[start:position].tolist()


def fixed_batch_indices(seed, n_train):
    generator = torch.Generator().manual_seed(seed + 1)
    return torch.randperm(n_train, generator=generator)[:BATCH_SIZE].tolist()


# =========================================
# MEASUREMENT
# =========================================

def bn_buffers(model):
    """Copies of running_mean / running_var / num_batches_tracked."""
    return {
        name: buf.detach().clone()
        for name, buf in model.named_buffers()
    }


@torch.no_grad()
def restore_buffers(model, saved):
    for name, buf in model.named_buffers():
        buf.copy_(saved[name])


def loss_and_grad(model, criterion, images, labels):
    """Loss and flat gradient vector at the current weights."""
    model.zero_grad(set_to_none=True)
    loss = criterion(model(images), labels)
    loss.backward()
    grad = torch.cat([
        (p.grad if p.grad is not None else torch.zeros_like(p)).flatten()
        for p in model.parameters()
    ]).detach().clone()
    model.zero_grad(set_to_none=True)
    return loss.item(), grad


@torch.no_grad()
def set_params(model, flat):
    torch.nn.utils.vector_to_parameters(flat, model.parameters())


def measure(model, images, labels, etas):
    """One point of Figure 4: walk along the gradient at this snapshot."""
    criterion = nn.CrossEntropyLoss()

    # Train mode, as during training: BatchNorm uses batch statistics.
    model.train()
    saved_buffers = bn_buffers(model)
    theta = torch.nn.utils.parameters_to_vector(model.parameters()).detach().clone()

    # The same random noise for every forward pass (only matters for
    # noisy_bn), so that differences come from the weights only.
    rng_state = torch.get_rng_state()
    cuda_rng = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None

    def reset_rng():
        torch.set_rng_state(rng_state)
        if cuda_rng is not None:
            torch.cuda.set_rng_state_all(cuda_rng)

    try:
        reset_rng()
        loss0, g0 = loss_and_grad(model, criterion, images, labels)
        restore_buffers(model, saved_buffers)
        g0_norm = g0.norm().item()

        rows = []
        for eta in etas:
            set_params(model, theta - eta * g0)
            reset_rng()
            loss, g = loss_and_grad(model, criterion, images, labels)
            restore_buffers(model, saved_buffers)

            grad_change = (g - g0).norm().item()
            distance = eta * g0_norm
            rows.append({
                "eta": eta,
                "loss": loss,
                "grad_change": grad_change,
                "beta": grad_change / distance if distance > 0 else float("nan"),
            })
    finally:
        # Put the snapshot back exactly as it was loaded.
        set_params(model, theta)
        restore_buffers(model, saved_buffers)

    return loss0, g0_norm, rows


# =========================================
# PLOT
# =========================================

LABELS = {
    "with_bn": "Standard + BatchNorm",
    "without_bn": "Standard",
    "noisy_bn": "Standard + \"Noisy\" BatchNorm",
}
COLORS = {"with_bn": "tab:red", "without_bn": "tab:blue", "noisy_bn": "tab:green"}


def plot(summary, models, out_dir, lr, seed):
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    panels = [
        (axes[0], "loss", "(a) loss landscape", "Loss", True),
        (axes[1], "grad_change", "(b) gradient predictiveness",
         "ℓ2 change in gradient", True),
        (axes[2], "beta_max", "(c) \"effective\" β-smoothness",
         "max ||Δg|| / ||Δθ||", False),
    ]
    for ax, key, title, ylabel, shaded in panels:
        for name in models:
            r = [x for x in summary if x["model"] == name]
            steps = [x["step"] for x in r]
            color = COLORS.get(name)
            if shaded:
                ax.fill_between(steps, [x[f"{key}_min"] for x in r],
                                [x[f"{key}_max"] for x in r],
                                color=color, alpha=0.3, label=LABELS[name])
            else:
                ax.plot(steps, [x[key] for x in r], color=color,
                        label=LABELS[name])
        ax.set_title(title)
        ax.set_xlabel("Steps")
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.3)
    axes[0].set_yscale("log")
    axes[0].legend()
    fig.suptitle(f"VGG, lr = {lr}, seed = {seed}")
    fig.tight_layout()
    path = out_dir / "figure4.png"
    fig.savefig(path, dpi=200)
    plt.close(fig)
    print("Saved:", path)


# =========================================
# MAIN
# =========================================

def write_csv(path, rows):
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print("Saved:", path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+",
                        default=["with_bn", "without_bn"],
                        choices=["with_bn", "without_bn", "noisy_bn"])
    parser.add_argument("--lr", type=float, default=0.1,
                        help="learning rate of the runs to measure")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--results-root", type=Path, default=RESULTS_ROOT,
                        help="folder that contains with_bn/, without_bn/, "
                             "runs/ (e.g. the Drive folder on Colab)")
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--num-etas", type=int, default=8,
                        help="number of step lengths in [eta-min, eta-max] x lr")
    parser.add_argument("--eta-min", type=float, default=0.5)
    parser.add_argument("--eta-max", type=float, default=4.0)
    parser.add_argument("--batch", choices=["step", "fixed"], default="step",
                        help="step: the training batch of that step "
                             "(rebuilt from the snapshot); fixed: the same "
                             "batch for every snapshot")
    args = parser.parse_args()

    out_dir = args.out_dir or (args.results_root / "figure4"
                               / f"lr{args.lr}_seed{args.seed}")
    out_dir.mkdir(parents=True, exist_ok=True)

    etas = (np.linspace(args.eta_min, args.eta_max, args.num_etas)
            * args.lr).tolist()
    print("Device:", DEVICE)
    print("Step lengths (eta):", [round(e, 4) for e in etas])

    train_data = load_train_data()
    n_train = len(train_data)
    raw_rows, summary = [], []

    for name in args.models:
        if name == "noisy_bn":
            print("Note: noisy_bn adds random noise in train mode; the same "
                  "noise is reused for every eta at a step.")
        run_dir = get_run_dir(args.results_root, name, args.lr, args.seed)
        entries = [(0, None)] + list_snapshots(run_dir)
        print(f"{name}: {len(entries)} points from {run_dir}", flush=True)

        for step, path in entries:
            if path is None:
                model, state = initial_model(name, args.seed), None
            else:
                model, state = load_snapshot(path, name)
                cfg = state.get("config", {})
                if (cfg.get("learning_rate") != args.lr
                        or cfg.get("seed") != args.seed):
                    raise ValueError(f"{path}: config {cfg} does not match "
                                     f"lr={args.lr}, seed={args.seed}")

            if args.batch == "step":
                indices = step_batch_indices(state, args.seed, n_train)
            else:
                indices = fixed_batch_indices(args.seed, n_train)
            images, labels = make_batch(train_data, indices)

            loss0, g0_norm, rows = measure(model, images, labels, etas)

            for r in rows:
                raw_rows.append({"model": name, "step": step,
                                 "loss_at_step": loss0,
                                 "grad_norm": g0_norm, **r})

            losses = [r["loss"] for r in rows]
            changes = [r["grad_change"] for r in rows]
            betas = [r["beta"] for r in rows]
            summary.append({
                "model": name, "step": step,
                "loss_at_step": loss0, "grad_norm": g0_norm,
                "loss_min": min(losses), "loss_max": max(losses),
                "grad_change_min": min(changes),
                "grad_change_max": max(changes),
                "beta_max": max(betas),
            })
            print(f"{name} step {step}: loss {loss0:.4f} | "
                  f"loss range [{min(losses):.4f}, {max(losses):.4f}] | "
                  f"max Δg {max(changes):.4f} | beta {max(betas):.4f}",
                  flush=True)
            del model

    write_csv(out_dir / "figure4_raw.csv", raw_rows)
    write_csv(out_dir / "figure4_summary.csv", summary)
    plot(summary, args.models, out_dir, args.lr, args.seed)


if __name__ == "__main__":
    main()
