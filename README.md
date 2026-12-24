# Reproduction of "How Does Batch Normalization Help Optimization?"

A PyTorch-based reproduction of selected experiments from the NeurIPS 2018 paper **"How Does Batch Normalization Help Optimization?"** by Shibani Santurkar, Dimitris Tsipras, Andrew Ilyas, and Aleksander Madry.

## 1. Project Overview

Batch Normalization (BatchNorm) is a widely used technique in deep learning that can improve the training behavior of neural networks.

While BatchNorm was originally introduced to address internal covariate shift, Santurkar et al. (2018) investigate an alternative explanation: BatchNorm improves optimization by making the optimization landscape smoother and gradients more predictable.

The goal of this project is to reproduce selected experiments from the paper and investigate how Batch Normalization affects neural network training.

Specifically, we compare neural networks trained **with and without Batch Normalization**, focusing on:

- Training loss and convergence behavior
- Training and test accuracy
- Sensitivity to different learning rates
- Gradient behavior and optimization stability

The project uses PyTorch and the CIFAR-10 dataset to conduct controlled experiments.

## 2. Original Paper

**Title:** How Does Batch Normalization Help Optimization?

**Authors:** Shibani Santurkar, Dimitris Tsipras, Andrew Ilyas, Aleksander Madry

**Conference:** Advances in Neural Information Processing Systems (NeurIPS), 2018

**Paper:** https://arxiv.org/abs/1805.11604

### Research Question

Why does Batch Normalization improve neural network training?

The paper argues that the benefits of BatchNorm are closely related to optimization: smoother loss landscapes and more predictable gradients can make gradient-based training more effective.

### Reproduction Objectives

This project aims to:

1. Compare the convergence of models with and without BatchNorm.
2. Evaluate the effect of BatchNorm on training and test accuracy.
3. Investigate sensitivity to different learning rates.
4. Examine gradient behavior to better understand optimization stability.
5. Compare experimental observations with the findings reported in the original paper.

The reproduction focuses on selected experiments rather than a complete replication of every result in the paper.

**Project status:** All planned experiments are complete.

| Paper figure | What we measure | Seeds | Results |
|---|---|---|---|
| Fig. 1(a–b) | Training and test accuracy, with and without BatchNorm | 0, 1, 2 (+ 42) | [`results/multi_seed/`](final_reproduction/results/multi_seed/) |
| Fig. 1(c) | Activation distribution of a conv layer during training | 42, 0, 1, 2 | [`results/figure1c/`](final_reproduction/results/figure1c/) (seeds 0–2 in `lr0.1_seed{0,1,2}/`) |
| Fig. 2 | Training with "noisy" BatchNorm (injected distribution shift) | 0, 1, 2 | [`results/multi_seed/`](final_reproduction/results/multi_seed/), [`results/figure2/`](final_reproduction/results/figure2/) |
| Fig. 3 | Internal covariate shift (Definition 2.1) | 42, 0, 1, 2 | [`results/figure3/`](final_reproduction/results/figure3/) (seeds 0–2 in `lr0.1_seed{0,1,2}/`) |
| Fig. 4 | Loss landscape, gradient predictiveness, β-smoothness | 0, 1, 2, 42 | [`results/figure4/`](final_reproduction/results/figure4/), mean over seeds in [`lr0.1_mean/`](final_reproduction/results/figure4/lr0.1_mean/) |
| (extra) | Learning-rate sensitivity, 500 steps | 42 | [`results/lr_sensitivity/`](final_reproduction/results/lr_sensitivity/) |

## Results compared with the paper

| Claim / quantity | Paper | This reproduction |
|---|---|---|
| Test accuracy with BatchNorm (Fig. 1) | 83% | 82.5 ± 0.8% (seeds 0–2, mean of the last 10 evaluations) |
| Test accuracy without BatchNorm (Fig. 1) | 80% | 74.6 ± 0.5% (see differences 1–2 below) |
| Noisy BatchNorm trains about as fast as BatchNorm (Fig. 2) | Yes | Yes: training accuracy at step 2,000 is 86.9% (BN), 81.8% (noisy BN), 54.7% (standard), mean of seeds 0–2 |
| BatchNorm does not reduce internal covariate shift (Fig. 3) | Yes | Yes, no consistent reduction (seeds 42, 0, 1, 2). Mean cosine between G and G′ over steps 500–5,000, BN vs. standard: conv layer 5 0.37 vs. 0.68 (seed 42), 0.34 vs. 0.55 (seed 0), 0.40 vs. 0.54 (seed 1), 0.39 vs. 0.52 (seed 2), i.e. more shift with BN; conv layer 8 0.17 vs. 0.17 (seed 42), 0.16 vs. 0.03 (seed 0), 0.17 vs. 0.02 (seed 1), 0.19 vs. −0.12 (seed 2) |
| BatchNorm makes the loss landscape smoother (Fig. 4) | Yes | Yes during steps 500–5,000: loss range 0.15 ± 0.07 (BN) vs. 1.72 ± 0.14 (standard); max gradient change 2.1 ± 0.3 vs. 13.7 ± 0.7 (seeds 0–2) |

## Differences from the paper

**Same as the paper (Appendix A):** CIFAR-10, plain SGD, learning rate 0.1, batch size 128, 15,000 steps, no data augmentation, Glorot initialisation; noisy BN parameters n_μ = 0.5, n_σ = 1.25, r_μ = r_σ = 0.1; Fig. 4 step lengths in [0.5, 4] × learning rate.

| # | Difference | Why | Effect on our results |
|---|---|---|---|
| 1 | **Shallower network:** 8 conv + 2 linear layers. The paper does not give the depth, but it reports layers #10 and #13, so its VGG has at least 13 layers. | Depth not stated; compute budget. | A possible reason (not tested) why our standard network reaches 74.6% instead of 80% test accuracy; it still fits the training set (99.8%), so the gap is in generalisation. In Fig. 3 we report conv layers 5 and 8 (our last conv layer) instead of the paper's layers 5 and 10, so ICS values are compared by trend only. |
| 2 | **No input normalisation, no momentum** (images scaled to [0, 1] only). | Not stated in the paper. | The standard network stays at chance-level loss (2.30) for the first ~400 steps; possibly part of the test-accuracy gap. Not tested. |
| 3 | **Fig. 1(c) measurement point:** conv output before BatchNorm/ReLU. | Not stated in the paper. Measured after BN, the distribution would look stable by construction. | Shows that the pre-BN distribution keeps shifting in the BN network as well. This is our interpretation. |
| 4 | **Noisy BN noise switched off at test time.** | Not stated in the paper. | Noisy BN test accuracy is low (69.5 ± 1.0%) because test conditions differ from training. The paper's claim concerns training accuracy, which is not affected. |
| 5 | **Snapshots every 500 steps;** Fig. 3 averages 20 random batches; Fig. 4 uses the training batch of that step. | Analyses run from saved snapshots without retraining. Batch choice not stated in the paper. | Curves are sparser than the paper's. |
| 6 | **Training loss reaches ~1e-4 after ~6,000 steps** (no augmentation, as in the paper). | Same setup as the paper. | Late in training the Fig. 4 measurements say little about the landscape; values near 20 in Fig. 4(c) equal 1/η_min and are an artefact. We interpret Fig. 4 on steps 500–5,000. |
| 7 | **Seeds and hardware:** Figs. 1, 2 and 4 use seeds 0, 1, 2 (Fig. 4 also seed 42); Figs. 1(c) and 3 use seeds 42, 0, 1, 2. Seeds 0 and 1 ran on a Colab T4, seed 2 on a local RTX 3050 (resumed twice), seed 42 on a laptop; the seed 0 analyses for Figs. 1(c) and 3 ran on a Colab A100. | Free GPU platforms, shared across the group. | Seed-to-seed spread is small (± 0.8 points for BN test accuracy); no hardware effect visible. |
| 8 | **Not run:** learning rate 0.5 for the full 15,000 steps, a deeper VGG. | One run takes about 40 minutes on a free Colab GPU. | Differences 1–2 could not be tested directly. |

## How to run

Install the dependencies (Colab and Kaggle already have them):

```bash
pip install -r requirements.txt
```

All commands are run from the repository root. CIFAR-10 is downloaded automatically to `data/`.

1. **Training (Fig. 1, Fig. 2).** One run is about 40 minutes on a Colab T4 GPU. Use the [Colab training notebook](https://colab.research.google.com/github/Sila402/batch-normalization-reproduction/blob/main/colab/train_runs.ipynb) (checkpoints go to Google Drive and `--resume` continues an interrupted run), or locally:

   ```bash
   python -m final_reproduction.experiments.train_figure1 --model with_bn --seed 0
   ```

   `--model` is `with_bn`, `without_bn` or `noisy_bn`. A snapshot of the weights is saved every 500 steps; all analyses below use these snapshots and need no further training.

2. **Fig. 1(a–b) and Fig. 2 accuracy, mean ± std over seeds:** `python -m final_reproduction.experiments.summarize_runs` (see the next section).

3. **Fig. 1(c), activation distributions:** `python -m final_reproduction.experiments.analyze_activations --seed <N>`

4. **Fig. 3, internal covariate shift:** `python -m final_reproduction.experiments.analyze_ics --seed <N>`

5. **Fig. 4, one seed:** `python -m final_reproduction.experiments.figure4 --seed <N>`

6. **Fig. 4, mean ± std over seeds 0–2:** `python -m final_reproduction.experiments.summarize_figure4`

7. **Figures and numbers of the report:** `python -m final_reproduction.experiments.make_report_figures`. Needs only the CSVs in this repository (no GPU, no checkpoints). It writes the four report figures to [`results/report/`](final_reproduction/results/report/) and prints every mean ± std in the report, including the ICS averages. It is also the last cell of the [multi-seed analysis notebook](https://colab.research.google.com/github/Sila402/batch-normalization-reproduction/blob/main/colab/multi_seed_analysis.ipynb).

Steps 3–5 can also be run in one go on Colab with the snapshot analysis notebook (set `SEED`, then Runtime → Run all): [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Sila402/batch-normalization-reproduction/blob/main/colab/snapshot_analysis.ipynb)

For steps 3–5, seed 42 reads the original runs in `results/with_bn/` and `results/without_bn/`. Any other seed reads `<results-root>/runs/<model>_lr0.1_seed<N>/checkpoints/` and writes to `<results-root>/<figure>/lr0.1_seed<N>/`. On Colab, with the checkpoints on Drive, add `--results-root /content/drive/MyDrive/BatchNorm_Reproduction`.

Checkpoints (`*.pt`) are not stored in Git because of their size.

## Multi-seed reproduction of Figures 1 and 2

Run each of the three VGG variants (`without_bn`, `with_bn`, `noisy_bn`) for 15,000 SGD steps at learning rate 0.1 and batch size 128. In the [Colab training notebook](https://colab.research.google.com/github/Sila402/batch-normalization-reproduction/blob/main/colab/train_runs.ipynb), select a T4 GPU and set all three entries in `RUNS` to the assigned seed (0, 1, or 2). Keep the generated `metrics.csv` under `final_reproduction/results/runs/<model>_lr0.1_seed<seed>/`. Checkpoints stay in the training output directory outside Git.

Open the [Colab analysis notebook](https://colab.research.google.com/github/Sila402/batch-normalization-reproduction/blob/main/colab/multi_seed_analysis.ipynb), or run the following from the repository root with Matplotlib installed.

```bash
python -m final_reproduction.experiments.summarize_runs
```

The analysis checks all nine runs against the same 100-step evaluation grid. It writes `summary.csv` with each seed's result, the mean, and the **sample** standard deviation (`n − 1` denominator). For the last-ten metric, it first averages test accuracy at steps 14,100–15,000 within each seed, then summarizes those three averages. `figure1_accuracy.png` compares training and test accuracy with and without BatchNorm. `figure2_training_accuracy.png` adds noisy BatchNorm to the training comparison. The plot bands show ±1 sample standard deviation across seeds.

The Colab analysis notebook reads any missing seed 1 CSVs for the 15,000-step, LR 0.1 configuration from the team's published commit. For a local run, pass those CSVs as an additional `--runs-root` alongside `--runs-root final_reproduction/results/runs`. Each root contains the run folders directly. [Seed 1 source commit](https://github.com/Sila402/batch-normalization-reproduction/commit/f54b8064037f53fb463eaf167afc544a983b6064)

Seed 2 used the shared trainer on a local NVIDIA GeForce RTX 3050 Ti Laptop GPU with PyTorch 2.7.1 and CUDA 12.6. The standard and noisy BatchNorm runs resumed from steps 14,500 and 2,700 after session interruptions. The summary and accuracy plots use the complete runs from seeds 0, 1, and 2. [Summary CSV](final_reproduction/results/multi_seed/summary.csv) · [Figure 1](final_reproduction/results/multi_seed/figure1_accuracy.png) · [Figure 2 accuracy](final_reproduction/results/multi_seed/figure2_training_accuracy.png)

The noisy BN training code perturbs normalized activations with a new random shift and scale at each step. During test evaluation, the existing trainer disables the noise and uses BatchNorm's running statistics. Figure 2 uses training accuracy, as in the paper. The table also reports the trainer's test accuracy under that evaluation convention.

Generate Figure 2's activation panels from the three trusted checkpoint series of one seed. Use the directory that contains the model run folders for `--runs-root`.

```bash
python -m final_reproduction.experiments.plot_noisy_activations --seed 2 --runs-root /path/to/runs
```

The activation plot uses one fixed channel and the same 128 CIFAR-10 training images at every checkpoint. It measures activations just before ReLU, after BatchNorm and noise where applicable, in convolutional layers 2, 5, and 8 of this repository's VGG variant. These are early, middle, and deep layers chosen for this architecture. The analysis saves `figure2_activations.png` and `figure2_activation_stats.csv` with the accuracy outputs in `final_reproduction/results/multi_seed/` by default.

The [published Figure 2 panels](final_reproduction/results/figure2/) use the team's completed seed 0 training runs. The training accuracy panel uses the 100-step windows in the metrics CSVs. To reproduce the activation panels from the shared seed 0 snapshots, add `--seed 0 --snapshot-every 2500` to the activation command above in place of `--seed 2`.
