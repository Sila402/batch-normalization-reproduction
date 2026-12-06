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

**Project status:** Figure 1 and learning-rate sensitivity experiments have been completed. Gradient analysis is planned.

## Multi-seed reproduction of Figures 1 and 2

Run each of the three VGG variants (`without_bn`, `with_bn`, `noisy_bn`) for 15,000 SGD steps at learning rate 0.1 and batch size 128. In the [Colab training notebook](https://colab.research.google.com/github/Sila402/batch-normalization-reproduction/blob/main/colab/train_runs.ipynb), select a T4 GPU and set all three entries in `RUNS` to the assigned seed (0, 1, or 2). Keep the generated `metrics.csv` under `final_reproduction/results/runs/<model>_lr0.1_seed<seed>/`. Checkpoints stay in the training output directory outside Git.

Open the [Colab analysis notebook](https://colab.research.google.com/github/Sila402/batch-normalization-reproduction/blob/feature/multi-seed/colab/multi_seed_analysis.ipynb), or run the following from the repository root with Matplotlib installed.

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
