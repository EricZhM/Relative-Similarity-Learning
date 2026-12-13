# Learning Multi-Class Classifiers from Multiple Unlabeled Pair Sets

This repository contains the implementation of Relative Similarity Learning (RSL) and the associated ablation and diagnostic experiments. RSL learns a multi-class classifier from multiple unlabeled pair sets with unknown and unordered same-class proportions, together with an unlabeled instance pool. The number of classes is known (ten in the included benchmarks).

For a classifier returning class probabilities, pair similarity is the inner product of two prediction vectors. Range + Uniform minimizes the negative range of the source-wise mean similarities together with a uniform marginal KL regularizer. Neither class labels, relation labels, nor source proportions or their ordering are supplied to this learning objective.

## Installation

Use Python 3.10 or newer. Install a compatible CUDA-enabled PyTorch and torchvision pair for your platform, then install the remaining dependencies:

```bash
python -m pip install -r requirements.txt
```

The formal experiments use CUDA. CPU execution (`--device cpu`) is available for small demonstrations, but is not the formal experimental environment. Numerical reproducibility across library versions and hardware is not guaranteed.

## Quick start

From the repository root, run:

```bash
python train.py --dataset MNIST --data-root ./data --output ./results/mnist_seed0 --seed 0 --download
```

This downloads the official dataset if necessary, constructs the anonymous pair sets and trains Range + Uniform for 200 epochs. If the dataset already exists in torchvision's standard directory layout, omit `--download`. Use a distinct output directory for each training run. No configuration registry, run ID or separate preparation command is required.

Supported dataset identifiers: `MNIST`, `FashionMNIST`, `KMNIST`, `CIFAR10`. Long-tailed MNIST is obtained using `--imbalance-factor`.

### Training parameters

| Argument | Default |
| --- | --- |
| `--method` | `uniform` |
| `--seed` | 0 |
| `--epochs` | 200 |
| `--steps-per-epoch` | 100 |
| `--learning-rate` | 0.0003 |
| `--weight` | 1.0 |
| `--pair-batch-size` | 128 per source |
| `--instance-batch-size` | 1024 |
| `--pairs-per-source` | 200000 |
| `--sources` | 2 |
| `--mixing-rate` | 0 |
| `--same-sampling` | `balanced` |
| `--different-sampling` | `balanced` |
| `--imbalance-factor` | None |
| `--device` | `cuda` |

The formal runs use seeds 0, 1, and 2; Adam with zero weight decay and no scheduler; no augmentation or pretraining; and images normalized by division by 255. The grayscale datasets use the original two-convolution CNN. CIFAR-10 uses ResNet-18 with a 3x3 stride-1 stem and no max-pooling layer at the stem. Evaluation is at every epoch including epoch 0; reporting uses the fixed final epoch (200 in the formal experiments). The independent random streams for initialization, pair batches and instance batches use seeds `seed`, `1000+seed`, and `2000+seed`, respectively.

Method identifiers:

| Identifier | Objective |
| --- | --- |
| `uniform` | Range + Uniform |
| `range` | Range Only |
| `uniform_only` | Uniform Only |
| `ccr` | Range + Max-CCR |
| `trueprior` | Range + TruePrior (extra-information diagnostic) |

Uniform regularization uses `KL(u || (mean_prediction + epsilon)/(1+K*epsilon))`, with epsilon = 1e-8. Max-CCR averages `relu(0.8 - max_batch_probability[k])` across output coordinates. The TruePrior diagnostic uses the sorted true aggregate prior and sorted smoothed prediction marginal in a KL divergence; it is not the main method and requires additional information. A zero regularizer weight selects Range Only, as in the formal experimental protocol.

## Experimental settings

Use the quick-start command, changing the output directory and appending the indicated options. Run each condition with seeds 0, 1 and 2 for the formal three-run statistics. The following table records the factor settings without distributing a per-run configuration registry.

| Experiment | Datasets | Options / factor values |
| --- | --- | --- |
| E1: Main method | All four | Defaults |
| E4: Ablation | MNIST, CIFAR10 | `--method` = range, uniform_only, ccr, uniform |
| E5: Source discrepancy | MNIST, CIFAR10 | `--mixing-rate` = 0, 0.125, 0.25, 0.375, 0.5 |
| E6: Pair-set size | MNIST, CIFAR10 | `--pairs-per-source` = 5000, 20000, 50000, 200000 |
| E7: Regularizer weight | MNIST | `--weight` = 0, 0.1, 0.5, 1, 2, 5 |
| E8: Source count | MNIST | `--sources` = 2, 3, 5 |
| E9: Nonuniform relations | MNIST | `--same-sampling` / `--different-sampling`: balanced/balanced, weighted/balanced, balanced/weighted, weighted/weighted |
| E10: Class imbalance | MNIST | `--imbalance-factor` = 10, 50, 100; both sampling options balanced or both prior; `--method` = range, uniform, trueprior |

Examples (one condition and seed per command):

```bash
python train.py --dataset CIFAR10 --output ./results/cifar_n50000_s0 --pairs-per-source 50000 --seed 0 --download
python train.py --dataset MNIST --output ./results/mnist_ccr_s0 --method ccr --seed 0
python train.py --dataset MNIST --output ./results/mnist_lt50_s0 --imbalance-factor 50 --same-sampling prior --different-sampling prior --method trueprior --seed 0
```

Vary source mixing, source count and pair-set size separately, as in the formal study. The multiple-source construction uses balanced conditional sampling.

### Pair generation

The default construction uses nominal same-class proportions 0.1 and 0.9, with randomly assigned source identities, Bernoulli relation draws, and replacement sampling of endpoints. Under balanced sampling, classes for similar pairs and ordered unequal class pairs for dissimilar pairs are selected uniformly. Duplicate pairs and self-pairs are permitted.

- Source discrepancy: exchange randomly selected records between the two original sources at the specified rate, without using relation or class labels.
- Pair-set size: nested prefixes of the 200,000-pair sets.
- Source count: preserve the two endpoint sources and append a source of proportion 0.5 (three sources), or sources of proportions 0.3, 0.5 and 0.7 (five sources).
- Weighted sampling: normalized reference weights are proportional to `10**(-k/9)`; same-class weights are proportional to their squares and ordered unequal class-pair weights to their products.
- Long-tailed MNIST: class counts are `round(5000 * IF**(-k/9))` for `k=0,...,9`. Prior-induced conditional sampling replaces the reference weights with the empirical long-tailed class prior.

The original historical CIFAR-10 seed-0 balanced pair construction (20,000-record prefix plus 180,000-record extension) retains its RNG namespaces. Each source also has 20,000 independently sampled validation records from the same training image pool; these are not held-out images.

## Separate generation and training

Data construction and optimization are separate processes. To generate data only, use:

```bash
python -m datasets.generate --dataset MNIST --data-root ./data --output ./artifacts/mnist --seed 0 --download
```

Then train directly:

```bash
python -m methods.training --dataset MNIST --data ./artifacts/mnist/public --evaluation-data ./artifacts/mnist/evaluation --output ./results/separate_mnist --seed 0
```

The data directory for training contains:

```text
public/
  images.npy          # uint8 [N, 1, 28, 28] or [N, 3, 32, 32]
  pairs_00.npy        # int64 [n_0, 2], zero-based image indices
  pairs_01.npy
  validation_00.npy   # int64 [m_0, 2], independent validation records
  validation_01.npy
  ...                 # one pair/validation file for each source
```

You may supply your own unlabeled arrays in this format for the supported architectures. The validation arrays are required for diagnostics. Omit `--evaluation-data` to train without labelled test evaluation. The generator writes a separate `evaluation/` directory (test images, test labels, evaluation pairs and metadata) and `private/` directory (construction records and aggregate prior). Only `trueprior` may receive `--prior`, pointing to the aggregate-prior JSON. The trainer never loads test labels or evaluation results; a separate evaluator consumes the fixed checkpoint. This separation is implemented by explicit inputs and process boundaries, not an OS-level security sandbox.

## Evaluation and outputs

For each run, the output directory includes:

- `arguments.json`: parameters of the single invocation of `train.py`.
- `training_settings.json`: parameters passed to the optimizer process.
- `epoch_metrics.csv`: per-epoch test metrics (when labelled evaluation is enabled).
- `unlabelled_epoch_metrics.csv`: training-pool and source diagnostics.
- `steps.csv`: mini-batch loss components and gradient norm.
- `evaluations/`: per-epoch classification, relation, confusion and class-wise diagnostics.
- `result.json`: fixed-final labelled evaluation.
- `checkpoints/`: model snapshots at epochs 0, 40, 100 and the final epoch, when reached.
- `model_final.pt`: final model weights.

Metrics include ACC-H (global Hungarian matching), NMI, ARI, aligned Macro-F1, balanced accuracy, Pair AUROC/AP, relation contrast, active clusters, marginal probabilities and class-wise recall. Long-tail experiments also report head/middle/tail recall and contrast on balanced test relations. Training/validation range risks are computed on the full source arrays, not the stochastic mini-batch objective. Test relation metrics use official test images. No test metric is used to select checkpoints or hyperparameters.

To summarize runs of one experimental condition produced using `train.py`, explicitly supply their output directories:

```bash
python summarize.py ./results/mnist_seed0 ./results/mnist_seed1 ./results/mnist_seed2 --output ./results/mnist_summary
```

The script reports arithmetic means and sample standard deviations (ddof=1) on the original metric scales. It does not select seeds or checkpoints. The seed1 and seed2 directories must first be generated by running the quick-start command with the respective seed and output path.

## Repository structure and scope

```text
train.py             Single-command data generation and training
summarize.py         Fixed-final seed summaries
utils.py             Local file helpers
datasets/            Offline data and pair generation
methods/             Loss functions and training loop
models/              CNN and ResNet-18 definitions
evaluation/          Classification and relation metrics
requirements.txt     Dependencies
```

This release contains the proposed method, its ablations, and diagnostic experiments. It does not include baseline implementations, raw datasets, generated pair sets, checkpoints, internal experiment registries, or the original task scheduler. It supports the scientific factor settings of the non-baseline experiments but does not reproduce all historical output-management features. Automatic checkpoint resume is not included; use a new output directory after an interrupted run. Model snapshots are retained for evaluation, not for exact optimizer-state continuation.
