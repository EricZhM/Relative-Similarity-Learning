"""Train from anonymous pair sets and an unlabelled image pool.

The optimizer never loads class labels or evaluator results. Labelled evaluation
is optional and runs in a separate process at fixed epoch boundaries.
"""
import argparse
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch

from models.backbones import model_for, setup, state_digest
from methods.range import batch_source_means, range_loss
from methods.auxiliary import uniform, prior
from evaluation.unlabelled import full_metrics
from utils import read_json, write_json, write_csv, acquire_lock

ROOT = Path(__file__).resolve().parents[1]


def load_data(folder, device, dataset):
    images = np.load(folder / 'images.npy', allow_pickle=False)
    shape = (3, 32, 32) if dataset == 'CIFAR10' else (1, 28, 28)
    if images.dtype != np.uint8 or images.ndim != 4 or images.shape[1:] != shape or not len(images):
        raise ValueError(f'Expected nonempty uint8 images with shape (N, {shape}).')
    pair_files = sorted(folder.glob('pairs_*.npy'))
    if len(pair_files) < 2:
        raise ValueError('At least two anonymous pair sources are required.')
    val_files = [folder / f'validation_{p.stem[6:]}.npy' for p in pair_files]

    def load_pairs(path):
        p = np.load(path, allow_pickle=False)
        if p.dtype != np.int64 or p.ndim != 2 or p.shape[1] != 2 or not len(p) or p.min() < 0 or p.max() >= len(images):
            raise ValueError(f'Invalid int64 pair indices in {path}.')
        return torch.from_numpy(p).to(device)

    return (torch.from_numpy(images).to(device),
            [load_pairs(p) for p in pair_files], [load_pairs(p) for p in val_files])


def objective(model, a, x, chosen, ids, pi):
    # Same forward-pass order and objectives as the formal implementation.
    core = x.new_zeros((), dtype=torch.float32)
    aux = core
    means = None
    if a.method != 'uniform_only':
        pp = model(x[chosen.flatten()].float() / 255).reshape(len(chosen), a.pair_batch_size, 2, 10)
        means = batch_source_means(pp)
        core = range_loss(means)
    if a.method != 'range':
        ap = model(x[ids].float() / 255)
        if a.method == 'trueprior':
            aux = prior(ap, pi, 1e-8)
        elif a.method == 'ccr':
            aux = (0.8 - ap.max(0).values).relu().mean()
        else:
            aux = uniform(ap, 1e-8)
    return core + a.weight * aux, core, aux, means


def train(a):
    if a.device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA is required by default. Use --device cpu only for non-formal runs.')
    device = torch.device(a.device)
    a.output.mkdir(parents=True, exist_ok=True)
    lock = acquire_lock(a.output / 'training.lock')
    # A single invocation owns its output. No internal resume/registry machinery.
    if (a.output / 'training_settings.json').exists() or (a.output / 'evaluations').exists():
        raise FileExistsError('Training outputs already exist. Choose a new --output directory.')
    setup(a.seed)
    model = model_for(a.dataset).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=a.learning_rate, weight_decay=0.)
    x, pairs, val = load_data(a.data, device, a.dataset)
    pi = None
    if a.prior is not None:
        pi = torch.tensor(read_json(a.prior)['prior'], device=device)
        if pi.shape != (10,) or not torch.isfinite(pi).all() or not (pi > 0).all() or not torch.isclose(pi.sum(), pi.new_tensor(1.)):
            raise ValueError('The diagnostic prior must contain ten positive probabilities summing to one.')
    pg = torch.Generator(device=device).manual_seed(1000 + a.seed)
    ag = torch.Generator(device=device).manual_seed(2000 + a.seed)
    settings = {k: str(v) if isinstance(v, Path) else v for k, v in vars(a).items()}
    write_json(a.output / 'training_settings.json', settings)
    history, records = [], []
    step = 0
    transfer = a.output / 'eval_transfer.pt'

    def epoch_event(epoch):
        metrics = full_metrics(model, x, pairs, val)
        history.append(dict(epoch=epoch, step=step, **metrics))
        write_csv(a.output / 'unlabelled_epoch_metrics.csv', history)
        write_csv(a.output / 'steps.csv', records)
        snapshot = dict(state_dict={k: v.detach().cpu() for k, v in model.state_dict().items()},
                        dataset=a.dataset, epoch=epoch, step=step, state_sha256=state_digest(model))
        if epoch in (0, 40, 100) or epoch == a.epochs:
            target = a.output / 'checkpoints' / f'epoch_{epoch:03d}.pt'
            target.parent.mkdir(exist_ok=True)
            torch.save(snapshot, target)
        if a.evaluation_data is not None:
            torch.save(snapshot, transfer)
            if device.type == 'cuda':
                torch.cuda.empty_cache()
            args = [sys.executable, '-m', 'evaluation.evaluate', '--data', str(a.evaluation_data),
                    '--checkpoint', str(transfer), '--output', str(a.output), '--device', a.device,
                    '--final-epoch', str(a.epochs)]
            subprocess.run(args, cwd=ROOT, check=True)
            transfer.unlink()
        print(f'Epoch {epoch}/{a.epochs}, step {step}: training diagnostics saved.', flush=True)

    epoch_event(0)
    for epoch in range(1, a.epochs + 1):
        for _ in range(a.steps_per_epoch):
            step += 1
            model.train()
            # Both independent random streams advance even for unused ablation batches.
            ix = [torch.randint(len(p), (a.pair_batch_size,), device=device, generator=pg) for p in pairs]
            chosen = torch.stack([p[i] for p, i in zip(pairs, ix)])
            ids = torch.randint(len(x), (a.instance_batch_size,), device=device, generator=ag)
            loss, core, aux, means = objective(model, a, x, chosen, ids, pi)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            gn = torch.stack([p.grad.square().sum() for p in model.parameters() if p.grad is not None]).sum().sqrt()
            if not bool(torch.isfinite(loss) & torch.isfinite(gn)):
                raise FloatingPointError('Nonfinite loss or gradient.')
            opt.step()
            records.append(dict(step=step, loss_total=float(loss.detach()), loss_range=float(core.detach()),
                                loss_auxiliary=float(aux.detach()), source_means=None if means is None else means.detach().tolist(),
                                gradient_norm=float(gn)))
            del loss, core, aux, means, gn
        epoch_event(epoch)
    torch.save(dict(state_dict={k: v.detach().cpu() for k, v in model.state_dict().items()},
                    dataset=a.dataset, epoch=a.epochs, step=step), a.output / 'model_final.pt')
    write_json(a.output / 'training_complete.json', dict(completed=True, epochs=a.epochs, steps=step))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', type=Path, required=True, help='Directory of images and anonymous source/validation arrays.')
    p.add_argument('--evaluation-data', type=Path, help='Optional separate labelled evaluation directory.')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--dataset', choices=['MNIST', 'FashionMNIST', 'KMNIST', 'CIFAR10'], default='MNIST')
    p.add_argument('--method', choices=['uniform', 'range', 'uniform_only', 'ccr', 'trueprior'], default='uniform')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--epochs', type=int, default=200)
    p.add_argument('--steps-per-epoch', type=int, default=100)
    p.add_argument('--learning-rate', type=float, default=3e-4)
    p.add_argument('--weight', type=float, default=1.)
    p.add_argument('--pair-batch-size', type=int, default=128)
    p.add_argument('--instance-batch-size', type=int, default=1024)
    p.add_argument('--prior', type=Path, help='Extra true-prior JSON, only for trueprior.')
    p.add_argument('--device', choices=['cuda', 'cpu'], default='cuda')
    a = p.parse_args()
    if min(a.epochs, a.steps_per_epoch, a.pair_batch_size, a.instance_batch_size) <= 0 or a.learning_rate <= 0 or a.weight < 0 or a.seed < 0:
        p.error('Invalid training parameters.')
    if a.method == 'range' or a.weight == 0:
        a.method, a.weight = 'range', 0.
    if (a.method == 'trueprior') != (a.prior is not None):
        p.error('--prior must be supplied only for trueprior.')
    for name in ('data', 'evaluation_data', 'output', 'prior'):
        value = getattr(a, name)
        if value is not None:
            setattr(a, name, value.resolve())
    train(a)


if __name__ == '__main__':
    main()
