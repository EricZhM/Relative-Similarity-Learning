"""Evaluate a fixed checkpoint in an independent labelled process."""
import argparse
import csv
import hashlib
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score, average_precision_score

from evaluation.classification import classification_metrics, semantic_composition
from evaluation.unlabelled import predict
from models.backbones import setup, model_for, state_digest
from utils import read_json, write_json, write_csv


def relation(prob, ev, folder):
    arrays = [np.load(folder / p, allow_pickle=False) for p in ev['relations']]
    qs, qd = [(prob[p[:, 0]] * prob[p[:, 1]]).sum(-1).astype(np.float64) for p in arrays]
    y = np.r_[np.ones(len(qs)), np.zeros(len(qd))]
    v = np.r_[qs, qd]
    return dict(E_same=float(qs.mean()), E_different=float(qd.mean()), T=float(qs.mean()-qd.mean()),
                Pair_AUROC=float(roc_auc_score(y, v)), Pair_AP=float(average_precision_score(y, v)),
                pair_identity=[hashlib.sha256(p.tobytes()).hexdigest() for p in arrays], AP_prevalence=float(y.mean()))


def evaluate(a):
    setup()
    device = torch.device(a.device)
    off = read_json(a.data / 'evaluation.json')
    s = torch.load(a.checkpoint, map_location='cpu', weights_only=True)
    model = model_for(s['dataset']).to(device)
    model.load_state_dict(s['state_dict'])
    model.eval()
    ev = off['evaluation']
    x = torch.from_numpy(np.load(a.data / ev['images'], allow_pickle=False)).to(device)
    y = np.load(a.data / ev['labels'], allow_pickle=False)
    prob = predict(model, x, 256 if s['dataset'] == 'CIFAR10' else 1024).cpu().numpy()
    c, raw, aligned = classification_metrics(y, prob)
    rec = np.diag(aligned) / aligned.sum(1)
    rel = relation(prob, ev, a.data)
    bal = relation(prob, off['balanced_evaluation'], a.data)
    with (a.output / 'unlabelled_epoch_metrics.csv').open(encoding='utf-8-sig') as f:
        hist = next(r for r in csv.DictReader(f) if int(r['epoch']) == s['epoch'])
    row = dict(epoch=s['epoch'], step=s['step'], test_count=len(y), ACC_H=c['ACC_Hungarian'], NMI=c['NMI'], ARI=c['ARI'],
               Macro_F1=c['aligned_macro_F1'], Balanced_Accuracy=c['aligned_balanced_accuracy'],
               active_clusters=c['active_clusters'], prediction_entropy=c['prediction_entropy'],
               minimum_soft_marginal=float(hist['minimum_soft_marginal']), train_range_risk=float(hist['empirical_range_risk']),
               validation_range_risk=float(hist['validation_range_risk']), train_uniform_kl=float(hist['uniform_kl']),
               **{k: v for k, v in rel.items() if isinstance(v, (int, float))}, balanced_T=bal['T'])
    row['prior_weighted_test_recall'] = float(np.asarray(off['empirical_prior']) @ rec)
    semantic = semantic_composition(prob, y)
    dom = raw.argmax(1)
    semantic.update(shared_dominant_groups=[np.flatnonzero(dom == k).tolist() for k in range(10) if (dom == k).sum() > 1],
                    split_classes_10percent=np.flatnonzero(((raw / raw.sum(1, keepdims=True)) >= .1).sum(1) >= 2).tolist())
    result = dict(metrics=row, classification=c, relation=rel, balanced_relation=bal, semantic=semantic,
                  per_class_recall=rec.tolist(), confusion=raw.tolist(), aligned_confusion=aligned.tolist(),
                  state_sha256=state_digest(model), global_hungarian_mapping=c['cluster_to_digit'])
    if off['condition']['imbalance']:
        result['group_recall'] = {k: float(rec[v].mean()) for k, v in {'head': [0, 1, 2], 'middle': [3, 4, 5, 6], 'tail': [7, 8, 9]}.items()}
        if 'tail_same_relation_counts' in off:
            result['tail_same_relation_counts'] = off['tail_same_relation_counts']
    dest = a.output / 'evaluations' / f"epoch_{s['epoch']:03d}.json"
    write_json(dest, result)
    rows = [read_json(p)['metrics'] for p in (a.output / 'evaluations').glob('epoch_*.json')]
    write_csv(a.output / 'epoch_metrics.csv', sorted(rows, key=lambda r: r['epoch']))
    if s['epoch'] in (40, 100) or s['epoch'] == a.final_epoch:
        np.save(a.output / f"test_probabilities_epoch{s['epoch']}.npy", prob, allow_pickle=False)
    if s['epoch'] == a.final_epoch:
        write_json(a.output / 'result.json', result)
    print(f"Evaluated epoch {s['epoch']} on {len(y)} test instances.", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', type=Path, required=True)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--device', choices=['cuda', 'cpu'], default='cuda')
    p.add_argument('--final-epoch', type=int, default=200)
    evaluate(p.parse_args())


if __name__ == '__main__':
    main()
