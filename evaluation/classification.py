import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import adjusted_rand_score, balanced_accuracy_score, confusion_matrix, f1_score, normalized_mutual_info_score
from .unlabelled import unlabeled_metrics

def classification_metrics(labels, probabilities):
    k = probabilities.shape[1]
    predictions = probabilities.argmax(-1)
    raw = confusion_matrix(labels, predictions, labels=np.arange(k))
    true_ids, cluster_ids = linear_sum_assignment(-raw)
    mapping = np.empty(k, dtype=np.int64)
    mapping[cluster_ids] = true_ids
    aligned = mapping[predictions]
    aligned_cm = confusion_matrix(labels, aligned, labels=np.arange(k))
    metrics = {"ACC_Hungarian": float(np.mean(aligned == labels)),
               "NMI": float(normalized_mutual_info_score(labels, predictions, average_method="arithmetic")),
               "ARI": float(adjusted_rand_score(labels, predictions)),
               "aligned_macro_F1": float(f1_score(labels, aligned, labels=np.arange(k), average="macro", zero_division=0)),
               "aligned_balanced_accuracy": float(balanced_accuracy_score(labels, aligned)),
               "cluster_to_digit": mapping.tolist(), **unlabeled_metrics(torch.from_numpy(probabilities))}
    return metrics, raw, aligned_cm


def semantic_composition(probabilities,labels):
    predictions=probabilities.argmax(-1)
    matrix=np.zeros((10,10),dtype=np.int64)
    np.add.at(matrix,(labels,predictions),1)
    clusters=[]
    for k in range(10):
        column=matrix[:,k];count=int(column.sum())
        dominant=int(column.argmax()) if count else None
        clusters.append(dict(cluster=k,count=count,true_digit_counts=column.tolist(),
            dominant_true_digit=dominant,dominant_fraction=float(column.max()/count) if count else None))
    by_digit=matrix/matrix.sum(1,keepdims=True)
    return dict(clusters=clusters,true_digit_by_predicted_cluster_counts=matrix.tolist(),
        per_true_digit_prediction_fractions=by_digit.tolist(),dominant_cluster_per_digit=matrix.argmax(1).tolist(),
        distinct_dominant_true_digits_among_active_clusters=len({r['dominant_true_digit'] for r in clusters if r['count']}))

