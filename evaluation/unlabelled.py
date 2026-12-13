import torch
from methods.range import full_source_means, range_loss
from methods.auxiliary import uniform

@torch.no_grad()
def predict(model,images,batch=256):
    was=model.training;model.eval()
    p=torch.cat([model(x.float()/255) for x in images.split(batch)])
    model.train(was)
    if not torch.isfinite(p).all():raise FloatingPointError('Nonfinite probabilities')
    return p


@torch.no_grad()
def full_metrics(model,images,pairs,val):
    p=predict(model,images,256 if images.shape[1]==3 else 1024)
    counts=torch.bincount(p.argmax(-1),minlength=10);mu=p.mean(0)
    means=full_source_means(p,pairs);vm=full_source_means(p,val)
    return dict(active_clusters=int((counts>0).sum()),predicted_class_counts=counts.tolist(),
        hard_fractions=(counts/len(images)).tolist(),soft_marginal=mu.tolist(),minimum_soft_marginal=float(mu.min()),
        minimum_hard_cluster_size=int(counts.min()),prediction_entropy=float(-(p*p.clamp_min(1e-30).log()).sum(-1).mean()),
        empirical_range_risk=float(range_loss(means)),validation_range_risk=float(range_loss(vm)),
        source_means=means.tolist(),validation_source_means=vm.tolist(),uniform_kl=float(uniform(p)))


def unlabeled_metrics(probabilities):
    counts = probabilities.argmax(-1).bincount(minlength=probabilities.shape[-1])
    entropy = -(probabilities * probabilities.clamp_min(1e-30).log()).sum(-1).mean()
    return {"active_clusters": int((counts > 0).sum()),
            "prediction_entropy": float(entropy), "predicted_class_counts": counts.tolist()}

