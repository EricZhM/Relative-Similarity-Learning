import torch


def range_loss(source_means):
    """Equation (7), or its nonlinear mini-batch approximation."""
    return -(source_means.max() - source_means.min())


def batch_source_means(probabilities):
    """Input: [source, pair, endpoint, class] probabilities, never logits."""
    return (probabilities[:, :, 0] * probabilities[:, :, 1]).sum(-1).mean(-1)


@torch.no_grad()
def full_source_means(probabilities, pairs):
    # Each image can be predicted once: no BN, dropout or augmentation.
    return torch.stack([(probabilities[p[:, 0]] * probabilities[p[:, 1]]).sum(-1).double().mean()
                        for p in pairs])
