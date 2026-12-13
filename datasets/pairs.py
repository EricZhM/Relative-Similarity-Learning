"""Offline only: true classes are never trainer inputs."""
import numpy as np

def sample_pairs(labels, rho, n, rng, k=10):
    """Uniform classes/ordered unequal classes, independent replacement endpoints."""
    labels = np.asarray(labels)
    pools = [np.flatnonzero(labels == c) for c in range(k)]
    if any(len(pool) == 0 for pool in pools):
        raise ValueError("All classes must have a nonempty sample pool")
    same = rng.random(n) < rho
    left_class = rng.integers(k, size=n)
    # A uniform nonzero cyclic offset gives all K(K-1) ordered unequal classes.
    right_class = np.where(same, left_class, (left_class + rng.integers(1, k, size=n)) % k)
    pairs = np.empty((n, 2), dtype=np.int64)
    for c, pool in enumerate(pools):
        for side, classes in enumerate((left_class, right_class)):
            mask = classes == c
            pairs[mask, side] = rng.choice(pool, size=int(mask.sum()), replace=True)
    return pairs


def conditional_weights(w):
    w=np.asarray(w,dtype=float);w=w/w.sum();a=w*w;a/=a.sum()
    b=np.outer(w,w);np.fill_diagonal(b,0);b/=b.sum()
    assert np.all(a>0) and np.all(b[~np.eye(10,dtype=bool)]>0)
    assert abs(a.sum()-1)<1e-12 and abs(b.sum()-1)<1e-12
    return a,b


def weighted_pairs(labels,rho,n,rng,a=None,b=None):
    if a is None:return sample_pairs(labels,rho,n,rng)
    same=rng.random(n)<rho;c=rng.choice(10,size=n,p=a);ij=rng.choice(100,size=n,p=b.ravel())
    left=np.where(same,c,ij//10);right=np.where(same,c,ij%10);pairs=np.empty((n,2),np.int64)
    for k in range(10):
        pool=np.flatnonzero(labels==k)
        for side,classes in enumerate((left,right)):
            mask=classes==k;pairs[mask,side]=rng.choice(pool,int(mask.sum()),replace=True)
    return pairs
