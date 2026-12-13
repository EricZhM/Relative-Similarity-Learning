"""E5 record-only transformation. No datasets, labels or relation laws imported."""
import numpy as np

def permutations(n, seed, validation=False):
    streams=np.random.SeedSequence([seed,8317,int(validation)]).spawn(2)
    return tuple(np.random.default_rng(s).permutation(n) for s in streams)

def exchange(a, b, eta, perm):
    if a.shape != b.shape or a.ndim != 2 or a.shape[1] != 2: raise ValueError('Expected equal Nx2 records')
    if not 0 <= eta <= .5: raise ValueError('eta outside protocol')
    n=len(a); r=round(eta*n); pa,pb=perm
    for p in perm:
        if len(p)!=n or not np.array_equal(np.sort(p),np.arange(n)): raise ValueError('Invalid permutation')
    aa=a.copy(); bb=b.copy()
    aa[pa[:r]]=b[pb[:r]]; bb[pb[:r]]=a[pa[:r]]
    return (aa,bb),r
