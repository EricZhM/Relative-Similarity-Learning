"""Offline construction only. This module is never imported by the optimizer."""
import argparse
from pathlib import Path
import numpy as np
from torchvision import datasets as vision
from .pairs import sample_pairs, weighted_pairs, conditional_weights
from .mixing import exchange, permutations
from utils import read_json, write_json


def raw_dataset(name,root,train,download):
    ds=getattr(vision,name)(str(root),train=train,download=download)
    if name=='CIFAR10':x,y=ds.data.transpose(0,3,1,2),np.asarray(ds.targets)
    else:x,y=ds.data.numpy()[:,None],ds.targets.numpy()
    return np.ascontiguousarray(x),y.astype(np.int64)


def generate(a):
    out=a.output.resolve();public=out/'public';ev=out/'evaluation';private=out/'private'
    settings={k:str(v.resolve()) if isinstance(v,Path) else v for k,v in vars(a).items() if k not in ('download','output')}
    # A completion receipt allows continuation of this one invocation's data;
    # it is not read by the trainer and contains no task registry.
    receipt=private/'generation.json'
    expected=[public/'images.npy',ev/'images.npy',ev/'labels.npy',ev/'evaluation.json',private/'prior.json']
    expected += [public/f'{kind}_{j:02d}.npy' for kind in ('pairs','validation') for j in range(a.sources)]
    expected += [ev/f'{kind}_{i}.npy' for kind in ('relation','balanced_relation') for i in range(2)]
    if receipt.exists():
        if read_json(receipt)['settings']!=settings:raise ValueError('Generated data parameters differ; choose another output directory.')
        if not all(p.exists() for p in expected):raise FileNotFoundError('Generated data is incomplete; choose a new output directory.')
        print('Using existing generated data:',out,flush=True);return
    for p in (public,ev,private):p.mkdir(parents=True,exist_ok=True)
    x,y=raw_dataset(a.dataset,a.data_root,True,a.download)
    if a.imbalance_factor:
        streams=np.random.SeedSequence([a.seed,8400]).spawn(10)
        counts=np.rint(5000*float(a.imbalance_factor)**(-np.arange(10)/9)).astype(int)
        ids=np.concatenate([np.random.default_rng(streams[k]).permutation(np.flatnonzero(y==k))[:counts[k]] for k in range(10)])
        x,y=x[ids],y[ids]
    pi=np.bincount(y,minlength=10)/len(y)
    np.save(public/'images.npy',x,allow_pickle=False)
    write_json(private/'prior.json',dict(prior=pi.tolist()))
    aa=np.ones(10)/10;bb=(np.ones((10,10))-np.eye(10))/90
    wa,wb=conditional_weights(pi if a.same_sampling=='prior' else 10.**(-np.arange(10)/9))
    if a.same_sampling!='balanced':aa=wa
    if a.different_sampling!='balanced':bb=wb
    balanced=a.same_sampling==a.different_sampling=='balanced'
    historical=a.dataset=='CIFAR10' and a.seed==0 and balanced and not a.imbalance_factor
    order_rng=[0,5200,2] if historical else [a.seed,8200]
    rhos=np.random.default_rng(np.random.SeedSequence(order_rng)).permutation([.1,.9]).tolist()
    arrays=[];vals=[]
    for j,rho in enumerate(rhos):
        if historical:
            first=sample_pairs(y,rho,20000,np.random.default_rng(np.random.SeedSequence([0,5300,2,j])))
            extra=sample_pairs(y,rho,180000,np.random.default_rng(np.random.SeedSequence([0,7200,j])))
            arr=np.concatenate([first,extra])
            val=sample_pairs(y,rho,20000,np.random.default_rng(np.random.SeedSequence([0,5400,2,j])))
        else:
            arr=weighted_pairs(y,rho,200000,np.random.default_rng(np.random.SeedSequence([a.seed,8201,j])),None if balanced else aa,None if balanced else bb)
            val=weighted_pairs(y,rho,20000,np.random.default_rng(np.random.SeedSequence([a.seed,8202,j])),None if balanced else aa,None if balanced else bb)
        arrays.append(arr);vals.append(val)
    if a.mixing_rate:
        arrays=list(exchange(*arrays,a.mixing_rate,permutations(200000,a.seed))[0])
        vals=list(exchange(*vals,a.mixing_rate,permutations(20000,a.seed,True))[0])
    elif a.pairs_per_source<200000:
        arrays=[p[:a.pairs_per_source] for p in arrays]
    elif a.sources>2:
        for j,rho in enumerate((.5,) if a.sources==3 else (.3,.5,.7)):
            arrays.append(weighted_pairs(y,rho,200000,np.random.default_rng(np.random.SeedSequence([a.seed,8500,j,a.sources]))))
            vals.append(weighted_pairs(y,rho,20000,np.random.default_rng(np.random.SeedSequence([a.seed,8501,j,a.sources]))))
            rhos.append(rho)
    for j,(pairs,val) in enumerate(zip(arrays,vals)):
        np.save(public/f'pairs_{j:02d}.npy',pairs,allow_pickle=False)
        np.save(public/f'validation_{j:02d}.npy',val,allow_pickle=False)
    tx,ty=raw_dataset(a.dataset,a.data_root,False,a.download)
    np.save(ev/'images.npy',tx,allow_pickle=False);np.save(ev/'labels.npy',ty,allow_pickle=False)
    def relations(name,aweights,bweights):
        streams=np.random.SeedSequence(100000).spawn(5)
        is_balanced=np.allclose(aweights,.1) and np.allclose(bweights,(np.ones((10,10))-np.eye(10))/90)
        files=[]
        for i,rho in enumerate((1.,0.)):
            pairs=weighted_pairs(ty,rho,20000,np.random.default_rng(streams[i]),None if is_balanced else aweights,None if is_balanced else bweights)
            filename=f'{name}_{i}.npy';np.save(ev/filename,pairs,allow_pickle=False);files.append(filename)
        return dict(images='images.npy',labels='labels.npy',relations=files,test_count=len(ty))
    info=dict(evaluation=relations('relation',aa,bb),balanced_evaluation=relations('balanced_relation',np.ones(10)/10,(np.ones((10,10))-np.eye(10))/90),
              empirical_prior=pi.tolist(),condition=dict(imbalance=a.imbalance_factor))
    if a.imbalance_factor:
        info['tail_same_relation_counts'] = [np.bincount(y[p[:,0]][y[p[:,0]] == y[p[:,1]]], minlength=10)[7:].tolist() for p in arrays]
    write_json(ev/'evaluation.json',info)
    write_json(receipt,dict(settings=settings,source_proportions=rhos,a=aa.tolist(),b=bb.tolist(),validation_scope='Independent pairs, shared training image pool'))
    print('Generated anonymous pair sets:',public,flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset',required=True,choices=['MNIST','FashionMNIST','KMNIST','CIFAR10'])
    p.add_argument('--data-root',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--seed',type=int,default=0);p.add_argument('--pairs-per-source',type=int,choices=[5000,20000,50000,200000],default=200000)
    p.add_argument('--sources',type=int,choices=[2,3,5],default=2);p.add_argument('--mixing-rate',type=float,default=0.)
    p.add_argument('--same-sampling',choices=['balanced','weighted','prior'],default='balanced')
    p.add_argument('--different-sampling',choices=['balanced','weighted','prior'],default='balanced')
    p.add_argument('--imbalance-factor',type=int,choices=[10,50,100]);p.add_argument('--download',action='store_true')
    a=p.parse_args()
    if sum([a.mixing_rate!=0,a.sources!=2,a.pairs_per_source!=200000])>1 or not 0<=a.mixing_rate<=.5:p.error('Vary mixing, count and size separately.')
    if a.sources>2 and (a.same_sampling!='balanced' or a.different_sampling!='balanced'):p.error('Multiple-source construction uses balanced conditional sampling.')
    if a.imbalance_factor and a.dataset!='MNIST':p.error('Long-tail construction requires MNIST.')
    if 'prior' in (a.same_sampling,a.different_sampling) and not (a.same_sampling==a.different_sampling=='prior' and a.imbalance_factor):p.error('Both prior laws and an imbalance factor are required.')
    generate(a)


if __name__=='__main__':main()
