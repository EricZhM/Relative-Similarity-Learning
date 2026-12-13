"""Run RSL with one command; supervised data construction stays outside training."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
from utils import read_json, write_json, acquire_lock

ROOT=Path(__file__).resolve().parent


def parser():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset',choices=['MNIST','FashionMNIST','KMNIST','CIFAR10'],default='MNIST')
    p.add_argument('--data-root',type=Path,default=Path('data'))
    p.add_argument('--output',type=Path,default=Path('results/mnist'))
    p.add_argument('--method',choices=['uniform','range','uniform_only','ccr','trueprior'],default='uniform')
    p.add_argument('--seed',type=int,default=0)
    p.add_argument('--epochs',type=int,default=200)
    p.add_argument('--steps-per-epoch',type=int,default=100)
    p.add_argument('--learning-rate',type=float,default=3e-4)
    p.add_argument('--weight',type=float,default=1.)
    p.add_argument('--pair-batch-size',type=int,default=128)
    p.add_argument('--instance-batch-size',type=int,default=1024)
    p.add_argument('--pairs-per-source',type=int,choices=[5000,20000,50000,200000],default=200000)
    p.add_argument('--sources',type=int,choices=[2,3,5],default=2)
    p.add_argument('--mixing-rate',type=float,default=0.)
    p.add_argument('--same-sampling',choices=['balanced','weighted','prior'],default='balanced')
    p.add_argument('--different-sampling',choices=['balanced','weighted','prior'],default='balanced')
    p.add_argument('--imbalance-factor',type=int,choices=[10,50,100])
    p.add_argument('--device', choices=['cuda','cpu'], default='cuda')
    p.add_argument('--download',action='store_true')
    p.add_argument('--generate-only',action='store_true',help='Generate data and exit without training.')
    return p


def main():
    p=parser();a=p.parse_args()
    if min(a.epochs,a.steps_per_epoch,a.pair_batch_size,a.instance_batch_size)<=0 or a.learning_rate<=0 or a.weight<0 or a.seed<0:
        p.error('Budgets, batch sizes and learning rate must be positive; weight and seed must be nonnegative.')
    if not 0<=a.mixing_rate<=.5:p.error('mixing-rate must lie in [0, 0.5].')
    if sum([a.mixing_rate!=0,a.sources!=2,a.pairs_per_source!=200000])>1:
        p.error('Vary source mixing, source count, or pair size separately, as in the published sampling protocol.')
    if a.imbalance_factor and a.dataset!='MNIST':p.error('The retained long-tail construction uses MNIST.')
    if 'prior' in (a.same_sampling,a.different_sampling) and not (a.same_sampling==a.different_sampling=='prior' and a.imbalance_factor):
        p.error('Prior-induced sampling requires long-tailed MNIST and both sampling options set to prior.')
    if a.sources>2 and (a.same_sampling!='balanced' or a.different_sampling!='balanced'):p.error('Multiple-source construction uses balanced conditional sampling.')
    if a.method=='trueprior' and not a.imbalance_factor:p.error('TruePrior is the long-tail extra-information diagnostic.')
    if a.method=='range' or a.weight==0:a.method='range';a.weight=0.
    a.output=a.output.resolve();a.data_root=a.data_root.resolve()
    a.output.mkdir(parents=True,exist_ok=True)
    lock=acquire_lock(a.output/'command.lock')
    settings={k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items() if k not in ('download','generate_only','output')}
    record=a.output/'arguments.json'
    if record.exists() and read_json(record)!=settings:
        p.error('This output directory belongs to different parameters. Choose a new --output directory.')
    if not a.generate_only and (a.output/'training_settings.json').exists():
        p.error('Training outputs already exist. Choose a new --output directory.')
    write_json(record,settings)
    env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1')
    base=[sys.executable,'-B','-X','utf8','-u','-m']
    data=a.output/'data'
    generation=['datasets.generate','--dataset',a.dataset,'--data-root',str(a.data_root),'--output',str(data),'--seed',str(a.seed),
                '--pairs-per-source',str(a.pairs_per_source),'--sources',str(a.sources),'--mixing-rate',str(a.mixing_rate),
                '--same-sampling',a.same_sampling,'--different-sampling',a.different_sampling]
    if a.imbalance_factor:generation+=['--imbalance-factor',str(a.imbalance_factor)]
    if a.download:generation+=['--download']
    subprocess.run(base+generation,cwd=ROOT,env=env,check=True)
    if a.generate_only:return
    # No true source proportions, source order, relation law, labels, or imbalance
    # metadata are passed to the optimization process.
    training=['methods.training','--data',str(data/'public'),'--evaluation-data',str(data/'evaluation'),'--output',str(a.output),
              '--dataset',a.dataset,'--method',a.method,'--seed',str(a.seed),'--epochs',str(a.epochs),'--steps-per-epoch',str(a.steps_per_epoch),
              '--learning-rate',str(a.learning_rate),'--weight',str(a.weight),'--pair-batch-size',str(a.pair_batch_size),
              '--instance-batch-size',str(a.instance_batch_size),'--device',a.device]
    if a.method=='trueprior':training+=['--prior',str(data/'private/prior.json')]
    subprocess.run(base+training,cwd=ROOT,env=env,check=True)


if __name__=='__main__':main()
