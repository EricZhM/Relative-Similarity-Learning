import math
import torch

def uniform(p,eps=1e-8):
    mu=p.float().mean(0);v=(mu+eps)/(1+len(mu)*eps)
    return -math.log(len(mu))-v.log().mean()


def prior(p,pi,eps=1e-8):
    mu=p.float().mean(0);v=((mu+eps)/(1+len(mu)*eps)).sort().values;target=pi.sort().values
    return (target*(target.log()-v.log())).sum()

