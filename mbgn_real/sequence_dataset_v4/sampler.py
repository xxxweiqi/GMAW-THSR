"""Sampling affects train iterators only. Never change persisted split rows."""
import numpy as np
from torch.utils.data import Sampler


class BalancedEpoch(Sampler):
    def __init__(self,dataset,ratio=2.,seed=42):
        if dataset.role!='train' or ratio<0:
            raise ValueError('Only training may be balanced')
        self.seed,self.epoch=seed,0
        t=dataset.samples
        self.positive=np.flatnonzero(t.label==1)
        if not len(self.positive):
            raise ValueError('No positive examples')
        self.pools=[np.flatnonzero((t.label==0)&(t.phase==k)) for k in ['pre','recovery','stable']]
        self.count=min(round(ratio*len(self.positive)),sum(map(len,self.pools)))

    def set_epoch(self,epoch):
        self.epoch=int(epoch)

    def __len__(self):
        return self.count+len(self.positive)

    def __iter__(self):
        rng=np.random.default_rng([self.seed,self.epoch])
        pools=[list(rng.permutation(ids)) for ids in self.pools]
        picks=[]
        while len(picks)<self.count:
            for j in rng.permutation(len(pools)):
                if pools[j]:
                    picks.append(pools[j].pop())
                    if len(picks)==self.count:
                        break
        return iter(rng.permutation(list(self.positive)+picks).tolist())
