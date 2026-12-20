import torch
from torch import nn


class Fusion(nn.Module):
    def __init__(self, widths, c):
        super().__init__()
        self.names = list(widths)
        self.kind = c['fusion']
        size = sum(widths.values())
        if self.kind == 'gated':
            self.gate = nn.Linear(size,len(widths))
        elif self.kind == 'cross':
            self.tokens = nn.ModuleDict({k:nn.Linear(w,64) for k,w in widths.items()})
            self.cross = nn.MultiheadAttention(64,4,batch_first=True)
            size = 64*len(widths)
        self.project = nn.Sequential(nn.Linear(size,256),nn.LayerNorm(256),
                                     nn.GELU(),nn.Dropout(c['dropout']))

    def forward(self, parts):
        xs = [parts[k] for k in self.names]
        z = torch.cat(xs,-1)
        aux = {}
        if self.kind == 'gated':
            g = self.gate(z).softmax(-1)
            z = torch.cat([x*g[...,i:i+1] for i,x in enumerate(xs)],-1)
            aux['gates'] = g
        elif self.kind == 'cross':
            b,l = z.shape[:2]
            t = torch.stack([self.tokens[k](parts[k]) for k in self.names],2).reshape(b*l,len(xs),64)
            out, a = self.cross(t,t,t)
            z = (t+out).reshape(b,l,-1)
            aux['cross'] = a.reshape(b,l,len(xs),len(xs))
        return self.project(z), aux
