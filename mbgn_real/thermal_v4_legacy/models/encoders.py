import torch
from torch import nn
from torchvision.models import resnet18
from ..utils import ROOT, digest
from ...thermal_mbgn.model import Residual1D


class VisualEncoder(nn.Module):
    def __init__(self, c, initialize=True):
        super().__init__()
        net = resnet18()  # never requests network weights
        if initialize:
            p = ROOT/c['visual_weights']
            if digest(p) != c['visual_sha256']:
                raise ValueError('Unverified local ResNet weights')
            net.load_state_dict(torch.load(str(p), map_location='cpu'), strict=True)
        gray = nn.Conv2d(1,64,7,2,3,bias=False)
        # Identical response to repeating a single normalized channel three times.
        gray.weight = nn.Parameter(net.conv1.weight.detach().sum(1, keepdim=True))
        net.conv1, net.fc = gray, nn.Identity()
        self.backbone = net
        for name, p in net.named_parameters():
            p.requires_grad_(c['fine_tune']=='full' or
                             (c['fine_tune']=='late' and name.startswith(('layer3.', 'layer4.'))))
        self.project = nn.Sequential(nn.Linear(512,128), nn.LayerNorm(128),
                                     nn.GELU(), nn.Dropout(c['dropout']))
        self.mean, self.std = c['image_mean'], c['image_std']
        self._lock_bn()

    def _lock_bn(self):
        # Even trainable blocks must not pool statistics across B*L.
        for m in self.backbone.modules():
            if isinstance(m, nn.BatchNorm2d):
                m.eval()

    def train(self, mode=True):
        super().train(mode)
        self._lock_bn()
        return self

    def forward(self, x):
        b,l,h,w = x.shape
        z = self.backbone(((x-self.mean)/self.std).reshape(b*l,1,h,w))
        return self.project(z.reshape(b,l,512))


class ElectricalEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv1d(2,32,15,5,7,bias=False), nn.GroupNorm(8,32), nn.SiLU(), nn.MaxPool1d(2),
            Residual1D(32,32,1), Residual1D(32,64,2), Residual1D(64,128,4),
            nn.AdaptiveAvgPool1d(1))

    def forward(self, x):
        b,l,ch,n = x.shape
        return self.encoder(x.reshape(b*l,ch,n)).reshape(b,l,128)


class ThermalEncoder(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.indices = c['scales']
        n = len(self.indices)
        self.mix = nn.Parameter(torch.zeros(n)) if c['heat']=='mix' else None
        self.net = nn.Sequential(nn.Linear(1 if self.mix is not None else n,32),
                                 nn.LayerNorm(32), nn.GELU(), nn.Linear(32,32))

    def forward(self, x):
        x = x[..., self.indices]
        if self.mix is not None:
            x = (x*self.mix.softmax(0)).sum(-1,keepdim=True)
        return self.net(x)


def scalar_encoder(width):
    return nn.Sequential(nn.Linear(1,width),nn.GELU(),nn.Linear(width,width))
