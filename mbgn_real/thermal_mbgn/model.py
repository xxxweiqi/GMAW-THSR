"""Binary MBGN-inspired network. No position, delay or registration inputs."""
from typing import Optional
import torch
from torch import nn
from torchvision.models import resnet18

WIDTH = 256
TAUS = (0.15, 0.35, 0.75, 1.50)


class Residual1D(nn.Module):
    def __init__(self, source, target, dilation):
        super().__init__()
        self.main = nn.Sequential(
            nn.Conv1d(source, target, 7, 2, 3*dilation, dilation, bias=False),
            nn.GroupNorm(8, target), nn.SiLU(),
            nn.Conv1d(target, target, 7, 1, 3*dilation, dilation, bias=False),
            nn.GroupNorm(8, target))
        self.shortcut = nn.Sequential(nn.Conv1d(source, target, 1, 2, bias=False),
                                      nn.GroupNorm(8, target))
        self.act = nn.SiLU()

    def forward(self, x):
        return self.act(self.main(x) + self.shortcut(x))


class WaveEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv1d(2,32,15,5,7,bias=False),
                                  nn.GroupNorm(8,32),nn.SiLU(),nn.MaxPool1d(2))
        self.layers = nn.ModuleList([Residual1D(a,b,d) for a,b,d in
                                     [(32,32,1),(32,64,2),(64,128,4),(128,256,8)]])

    def forward(self, x):
        x = self.stem(x)
        features = []
        for layer in self.layers:
            x = layer(x)
            features.append(x.mean(-1))
        return features[-2:]


class VisualEncoder(nn.Module):
    def __init__(self, pretrained):
        super().__init__()
        # torchvision 0.11 on the training workstation. Newer versions use weights.
        if pretrained:
            try:
                from torchvision.models import ResNet18_Weights
            except ImportError:
                net = resnet18(pretrained=True)
            else:
                net = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
        else:
            net = resnet18()
        self.to3 = nn.Sequential(net.conv1,net.bn1,net.relu,net.maxpool,
                                 net.layer1,net.layer2,net.layer3)
        self.stage4 = net.layer4

    def forward(self, image):
        v3 = self.to3(image)
        return v3, self.stage4(v3)


def projection(dim):
    return nn.Sequential(nn.Linear(dim,WIDTH),nn.SiLU(),nn.LayerNorm(WIDTH))


class SameScale(nn.Module):
    def __init__(self):
        super().__init__()
        self.reduce = nn.Sequential(nn.Linear(2*WIDTH,WIDTH),nn.SiLU())
        self.ff = nn.Sequential(nn.LayerNorm(WIDTH),nn.Linear(WIDTH,2*WIDTH),
                                nn.SiLU(),nn.Linear(2*WIDTH,WIDTH))

    def forward(self, signal, vision):
        x = self.reduce(torch.cat((signal,vision),dim=-1))
        return x + self.ff(x)


class WeightedSum(nn.Module):
    def __init__(self,n):
        super().__init__()
        self.w = nn.Parameter(torch.ones(n))

    def forward(self, *x):
        w = self.w.relu()
        return sum(v*a for v,a in zip(x,w)) / (w.sum()+1e-4)


class BiFPN(nn.Module):
    def __init__(self):
        super().__init__()
        self.p3, self.p4 = SameScale(), SameScale()
        self.up, self.down = projection(WIDTH), projection(WIDTH)
        self.top, self.bottom = WeightedSum(2), WeightedSum(3)

    def forward(self, signal, vision):
        p3 = self.p3(signal[:,0],vision[0])
        p4 = self.p4(signal[:,1],vision[1])
        t3 = self.top(p3,self.up(p4))
        b4 = self.bottom(p4,self.down(t3),p4)
        return t3+b4


class ThermalMBGN(nn.Module):
    """mode: none, short_power, history. Context features standardized on train only.

    Image [B,3,224,224], waveform [B,2,10000], optional context [B,4].
    Output is a logit per anchor. Heat *only* conditions the gate.
    """
    def __init__(self, mode="history", pretrained=False):
        super().__init__()
        if mode not in ("none","short_power","history"):
            raise ValueError(mode)
        self.mode = mode
        self.vision = VisualEncoder(pretrained)
        self.wave = WaveEncoder()
        self.s_proj = nn.ModuleList([projection(128),projection(256)])
        self.v_proj = nn.ModuleList([projection(256),projection(512)])
        self.bifpn = BiFPN()
        self.attention = nn.MultiheadAttention(WIDTH,4,batch_first=True)
        self.head = nn.Sequential(nn.LayerNorm(2*WIDTH),nn.Linear(2*WIDTH,WIDTH),
                                  nn.SiLU(),nn.Dropout(.25),nn.Linear(WIDTH,1))
        self.conditioner = None
        if mode!="none":
            self.conditioner = nn.Sequential(nn.Linear(4,32),nn.SiLU(),nn.Linear(32,2*WIDTH))
            # Exactly the same initial gate as the unconditioned control.
            nn.init.zeros_(self.conditioner[-1].weight)
            nn.init.zeros_(self.conditioner[-1].bias)

    def forward(self, image, signal, context: Optional[torch.Tensor]=None, inspect=False):
        b = image.shape[0]
        if image.shape != (b,3,224,224) or signal.shape != (b,2,10000):
            raise ValueError("Expected [B,3,224,224] image and [B,2,10000] waveform")
        if (self.conditioner is None) != (context is None):
            raise ValueError("Supply a context only for a conditioned model")
        signal_tokens = torch.stack([p(s) for p,s in zip(self.s_proj,self.wave(signal))],1)
        visual = [p(v.flatten(2).transpose(1,2)) for p,v in zip(self.v_proj,self.vision(image))]
        pyramid = self.bifpn(signal_tokens,[v.mean(1) for v in visual])
        keys = torch.cat(visual,1)
        score,weights = self.attention(signal_tokens,keys,keys,need_weights=inspect)
        if context is not None:
            if context.shape!=(b,4):
                raise ValueError("Expected four context features per sample")
            score = score+self.conditioner(context).reshape(b,2,WIDTH)
        gate = torch.sigmoid(score)
        gated = (signal_tokens*gate).mean(1)
        logits = self.head(torch.cat((pyramid,gated),1)).squeeze(-1)
        if inspect:
            return logits, dict(gate=gate,attention=weights,bifpn=pyramid,queries=signal_tokens)
        return logits

