import torch
from torch import nn
from .encoders import VisualEncoder, ElectricalEncoder, ThermalEncoder, scalar_encoder
from .temporal import temporal, Pool
from .fusion import Fusion


class MultimodalModel(nn.Module):
    def __init__(self,c,initialize=True):
        super().__init__()
        self.c = c
        self.branches = nn.ModuleDict()
        self.times = nn.ModuleDict()
        widths = {}
        if c['image']:
            self.branches['images'] = VisualEncoder(c, initialize)
            widths['images'] = 128
            if c['image']=='sequence':
                self.times['images'] = temporal(c,c['visual_time'])
        if c['signal']:
            self.branches['signals'] = ElectricalEncoder()
            widths['signals'] = 128
            if c['signal']=='sequence':
                self.times['signals'] = temporal(c,c['electrical_time'])
        for name,key,n in [('power','power',16),('thermal','heat',32),('delta_t','delta',8)]:
            if c[key]:
                self.branches[name] = ThermalEncoder(c) if name=='thermal' else scalar_encoder(n)
                widths[name] = n
        if not widths:
            raise ValueError('No active modality')
        self.fusion = Fusion(widths,c)
        self.pool = Pool(c['attention'])
        self.classifier = nn.Sequential(nn.Linear(512,128),nn.LayerNorm(128),
                                        nn.GELU(),nn.Dropout(c['dropout']),nn.Linear(128,1))

    def forward(self, *, images=None, signals=None, power=None, thermal=None, delta_t=None, explain=False):
        inputs = dict(images=images, signals=signals, power=power, thermal=thermal, delta_t=delta_t)
        parts = {}
        for name,enc in self.branches.items():
            x = inputs[name]
            if x is None:
                raise ValueError('Missing input '+name)
            current = name in ('images','signals') and name not in self.times
            if name=='delta_t':
                x = x.unsqueeze(-1)
            z = enc(x[:,-1:] if current else x)
            parts[name] = self.times[name](z) if name in self.times else z
        length = max(x.size(1) for x in parts.values())
        for key,x in parts.items():
            if x.size(1) != length:
                if x.size(1)!=1 or key not in ('images','signals') or key in self.times:
                    raise ValueError('Unaligned branch lengths')
                # E2: never broadcast the last image into earlier electrical tokens.
                parts[key] = torch.nn.functional.pad(x,(0,0,length-1,0))
        fused, extra = self.fusion(parts)
        final, alpha = self.pool(fused)
        logits = self.classifier(final).squeeze(-1)
        if not explain:
            return logits
        extra.update(parts, fused=fused, final=final, attention=alpha)
        if 'thermal' in parts and self.branches['thermal'].mix is not None:
            extra['scale_weights'] = self.branches['thermal'].mix.softmax(0)
        return logits, extra


def build_model(config, initialize=True):
    return MultimodalModel(config,initialize)
