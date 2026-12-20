import torch
from torch import nn
from torch.nn import functional as F


class CausalBlock(nn.Module):
    def __init__(self, kernel, dilation, dropout):
        super().__init__()
        self.left = (kernel-1)*dilation
        self.conv = nn.Conv1d(128,128,kernel,dilation=dilation)
        self.post = nn.Sequential(nn.LayerNorm(128),nn.GELU(),nn.Dropout(dropout))

    def forward(self, x):
        z = self.conv(F.pad(x.transpose(1,2), (self.left,0)))
        return x + self.post(z.transpose(1,2))


class Recurrent(nn.Module):
    def __init__(self, kind):
        super().__init__()
        self.net = {'gru':nn.GRU,'lstm':nn.LSTM}[kind](128,128,batch_first=True)

    def forward(self,x):
        return self.net(x)[0]


def temporal(c,kind):
    if kind == 'none':
        return nn.Identity()
    if kind == 'tcn':
        return nn.Sequential(*(CausalBlock(c['kernel_size'],d,c['dropout']) for d in c['dilations']))
    return Recurrent(kind)


class Pool(nn.Module):
    def __init__(self, attention):
        super().__init__()
        self.score = nn.Sequential(nn.Linear(256,128),nn.GELU(),nn.Linear(128,1)) if attention else None

    def forward(self,x):
        # A single terminal query. Its entire window ends at the decision time.
        if self.score is None:
            alpha = x.new_full(x.shape[:2], 1/x.size(1))
        else:
            alpha = self.score(x).squeeze(-1).float().softmax(1)
        context = (alpha.unsqueeze(-1)*x).sum(1)
        return torch.cat([x[:,-1],context], dim=-1), alpha
