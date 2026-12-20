from torch.nn import functional as F


def loss_terms(logits, batch, cfg):
    target = batch['label'].to(logits.device).float()
    bce = F.binary_cross_entropy_with_logits(logits.float(),target,reduction='none',
                                             pos_weight=target.new_tensor([cfg['pos_weight']]))
    if cfg['loss']=='event':
        w = batch['loss_weight'].to(logits.device)
        return (w*bce).sum(), w.sum()
    if cfg['loss']=='focal':
        bce = (1-(-bce).exp()).pow(cfg['focal_gamma'])*bce
    return bce.sum(), target.new_tensor(target.numel())


def loss_fn(logits,batch,cfg):
    numerator,denominator = loss_terms(logits,batch,cfg)
    return numerator/denominator
