"""Load real batches for both roles. No model, prediction, or optimization."""
import json
import torch
from .adapter import loader,selected,membership,config
from .build import OUT,ROLES,require,table
from ..thermal_v4.utils import digest,save_json


def check():
    torch.set_num_threads(2)
    membership()
    c = config('E6',seed=42)
    try:
        loader(c,'test')
    except ValueError:
        pass
    else:
        raise AssertionError('Unexpected test loader')
    result = {}
    for role in ROLES:
        source = table(OUT/(role+'.csv'))
        dl = loader(c,role)
        require(source.equals(dl.dataset.samples),role+' member drift')
        ids = list(dl.sampler)
        require(sorted(ids)==list(range(len(source))),role+' replacement')
        require(role=='train' or ids==sorted(ids),role+' order')
        batch = next(iter(dl))
        expected = dict(images=[4,8,224,224],signals=[4,8,2,10000],thermal=[4,8,4],
                        power=[4,8,1],delta_t=[4,8],label=[4],loss_weight=[4])
        for key,shape in expected.items():
            require(list(batch[key].shape)==shape and torch.isfinite(batch[key]).all().item(),role+' '+key)
        for m in batch['meta']:
            require(len(m['frame_paths'])==len(set(m['frame_paths']))==8,'Repeated image in window')
        labels = source.set_index('sample_id').label
        require(batch['label'].tolist()==[int(labels[m['sample_id']]) for m in batch['meta']], 'Batch labels')
        shared = selected(role,8,True)
        for length in (1,4,16):
            require(selected(role,length,True).anchor.equals(shared.anchor),'Changed common anchors')
        result[role] = dict(samples=len(source),batches=len(dl),real_batch_shapes=expected,
                            unique_sampler_indices=len(set(ids)),common_anchors=len(shared),
                            sha256=digest(OUT/(role+'.csv')))
        print(role,len(source),len(dl),tuple(batch['images'].shape),'OK',flush=True)
    save_json(OUT/'batch_check.json',result)


if __name__=='__main__':
    check()
