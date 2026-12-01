"""TRAIN-only mild views plus >normal severe views. Legacy tests unchanged."""
import math
import torch,numpy as np
from torch.nn.functional import normalize
from core import ROOT,load_base,encode,json_write

@torch.inference_mode()
def run(device):
    out=ROOT/'cache36multinoise';out.mkdir(exist_ok=True)
    if (out/'COMPLETE.json').exists():return
    base=load_base(device);normal=torch.load(ROOT/'cache36/train_3.pt',weights_only=True);n=len(normal['features'])
    lows=torch.load(ROOT/'cache36/low_quality.pt',weights_only=True)
    threshold=torch.quantile(normal['variance'],.75);selected=normal['variance']>=threshold
    mild={6:[],9:[]};extra={};offset=0
    for path in sorted((ROOT/'data36/train').glob('block_*.npz')):
        with np.load(path) as d:
            x=torch.as_tensor(d['X'],device=device).reshape(-1,40,6);t=torch.as_tensor(d['times'],device=device);target=torch.as_tensor(d['target_xyz'],device=device)
        ids=selected[offset:offset+len(x)].nonzero().flatten().to(device);shard=int(path.stem.split('_')[-1])
        for sigma in (6,9):
            generator=torch.Generator(device=device).manual_seed(36111299+shard*100+sigma)
            raw=x.clone();raw[:,:,3:]=normalize(x[:,:,3:]+torch.randn(x[:,:,3:].shape,generator=generator,device=device)*(math.sqrt(sigma*sigma-9)*math.pi/(180*3600)),dim=-1)
            features=torch.cat([encode(base,raw[s:s+512],t[s:s+512]) for s in range(0,len(raw),512)])
            mild[sigma].append((features.cpu(),raw[:,-1].cpu()))
        for rep in range(8,16):
            sigma=(30,60,120,300)[rep%4];generator=torch.Generator(device=device).manual_seed(26111231+shard*100+rep)
            raw=x[ids].clone();raw[:,:,3:]=normalize(raw[:,:,3:]+torch.randn(raw[:,:,3:].shape,generator=generator,device=device)*(math.sqrt(sigma*sigma-9)*math.pi/(180*3600)),dim=-1)
            features=encode(base,raw,t[ids]);index=ids.cpu()+offset
            values=dict(features=features.cpu(),ray=raw[:,-1].cpu(),target=target[ids].cpu(),source_index=index,sigma=torch.full((len(ids),),float(sigma)),variance=normal['variance'][index])
            for k,v in values.items():extra.setdefault(k,[]).append(v)
        offset+=len(x);print('multinoise cache',path.name,flush=True)
    variants=[dict(normal,sigma=torch.full((n,),3.),clean_source_index=torch.arange(n))]
    for sigma,parts in mild.items():
        d=dict(normal);d['features']=torch.cat([p[0] for p in parts]);d['ray']=torch.cat([p[1] for p in parts]);d['sigma']=torch.full((n,),float(sigma));d['clean_source_index']=torch.arange(n);variants.append(d)
    training={k:torch.cat([d[k] for d in variants]) for k in variants[0]};torch.save(training,out/'train_3.pt')
    additional={k:torch.cat(v) for k,v in extra.items()};poor={k:torch.cat((lows[k],additional[k])) for k in lows}
    torch.save(poor,out/'low_quality.pt')
    for split in ('val','test'):
        for sigma in (3,6,9):
            dest=out/f'{split}_{sigma}.pt'
            if not dest.exists():dest.symlink_to(ROOT/f'cache36/{split}_{sigma}.pt')
    json_write(out/'COMPLETE.json',dict(roots=36,normal_train=len(training['features']),severe_train=len(poor['features']),normal_noise_arcsec=[3,6,9],severe_noise_arcsec=[30,60,120,300],severe_replicates_per_level=4,feature_dtype='float64',seed_mild=36111299,seed_severe=26111231,recipe='Mild seed=36111299+shard*100+sigma. Severe seed=26111231+shard*100+rep, rep0..15; weak TRAIN Q75; shared all four arms. Same underlying trajectories replicated; no new independent orbit count.'))
    assert len(poor['features'])>len(training['features'])
