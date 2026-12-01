"""Generate FP64 training observations, 36-family data, and reproducible feature caches."""
import json,math
from pathlib import Path
import numpy as np
import torch
from torch.nn.functional import normalize
from core import ROOT,SOURCE,setup,pos,variances,load_base,encode,json_write,RE

@torch.inference_mode()
def regenerate18(device):
    out=ROOT/'data18';out.mkdir(exist_ok=True)
    for p in sorted((SOURCE/'dataset_fixed_duration_261109/train').glob('block_*.npz')):
        dest=out/'train'/p.name
        if dest.exists():continue
        dest.parent.mkdir(exist_ok=True)
        with np.load(p) as d:
            q=torch.as_tensor(d['target_elements'],device=device);cq=torch.as_tensor(d['cam_elements'],device=device)
            t=torch.as_tensor(d['times'],device=device,dtype=torch.float64);family=d['orbit_family'].astype(np.int64)
        c,r=pos(cq,t),pos(q,t);u=normalize(r-c,dim=-1);rho=(r-c).norm(dim=-1)
        seed=26111200+int(p.stem.split('_')[-1]);g=torch.Generator(device=device).manual_seed(seed)
        noisy=normalize(u+torch.randn(u.shape,device=device,generator=g)*(3*math.pi/(180*3600)),dim=-1)
        var,tokens=variances(q,t,noisy,rho)
        np.savez_compressed(dest,X=torch.cat((c,noisy),-1).cpu().numpy(),times=t.cpu().numpy(),target_xyz=r[:,-1].cpu().numpy(),target_elements=q.cpu().numpy(),cam_elements=cq.cpu().numpy(),orbit_family=family,radial_variance_km2=var.cpu().numpy(),token_radial_variance_km2=tokens.cpu().numpy())
        print('regenerate18',p.name,flush=True)
    json_write(out/'config.json',dict(normal_train=96000,additional_low_quality=192000,normal_noise_arcsec=3,low_quality_noise_arcsec=[30,60,120,300],replicates_per_noise=2,weak_source='FP64 normal TRAIN Q75 radial variance, 24000 arcs',precision='FP64 resimulation from original TRAIN metadata; original 8 Kepler iterations',validation='original immutable split promoted to FP64',test='original immutable split promoted to FP64',note='Training noise redrawn deterministically; test legacy FP32 quantization cannot be recovered.'))


def catalogue36():
    old=json.loads((ROOT/'reference/target_orbits6l_test.json').read_text())['orbits']
    values=np.array([[o['a'],o['e'],o['i_deg'],o['raan_deg'],o['argp_deg']] for o in old])
    result=[dict(o,idx=i) for i,o in enumerate(old)]
    # Keep every original orbit and insert 18 distinct interpolated roots in the same envelope.
    for a in np.linspace(12000,20000,37)[1::2]:
        v=[float(np.interp(a,values[:,0],values[:,k])) for k in range(1,5)]
        result.append(dict(idx=len(result),a=float(a),e=v[0],i_deg=v[1],raan_deg=v[2],argp_deg=v[3],construction='interpolated root within original envelope'))
    assert len(result)==36 and len(set(o['a'] for o in result))==36
    return result

@torch.inference_mode()
def generate36(device,total=240000):
    out=ROOT/'data36';out.mkdir(exist_ok=True)
    if (out/'config.json').exists():
        previous=json.loads((out/'config.json').read_text())
        if previous['total']!=total:raise ValueError('36-root dataset size differs; use a new dataset directory.')
    if (out/'COMPLETE.json').exists():return
    cat=catalogue36()
    json_write(out/'catalogue36.json',{'orbits':cat})
    json_write(out/'config.json',dict(total=total,train=int(.8*total),val=int(.1*total),test=total-int(.9*total),families=36,policy='18 retained original roots plus 18 new interpolated roots; TRAIN fixed roots and 1 degree phases; VAL/TEST perturb a ±0.1%, e ±0.0001, four angles ±0.05 deg',split='original deterministic disjoint phase-pair hash buckets, 80/10/10',dtype='float64',duration_s=[20,200],points=40,noise_arcsec=3,camera_altitude_km=700,range_max_km=10000,visibility='original outward criterion',propagation='same original 8 fixed-point iterations in FP64',test_protocol='new 36-family test; original 18-family test unchanged'))
    nums=[int(.8*total),int(.1*total),total-int(.8*total)-int(.1*total)]
    for split,n,seed in zip(('train','val','test'),nums,(361112,361113,361114)):
        folder=out/split;folder.mkdir(exist_ok=True);rng=np.random.default_rng(seed)
        for start in range(0,n,1000):
            dest=folder/f'block_{start//1000:04d}.npz'
            # Advance RNG deterministically even when resuming an existing shard.
            chunks=[];collected=0;need=min(1000,n-start)
            while collected<need:
                b=8192;family=rng.integers(0,36,b);cp=rng.integers(0,360,b);tp=rng.integers(0,360,b)
                bucket=((cp*360+tp)*2654435761%4294967296)%10
                allowed=bucket<8 if split=='train' else bucket==8 if split=='val' else bucket==9
                cq=np.zeros((b,6));cq[:,0]=RE+700;cq[:,5]=np.deg2rad(cp)
                nominal=np.array([[cat[k]['a'],cat[k]['e'],*np.deg2rad([cat[k]['i_deg'],cat[k]['raan_deg'],cat[k]['argp_deg']]),np.deg2rad(m)] for k,m in zip(family,tp)])
                q=nominal.copy()
                if split!='train':
                    delta=rng.uniform(-1,1,(b,6));q[:,0]*=1+.001*delta[:,0];q[:,1]+=.0001*delta[:,1];q[:,2:]+=np.deg2rad(.05)*delta[:,2:]
                duration=rng.uniform(20,200,b);t=duration[:,None]*np.linspace(0,1,40)
                q,cq,t=[torch.as_tensor(a,device=device) for a in (q,cq,t)]
                c,r=pos(cq,t),pos(q,t);d=r-c;rho=d.norm(dim=-1)
                outward=(c*d).sum(-1)/rho;limit=(c.square().sum(-1)-RE**2).sqrt()
                valid=((rho<=10000)&(outward>limit)).all(1)&torch.as_tensor(allowed,device=device)
                ids=valid.nonzero().flatten()[:need-collected]
                if not len(ids):continue
                c,r,rho,t,q,cq=[a[ids] for a in (c,r,rho,t,q,cq)]
                u=normalize(r-c,dim=-1);noise=torch.as_tensor(rng.normal(size=tuple(u.shape)),device=device)
                noisy=normalize(u+noise*(3*math.pi/(180*3600)),dim=-1)
                var,tokens=variances(q,t,noisy,rho)
                vals=dict(X=torch.cat((c,noisy),-1),times=t,target_xyz=r[:,-1],target_elements=q,cam_elements=cq,radial_variance_km2=var,token_radial_variance_km2=tokens)
                d={k:v.cpu().numpy() for k,v in vals.items()};d['orbit_family']=family[ids.cpu().numpy()];d['nominal_target_elements']=nominal[ids.cpu().numpy()]
                chunks.append(d);collected+=len(ids)
            if not dest.exists():np.savez_compressed(dest,**{k:np.concatenate([d[k] for d in chunks]) for k in chunks[0]})
            print('generate36',split,start+collected,n,flush=True)
    json_write(out/'COMPLETE.json',{'status':'complete','total':total})

@torch.inference_mode()
def prepare_cache(which,device):
    out=ROOT/f'cache{which}';out.mkdir(exist_ok=True)
    base=load_base(device)
    data=ROOT/f'data{which}'
    for split in ('train','val','test'):
        sigmas=(3,) if split=='train' else (3,6,9)
        if all((out/f'{split}_{sigma}.pt').exists() for sigma in sigmas):continue
        paths=sorted((data/split).glob('block_*.npz'))
        if which==18 and split!='train':paths=sorted((SOURCE/f'dataset_fixed_duration_261109/{split}').glob('block_*.npz'))
        assert paths
        stores={s:{} for s in sigmas}
        rng=torch.Generator(device=device).manual_seed(261112 if split=='test' else 261121)
        for path in paths:
            with np.load(path) as d:
                x=torch.as_tensor(d['X'],device=device,dtype=torch.float64).reshape(-1,40,6);t=torch.as_tensor(d['times'],device=device,dtype=torch.float64)
                target=torch.as_tensor(d['target_xyz'],device=device,dtype=torch.float64);target=target[:,-1] if target.ndim==3 else target
                family=torch.as_tensor(d['orbit_family'],device=device,dtype=torch.long)
                if 'radial_variance_km2' in d:var=torch.as_tensor(d['radial_variance_km2'],device=device)
                elif split=='val':
                    with np.load(SOURCE/'stage4/precision/val'/path.name) as pr:var=torch.as_tensor(pr['radial_variance_km2'],device=device)
                else:var=None
            noise=torch.randn(x[:,:,3:].shape,generator=rng,device=device)
            for sigma in sigmas:
                raw=x.clone()
                if sigma>3:raw[:,:,3:]=normalize(x[:,:,3:]+noise*(math.sqrt(sigma*sigma-9)*math.pi/(180*3600)),dim=-1)
                feats=torch.cat([encode(base,raw[s:s+512],t[s:s+512]) for s in range(0,len(raw),512)])
                values=dict(features=feats,ray=raw[:,-1],target=target,family=family)
                if var is not None:values['variance']=var
                for k,v in values.items():stores[sigma].setdefault(k,[]).append(v.cpu())
            print('cache',which,split,path.name,flush=True)
        for sigma,values in stores.items():
            d={k:torch.cat(v) for k,v in values.items()}
            if 'variance' not in d:
                with np.load(SOURCE/'stage4/complementary_test_results/test_errors_and_observability.npz') as old:d['variance']=torch.as_tensor(old['variance_km2'],dtype=torch.float64)
            torch.save(d,out/f'{split}_{sigma}.pt')
    if (out/'low_quality.pt').exists():return
    normal=torch.load(out/'train_3.pt',weights_only=True);hi=torch.quantile(normal['variance'],.75)
    selected=normal['variance']>=hi
    # Exactly eight replicas: 192k for 18 roots, 384k for 36 roots.
    recipe={'indices':selected.nonzero().flatten(),'sigmas':torch.tensor([30.,60.,120.,300.]*2),'seed':26111231}
    torch.save(recipe,out/'augmentation_recipe.pt')
    stores={};offset=0
    for path in sorted((data/'train').glob('block_*.npz')):
        with np.load(path) as d:
            n=len(d['X']);ids=selected[offset:offset+n].nonzero().flatten()
            if not len(ids):offset+=n;continue
            x=torch.as_tensor(d['X'][ids.numpy()],device=device).reshape(-1,40,6);t=torch.as_tensor(d['times'][ids.numpy()],device=device)
            target=torch.as_tensor(d['target_xyz'][ids.numpy()],device=device)
        for rep,sigma in enumerate(recipe['sigmas'].tolist()):
            g=torch.Generator(device=device).manual_seed(26111231+int(path.stem.split('_')[-1])*100+rep)
            raw=x.clone();raw[:,:,3:]=normalize(x[:,:,3:]+torch.randn(x[:,:,3:].shape,generator=g,device=device)*(math.sqrt(sigma*sigma-9)*math.pi/(180*3600)),dim=-1)
            feats=encode(base,raw,t)
            values=dict(features=feats,ray=raw[:,-1],target=target,source_index=(ids+offset).to(device),sigma=torch.full((len(ids),),sigma,device=device),variance=normal['variance'][ids+offset].to(device))
            for k,v in values.items():stores.setdefault(k,[]).append(v.cpu())
        offset+=n
        print('low_quality',which,path.name,flush=True)
    d={k:torch.cat(v) for k,v in stores.items()};assert len(d['features'])>len(normal['features'])
    torch.save(d,out/'low_quality.pt')
    json_write(out/'COMPLETE.json',dict(normal_train=len(normal['features']),low_quality_train=len(d['features']),dtype='float64',weak_threshold_km2=float(hi),low_quality_sigmas_arcsec=[30,60,120,300],replicates_per_noise=2))
