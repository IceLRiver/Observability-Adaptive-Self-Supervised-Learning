from pathlib import Path
"""Paired four-arm direct-distance experiments. Selection uses VAL only."""
import copy,time,json,math
import numpy as np
import torch
from torch.nn.functional import normalize
from core import ROOT,ARMS,load_base,DistanceHead,metrics,json_write
from objectives import observability_weights, view_consistency, layer_innovation_decorrelation

def load(path,device,dtype):
    d=torch.load(path,map_location=device,weights_only=True)
    return {k:v.to(dtype=dtype) if v.is_floating_point() else v for k,v in d.items()}

@torch.inference_mode()
def evaluate(model,data,batch=4096):
    model.eval();errors=[]
    for s in range(0,len(data['features']),batch):
        sl=slice(s,s+batch);rho,_=model(data['features'][sl,0]);ray=data['ray'][sl]
        errors.append((ray[:,:3]+rho[:,None]*ray[:,3:]-data['target'][sl]).norm(dim=1).cpu().numpy())
    return np.concatenate(errors)


def train(which,device,epochs=50,warm_epochs=40,dtype=torch.float64,seed=2027,width=384,run_name=None,warm_only=False,balanced=False,initial_checkpoint=None,multinoise_selection=False,weighted_depth=False,cache_root=None):
    precision='fp64' if dtype==torch.float64 else 'fp32'
    root=ROOT/(run_name or f'runs{which}_{precision}');root.mkdir(exist_ok=True)
    cache=Path(cache_root) if cache_root else ROOT/f'cache{which}';normal=load(cache/'train_3.pt',device,dtype);bad=load(cache/'low_quality.pt',device,dtype)
    val=load(cache/'val_3.pt',device,dtype)
    val_other={s:load(cache/f'val_{s}.pt',device,dtype) for s in (6,9)} if multinoise_selection else {}
    base=load_base(device,dtype)
    torch.manual_seed(seed)
    center=normal['features'][:,0].mean(0);scale=normal['features'][:,0].std(0).clamp_min(1e-8)
    fresh=DistanceHead(base,normal['features'].shape[-1],center,scale,width).to(device=device,dtype=dtype)
    if initial_checkpoint is not None:
        initial_state=torch.load(initial_checkpoint,map_location=device,weights_only=True);fresh.load_state_dict(initial_state['model'])
    n=len(normal['features']);nb=len(bad['features']);best=float('inf')
    common=root/'warm';common.mkdir(exist_ok=True)
    def fit(arm,regime,initial,limit,lr=.0001):
        out=root/(f'{regime}_{arm}' if regime!='warm' else 'warm');out.mkdir(exist_ok=True)
        if (out/'config.json').exists():
            previous=json.loads((out/'config.json').read_text())
            if previous['epochs']!=limit or previous['width']!=width or previous['dtype']!=precision or str(previous['orbit_roots'])!=str(which) or previous['seed']!=seed or previous['normal_train']!=n:
                raise ValueError(f'Existing run configuration differs at {out}; choose a new run directory.')
        if (out/'COMPLETE.json').exists():return torch.load(out/'best.pt',map_location=device,weights_only=True)['model']
        m=copy.deepcopy(fresh);m.load_state_dict(initial);teacher=copy.deepcopy(m).requires_grad_(False).eval()
        optimizer=torch.optim.AdamW(m.parameters(),lr=lr,weight_decay=1e-5)
        scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,limit,eta_min=lr*.03)
        logs=[];start=0;best=float('inf');bad_epochs=0
        if (out/'last.pt').exists():
            state=torch.load(out/'last.pt',map_location=device,weights_only=True);m.load_state_dict(state['model']);teacher.load_state_dict(state['teacher']);optimizer.load_state_dict(state['optimizer']);scheduler.load_state_dict(state['scheduler']);start=state['epoch'];best=state['best'];bad_epochs=state['bad_epochs'];logs=json.loads((out/'log.json').read_text())
        config=dict(orbit_roots=which,arm=arm,regime=regime,dtype=precision,normal_train=n,low_quality_train=nb if regime=='heavy' else 0,epochs=limit,width=width,seed=seed,batch=2048,balanced_family_sampling=balanced,weighted_depth=weighted_depth,initial_checkpoint=str(initial_checkpoint) if initial_checkpoint else None,trainable_parameters=sum(p.numel() for p in m.parameters() if p.requires_grad),frozen_encoder_parameters=sum(p.numel() for p in base.parameters()),prediction='direct terminal range, no orbital catalogue, no routing, no expert calibration',selection='minimum EMA mean VAL RMSE across 3/6/9 arcsec; TEST not read during fitting' if multinoise_selection else 'minimum EMA VAL 3 arcsec RMSE; TEST not read during fitting',ssl='clean EMA distance target, complementary time-subset consistency + layer innovation decorrelation',observability='sample training posterior variance and known augmentation noise; adaptive weights apply to supervised and self-supervised objectives',precision_note='FP32 experiment uses same FP64-generated cached inputs cast to FP32, isolating trainable-head arithmetic; FP64 experiment keeps all neural and geometric arithmetic FP64')
        json_write(out/'config.json',config)
        adaptive=arm in ('precision','joint');ssl=arm in ('ssl','joint')
        quality=observability_weights(normal['variance'])
        features=normal['features'];rays=normal['ray'];targets=normal['target'];source=normal.get('clean_source_index',torch.arange(n,device=device));weight=quality if adaptive else torch.ones(n,device=device,dtype=dtype)
        if adaptive and 'sigma' in normal:weight=weight*(3/normal['sigma']).square()
        if regime=='heavy':
            features=torch.cat((features,bad['features']));rays=torch.cat((rays,bad['ray']));targets=torch.cat((targets,bad['target']));source=torch.cat((source,bad['source_index']))
            wbad=quality[bad['source_index']]*(3/bad['sigma']).square() if adaptive else torch.ones(nb,device=device,dtype=dtype)
            weight=torch.cat((weight,wbad))
        if start==0:
            initial_errors=evaluate(teacher,val)
            initial_scores=[metrics(initial_errors)['rmse_km']]+[metrics(evaluate(teacher,d))['rmse_km'] for d in val_other.values()]
            best=float(np.mean(initial_scores))
            torch.save(dict(model=teacher.state_dict(),epoch=0,config=config),out/'best.pt')
            np.save(out/'best_validation_errors.npy',initial_errors)
        for epoch in range(start,limit):
            tic=time.monotonic();m.train();sums=np.zeros(4);steps=0
            generator=torch.Generator(device=device).manual_seed(seed+epoch)
            if balanced:
                family=normal['family'][source];counts=torch.bincount(normal['family']).clamp_min(1);probability=.5/len(features)+.5*counts[family].to(dtype).rsqrt()/counts[family].to(dtype).rsqrt().sum();permutation=torch.multinomial(probability,len(features),replacement=True,generator=generator)
            else:permutation=torch.randperm(len(features),generator=generator,device=device)
            for idx in permutation.split(2048):
                x=features[idx];rho,layers=m(x[:,0]);ray=rays[idx]
                error=ray[:,:3]+rho[:,None]*ray[:,3:]-targets[idx]
                w=weight[idx];w=w/w.mean().clamp_min(1e-12)
                supervised=(w*error.square().sum(1)/m.y_std.square()).mean()
                consistency=rho.new_zeros(());depth=rho.new_zeros(())
                if ssl:
                    with torch.no_grad():target_rho,_=teacher(normal['features'][source[idx],0])
                    view_rhos=[]
                    for parity in (1,2):view_rhos.append(m(x[:,parity])[0])
                    consistency=view_consistency(rho,view_rhos,target_rho,m.y_std,w)
                    depth=layer_innovation_decorrelation(layers,w if adaptive and weighted_depth else None)
                warm=min(1,(epoch+1)/10)
                loss=supervised+warm*(.05*consistency+.00001*depth)
                assert torch.isfinite(loss)
                optimizer.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.);optimizer.step()
                with torch.no_grad():
                    for tp,mp in zip(teacher.parameters(),m.parameters()):tp.lerp_(mp,.01)
                sums+=np.array([loss.item(),supervised.item(),consistency.item(),depth.item()]);steps+=1
            scheduler.step();e=evaluate(teacher,val);result=metrics(e)
            noise_metrics={str(s):metrics(evaluate(teacher,d)) for s,d in val_other.items()}
            selection_score=float(np.mean([result['rmse_km']]+[v['rmse_km'] for v in noise_metrics.values()]))
            if selection_score<best:
                best=selection_score;bad_epochs=0;torch.save({'model':teacher.state_dict(),'epoch':epoch+1,'config':config},out/'best.pt');np.save(out/'best_validation_errors.npy',e)
            else:bad_epochs+=1
            row=dict(epoch=epoch+1,val=result,val_other_noise=noise_metrics,selection_score_km=selection_score,best_rmse_km=best,seconds=time.monotonic()-tic,losses=dict(zip(('total','supervised','self_supervised','depth'),(sums/steps).tolist())))
            logs.append(row);json_write(out/'log.json',logs)
            torch.save(dict(model=m.state_dict(),teacher=teacher.state_dict(),optimizer=optimizer.state_dict(),scheduler=scheduler.state_dict(),epoch=epoch+1,best=best,bad_epochs=bad_epochs),out/'last.pt')
            print(which,precision,regime,arm,json.dumps(row),flush=True)
            if bad_epochs>=15:break
        json_write(out/'COMPLETE.json',dict(best_validation_rmse_km=best,epochs=len(logs),status='complete'))
        return torch.load(out/'best.pt',map_location=device,weights_only=True)['model']
    initial=fit('supervised','warm',fresh.state_dict(),warm_epochs,lr=.0003) if warm_epochs>0 else fresh.state_dict()
    if warm_only:return initial
    for regime in ('normal','heavy'):
        for arm in ARMS:fit(arm,regime,initial,epochs)
    # All training/selection complete before test is opened.
    summary=[];errors_out={};lo,hi=torch.quantile(normal['variance'],normal['variance'].new_tensor([.25,.75])).cpu().tolist()
    for sigma in (3,6,9):
        test=load(cache/f'test_{sigma}.pt',device,dtype);v=test['variance'].cpu().numpy();groups={'all':np.ones(len(v),bool),'strong':v<=lo,'middle':(v>lo)&(v<=hi),'weak':v>hi}
        for regime in ('normal','heavy'):
            arm_errors={}
            for arm in ARMS:
                m=copy.deepcopy(fresh);state=torch.load(root/f'{regime}_{arm}/best.pt',map_location=device,weights_only=True);m.load_state_dict(state['model']);e=evaluate(m,test);arm_errors[arm]=e;errors_out[f'{regime}_{sigma}_{arm}']=e
            for group,mask in groups.items():
                vals={a:metrics(e[mask]) for a,e in arm_errors.items()}
                order={metric:all(vals['supervised'][metric]>vals[a][metric]>vals['joint'][metric] for a in ('ssl','precision')) for metric in ('rmse_km','mae_km')}
                summary.append(dict(noise_arcsec=sigma,group=group,regime=regime,metrics=vals,strict_order=order))
    json_write(root/'REPORT.json',dict(roots=which,dtype=precision,test=summary,validation_only_selection=True))
    np.savez_compressed(root/'test_errors.npz',**errors_out)
    print('TEST_COMPLETE',which,precision,flush=True)
