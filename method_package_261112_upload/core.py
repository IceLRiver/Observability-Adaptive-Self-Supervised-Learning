"""FP64 default. Original KAN encoder, input-only geometry, direct scalar range."""
from pathlib import Path
import sys, math, json
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
ROOT=Path(__file__).resolve().parent
SOURCE=ROOT/'reference'  # archival compatibility; current model uses bundled weights
sys.path.insert(0,str(ROOT/'reference'))
from models import OrbitPhysKAN
ARMS=('supervised','ssl','precision','joint')
DTYPE=torch.float64
MU=398600.4418
RE=6378.137

def setup():
    torch.set_default_dtype(torch.float64)
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    return torch.device('cuda' if torch.cuda.is_available() else 'cpu')

class Model(OrbitPhysKAN):
    def __init__(self,stats,dtype=DTYPE):
        super().__init__(output_dim=1)
        for name,value in stats.items(): self.register_buffer(name,torch.as_tensor(value,dtype=dtype))
        self.time_embed=nn.Linear(3,self.d_model,bias=False)
        self.motion_embed=nn.Linear(18,self.d_model,bias=False)
        nn.init.zeros_(self.time_embed.weight);nn.init.zeros_(self.motion_embed.weight)
        self.register_buffer('triples',torch.tensor([[0,k,39] for k in range(1,39)],dtype=torch.long),persistent=False)
        self.to(dtype=dtype)
    def forward(self,x,t):
        b=len(x);raw=x.reshape(b,40,6)
        z=((x-self.X_mean)/(self.X_std+1e-12)).reshape(b,40,6)
        combined=self.expand_features(z)[:,self.triples].flatten(2)
        tt=t[:,self.triples]/200
        delta=(z-z[:,:1])*x.new_tensor([20,20,20,100,100,100])
        h=self.embed(combined.flatten(0,1)).reshape(b,38,self.d_model)+self.time_embed(tt)+self.motion_embed(delta[:,self.triples].flatten(2))
        layers=[h]; flat=h.flatten(0,1)
        for layer in self.mid_layers:
            flat=flat+layer(flat); layers.append(flat.reshape(b,38,self.d_model))
        tokens=self.norm(h+flat.reshape(b,38,self.d_model))
        rho=self.head((tokens*self.attn_score(tokens).softmax(1)).sum(1))*self.y_std+self.y_mean
        return raw[:,-1,:3]+rho*raw[:,-1,3:],layers

class Adapter(nn.Module):
    def __init__(self,dim):
        super().__init__();self.features=nn.Sequential(nn.Linear(dim,32),nn.SiLU(),nn.Linear(32,dim));self.decoder=nn.Sequential(nn.Linear(dim,64),nn.SiLU(),nn.Linear(64,54))
    def forward(self,tokens):return tokens+self.features(tokens)

def load_base(device,dtype=DTYPE,arm='supervised'):
    if arm!='supervised':raise ValueError('Current four arms share the bundled frozen supervised encoder.')
    state=torch.load(ROOT/'weights/frozen_encoder_fp64.pt',map_location=device,weights_only=True)
    stats={k:state[k] for k in ('X_mean','X_std','y_mean','y_std')}
    model=Model(stats,dtype).to(device)
    model.load_state_dict(state)
    return model.eval().requires_grad_(False)

def pos(q,t):
    a,e,i,O,w,M=q.unbind(-1);phase=M[:,None]+torch.sqrt(MU/a**3)[:,None]*t
    E=phase.clone()
    # Same original 8-iteration convention, now entirely FP64.
    for _ in range(8):E=phase+e[:,None]*torch.sin(E)
    x=a[:,None]*(E.cos()-e[:,None]);y=a[:,None]*torch.sqrt(1-e**2)[:,None]*E.sin()
    cO,sO,ci,si,cw,sw=O.cos(),O.sin(),i.cos(),i.sin(),w.cos(),w.sin()
    p=torch.stack((cO*cw-sO*sw*ci,sO*cw+cO*sw*ci,sw*si),-1)
    v=torch.stack((-cO*sw-sO*cw*ci,-sO*sw+cO*cw*ci,cw*si),-1)
    return x[:,:,None]*p[:,None]+y[:,:,None]*v[:,None]

def variances(q,t,u,ranges,sigma=3.):
    js=[]
    for k in range(6):
        h=.01 if k==0 else 1e-6;dq=torch.zeros_like(q);dq[:,k]=h
        js.append((pos(q+dq,t)-pos(q-dq,t))/(2*h))
    jac=torch.stack(js,-1)
    prior=torch.ones_like(q)*math.pi/180;prior[:,0]=q[:,0]*.01;prior[:,1]=.01
    A=jac*prior[:,None,None,:]
    H=(torch.eye(3,device=q.device)-u[:,:,:,None]*u[:,:,None,:])@A/(ranges[:,:,None,None]*(sigma*math.pi/(180*3600)))
    info=H.transpose(-1,-2)@H;eye=torch.eye(6,device=q.device)
    row=(u[:,-1,None,:]@A[:,-1]).squeeze(1)
    def posterior(information):
        return (row*torch.linalg.solve(information+eye,row.unsqueeze(-1)).squeeze(-1)).sum(-1).clamp_min(0)
    sample=posterior(info.sum(1));tokens=torch.stack([posterior(info[:,[0,k,39]].sum(1)) for k in range(1,39)],1)
    return sample,tokens

def geometry(raw,t,ids):
    """No labels, catalogue, family IDs, or supplied noise level at inference."""
    c,u=raw[:,:,:3],raw[:,:,3:]
    grid=torch.linspace(-1,0,40,device=raw.device,dtype=raw.dtype)[ids]
    basis=torch.stack([grid**k for k in range(4)],1)
    coef=torch.linalg.pinv(basis)@u[:,ids]
    fitted=basis@coef
    noise=(u[:,ids]-fitted).square().mean((1,2)).sqrt().unsqueeze(-1)
    duration=t[:,-1:]-t[:,:1]
    velocity=coef[:,1]/duration;accel=2*coef[:,2]/duration.square()
    return torch.cat((c[:,[0,19,39]].flatten(1)/10000,u[:,[0,19,39]].flatten(1),coef[:,1:].flatten(1)*100,velocity*1000,accel*1e5,duration/200,noise*1e5),1)

@torch.inference_mode()
def encode(base,x,t):
    _,states=base(x.flatten(1),t);tokens=base.norm(states[0]+states[-1]);score=base.attn_score(tokens)
    views=[]
    for parity in (None,0,1):
        ts=tokens if parity is None else tokens[:,parity::2];sc=score if parity is None else score[:,parity::2]
        pooled=(ts*sc.softmax(1)).sum(1)
        ids=list(range(40)) if parity is None else sorted(set([0,39]+list(range(parity,40,2))))
        views.append(torch.cat((pooled,geometry(x,t,ids)),1))
    return torch.stack(views,1)

class DistanceHead(nn.Module):
    """Frozen original KAN encoder + trainable nonlinear direct range readout."""
    def __init__(self,base,feature_dim,center,scale,width=384):
        import copy
        super().__init__();self.head=copy.deepcopy(base.head).requires_grad_(True)
        self.register_buffer('center',center);self.register_buffer('scale',scale)
        self.register_buffer('y_mean',base.y_mean.clone());self.register_buffer('y_std',base.y_std.clone())
        self.net=nn.Sequential(nn.Linear(feature_dim,width),nn.SiLU(),nn.Linear(width,width),nn.SiLU(),nn.Linear(width,64))
        nn.init.zeros_(self.net[-1].weight);nn.init.zeros_(self.net[-1].bias)
    def forward(self,features):
        z=(features-self.center)/self.scale
        a=self.net[1](self.net[0](z));b=self.net[3](self.net[2](a));innovation=self.net[4](b)
        distance=self.head(features[:,:64]+innovation).squeeze(-1)*self.y_std+self.y_mean
        return distance,(a,b)

def metrics(errors):
    e=np.asarray(errors,dtype=np.float64)
    assert np.isfinite(e).all()
    return {'n':int(len(e)),'rmse_km':float(np.sqrt(np.mean(e*e))),'mae_km':float(e.mean()),'p95_km':float(np.quantile(e,.95)),'max_km':float(e.max())}

def json_write(path,value):
    path=Path(path);temp=path.with_suffix('.tmp');temp.write_text(json.dumps(value,indent=2,ensure_ascii=False));temp.replace(path)
