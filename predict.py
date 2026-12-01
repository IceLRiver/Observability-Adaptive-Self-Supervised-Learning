"""Standalone FP64 direct range inference. Input: X and times; no target metadata."""
import argparse
import torch,numpy as np
from core import Model,DistanceHead,encode

class Predictor(torch.nn.Module):
    def __init__(self,checkpoint,device='cpu'):
        super().__init__();torch.set_default_dtype(torch.float64)
        packed=torch.load(checkpoint,map_location=device,weights_only=True)
        state=packed['encoder'];stats={k:state[k] for k in ('X_mean','X_std','y_mean','y_std')}
        self.encoder=Model(stats).to(device);self.encoder.load_state_dict(state)
        h=packed['head'];self.head=DistanceHead(self.encoder,len(h['center']),h['center'],h['scale'],packed['width']).to(device);self.head.load_state_dict(h)
        self.eval().requires_grad_(False)
        assert all(p.dtype==torch.float64 for p in self.parameters())
    @torch.inference_mode()
    def forward(self,x,t):
        device=next(self.parameters()).device;x=x.to(device=device,dtype=torch.float64).reshape(-1,40,6);t=t.to(device=device,dtype=torch.float64)
        features=encode(self.encoder,x,t)[:,0];rho,_=self.head(features)
        xyz=x[:,-1,:3]+rho[:,None]*x[:,-1,3:]
        return xyz,rho

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--checkpoint',required=True);ap.add_argument('--input',required=True);ap.add_argument('--output',required=True);ap.add_argument('--device',default='cpu');args=ap.parse_args()
    model=Predictor(args.checkpoint,args.device)
    with np.load(args.input) as d:x=torch.as_tensor(d['X']);t=torch.as_tensor(d['times'])
    xyz=[];rho=[]
    for start in range(0,len(x),512):
        a,b=model(x[start:start+512],t[start:start+512]);xyz.append(a.cpu().numpy());rho.append(b.cpu().numpy())
    np.savez_compressed(args.output,xyz_km=np.concatenate(xyz),range_km=np.concatenate(rho))
if __name__=='__main__':main()
