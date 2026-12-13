"""Sequential training queue. Checkpoints include optimizer and RNG for resumption."""
import math
import time
import torch
from torch import nn
import numpy as np
from diffusion.train import ROOT,model,schedule,condition,summarize

class Transformer(nn.Module):
    def __init__(self):
        super().__init__()
        self.inp=nn.Linear(6,64)
        self.cond=nn.Linear(11,64)
        self.pos=nn.Parameter(torch.randn(1,24,64))
        layer=nn.TransformerEncoderLayer(64,4,128,dropout=0.,batch_first=True)
        self.body=nn.TransformerEncoder(layer,3)
        self.out=nn.Linear(64,6)
    def forward(self,x,t,global_cond):
        ctx=self.cond(torch.cat([global_cond,t[:,None]/100],1))
        return self.out(self.body(self.inp(x)+ctx[:,None]+self.pos))

def create(kind):
    net,enc=model()
    return (Transformer() if kind=='dit' else net),enc

def save(obj,path):
    tmp=path.with_suffix('.tmp')
    torch.save(obj,tmp)
    tmp.replace(path)

def fit(kind,n,seed,images):
    dest=ROOT/'runs'/f'{kind}-{n}-{seed}.pt'
    partial=dest.with_suffix('.partial')
    if dest.exists():
        return
    torch.manual_seed(seed)
    net,encoder=create(kind)
    with np.load('data.npz') as data:
        q,u=[torch.tensor(data[k][:n],dtype=torch.float32) for k in ('q','u')]
    m,s=u.mean((0,1)),u.std((0,1)).clamp_min(.01)
    q=((q[:,::22]-m)/s).reshape(-1,6)
    target=((u-m)/s).reshape(-1,22,6)
    target=torch.cat([target,target[:,-1:].expand(-1,2,6)],1)
    alpha=schedule()
    opt=torch.optim.AdamW([dict(params=net.parameters(),lr=.001),
                          dict(params=encoder.parameters(),lr=.01,weight_decay=0.)])
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,2000,eta_min=.00003)
    start=0
    if partial.exists():
        start,w,e,o,lr,rng=torch.load(partial,weights_only=True)
        net.load_state_dict(w)
        encoder.load_state_dict(e)
        opt.load_state_dict(o)
        sched.load_state_dict(lr)
        torch.set_rng_state(rng)
    print('start',kind,n,seed,start,flush=True)
    for step in range(start,2000):
        idx=torch.randint(n*5,(32,))
        c=condition(encoder,q[idx],images[idx//5*5],images[idx])
        t=torch.randint(100,(32,))
        y=target[idx]
        eps=torch.randn_like(y)
        if kind=='flow':
            w=t[:,None,None]/100
            x=(1-w)*eps+w*y
            goal=y-eps
        else:
            a=alpha[t,None,None]
            x=a.sqrt()*y+(1-a).sqrt()*eps
            goal=y
        loss=(net(x,t,global_cond=c)-goal).square().mean()
        if not torch.isfinite(loss):
            raise RuntimeError('Nonfinite loss')
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        if step==0 or (step+1)%100==0:
            print(time.strftime('%T'),kind,n,seed,step+1,loss.item(),flush=True)
            save((step+1,net.state_dict(),encoder.state_dict(),opt.state_dict(),
                  sched.state_dict(),torch.get_rng_state()),partial)
    save((net.state_dict(),encoder.state_dict(),m,s),dest)
    partial.unlink()

if __name__=='__main__':
    (ROOT/'runs').mkdir(exist_ok=True)
    images=summarize(np.load('vision/images.npz')['rgb'])
    for seed in (42,43,44):
        for n in (50,25,10):
            for kind in ('dp','flow','dit'):
                fit(kind,n,seed,images)
