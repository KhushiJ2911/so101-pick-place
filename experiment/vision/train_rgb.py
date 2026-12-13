"""Learn spatial attention from demonstrations using only action imitation loss."""
import sys
from multiprocessing import get_context
from pathlib import Path
import numpy as np
import torch
from torch import nn
from study.run import model, OBS_STATE, OBS_ENV_STATE, ACTION

ROOT = Path('vision')

def preprocess(x):
    # Fixed area resize and per-pixel intensity normalization.
    x = torch.as_tensor(x).float().reshape(-1,32,4,32,4,3).mean((2,4))
    return (x/(x.mean(-1,keepdim=True)+4)-1).reshape(-1,1024,3)

class Spatial(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Linear(3,4,bias=False)
        # Symmetric color contrasts for starting the learned attention maps.
        with torch.no_grad():
            self.conv.weight.copy_(torch.tensor([[1.,-1,0],[0,1,-1],[-1,0,1],[-1,1,0]])*6)
        a = (torch.arange(32)+.5)/32-.5
        y,x = torch.meshgrid(a,a,indexing='ij')
        self.register_buffer('grid',torch.stack([x,-y],-1).reshape(1024,2)*5)

    def forward(self,x):
        maps = self.conv(x).transpose(1,2).softmax(-1)
        return (maps@self.grid).flatten(1)

class Compact(Spatial):
    """A single learned spatial map with bounded logits to avoid hot pixels."""
    def __init__(self):
        super().__init__()
        self.conv = nn.Linear(3,1,bias=True)
        with torch.no_grad():
            self.conv.weight.copy_(torch.tensor([[5.,-5.,0.]]))
            self.conv.bias.fill_(-1.)

    def forward(self,x):
        logits = 6*torch.tanh(self.conv(x))
        return (logits.transpose(1,2).softmax(-1)@self.grid).flatten(1)

def input_fn(mode):
    if mode=='native':
        from vision.native import summarize
        return summarize
    return preprocess

def make(mode):
    if mode=='native':
        from vision.native import Native
        return model(22,4),Native()
    if mode=='compact':
        return model(22,4),Compact()
    return model(22,16 if mode in ('memory','dual') else 8),Spatial()

def encode(encoder,first,live,mode):
    if mode=='live':
        return encoder(live)
    if mode=='initial':
        return encoder(first)
    return torch.cat((encoder(first),encoder(live)),1)

def fit(job):
    mode,n,seed = job
    torch.manual_seed(seed)
    p,encoder = make(mode)
    p.train()
    data = np.load('data.npz')
    q,u = [torch.tensor(data[k][:n],dtype=torch.float32) for k in ('q','u')]
    rgb = input_fn(mode)(np.load(ROOT/'images.npz')['rgb'][:n])
    live_rgb = input_fn(mode)(np.load(ROOT/'side.npz')['rgb'][:n]) if mode in ('dual','compact') else rgb
    mean,std = u.mean((0,1)),u.std((0,1)).clamp_min(.01)
    q = ((q[:,::22]-mean)/std).reshape(-1,6)
    actions = ((u-mean)/std).reshape(-1,22,6)
    opt = torch.optim.AdamW([{'params':p.parameters(),'lr':.001},
                             {'params':encoder.parameters(),'lr':.01,'weight_decay':0.}])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt,2000,eta_min=.00003)
    for i in range(2000):
        idx = torch.randint(n*5,(32,))
        obs = encode(encoder,rgb[idx//5*5],live_rgb[idx],mode)
        state = q[idx]
        if mode=='compact':
            state = state + .015*torch.randn_like(state)
            obs = obs + .01*torch.randn_like(obs)
        batch = {OBS_STATE:state, OBS_ENV_STATE:obs, ACTION:actions[idx],
                 'action_is_pad':torch.zeros(32,22,dtype=torch.bool)}
        loss,_ = p(batch)
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
    torch.save((p.state_dict(),encoder.state_dict(),mean,std),ROOT/f'{mode}-{n}-{seed}.pt')
    print(mode,n,seed,loss.item(),flush=True)

if __name__=='__main__':
    with get_context('fork').Pool(4) as pool:
        pool.map(fit,[(m,50,s) for s in (42,43,44) for m in sys.argv[1:]],chunksize=1)
