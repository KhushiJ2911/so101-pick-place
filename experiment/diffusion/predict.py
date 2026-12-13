"""Sample joint commands from a finished local training run."""
import torch
from diffusion.batch import create
from diffusion.train import ROOT,condition,sample,summarize

class Controller:
    def __init__(self,kind,n,seed):
        weights,visual,self.mean,self.std=torch.load(
            ROOT/'runs'/f'{kind}-{n}-{seed}.pt',weights_only=True,map_location='cpu')
        self.kind=kind
        self.net,self.encoder=create(kind)
        self.net.load_state_dict(weights)
        self.encoder.load_state_dict(visual)
        self.net.eval()
        self.encoder.eval()

    def reset(self,rgb,sampling_seed):
        self.first=summarize(rgb)
        self.generator=torch.Generator().manual_seed(sampling_seed)

    @torch.inference_mode()
    def predict(self,joints,rgb,steps=8):
        q=(torch.tensor(joints,dtype=torch.float32)-self.mean)/self.std
        c=condition(self.encoder,q[None],self.first,summarize(rgb))
        x=torch.randn(1,24,6,generator=self.generator)
        if self.kind=='flow':
            for i in range(steps):
                t=torch.tensor([100*i/steps])
                x=x+self.net(x,t,global_cond=c)/steps
            pred=x[:,:22]
        else:
            pred=sample(self.net,c,x,steps)
        return (pred[0]*self.std+self.mean).numpy()
