"""Compute learned spatial softmax at native resolution via color sufficient statistics."""
import torch
from torch import nn

def summarize(images):
    # Quantized chromatic differences form a 32x32 color vocabulary. Keep
    # pixel counts and sums of their locations for every color, without a mask.
    x = torch.as_tensor(images).float().reshape(-1,128*128,3)
    x = x/(x.mean(-1,keepdim=True)+4)
    bins = ((x[:,:,:2]-x[:,:,1:])*12+16).floor().clamp(0,31).long()
    ids = bins[:,:,0]*32 + bins[:,:,1]
    a = ((torch.arange(128)+.5)/128-.5)*5
    y,x = torch.meshgrid(a,a,indexing='ij')
    xyz = torch.stack([x,-y,torch.ones_like(x)],-1).reshape(1,-1,3)
    result = torch.zeros(len(ids),1024,3)
    return result.scatter_add_(1,ids[:,:,None].expand(-1,-1,3),xyz.expand(len(ids),-1,-1))

class Native(nn.Module):
    def __init__(self):
        super().__init__()
        a = (torch.arange(32)+.5-16)/12
        x,y = torch.meshgrid(a,a,indexing='ij')
        self.register_buffer('colors',torch.stack([x,y],-1).reshape(-1,2))
        self.score = nn.Linear(2,1)
        with torch.no_grad():
            self.score.weight.copy_(torch.tensor([[5.,0.]]))
            self.score.bias.fill_(-1.)

    def forward(self,stats):
        weights = (6*self.score(self.colors).tanh()).exp().reshape(1,1,-1)
        means = (weights@stats).squeeze(1)
        return means[:,:2]/means[:,2:]
