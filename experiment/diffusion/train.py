"""Visual diffusion with LeRobot's conditional U-Net and a local cosine scheduler."""
from pathlib import Path
import math
import numpy as np
import torch
from lerobot.policies.diffusion.modeling_diffusion import DiffusionConditionalUnet1d, DiffusionConfig
from lerobot.configs.types import FeatureType as F,PolicyFeature
from lerobot.utils.constants import ACTION,OBS_STATE,OBS_ENV_STATE
from vision.native import Native,summarize

ROOT=Path('diffusion')
def schedule():
    t=torch.arange(101,dtype=torch.float64)/100
    f=torch.cos((t+.008)/1.008*math.pi/2)**2
    return torch.cumprod((f[1:]/f[:-1]).clamp_min(.001),0).float()

def model():
    cfg=DiffusionConfig(input_features={OBS_STATE:PolicyFeature(F.STATE,(6,)),
                      OBS_ENV_STATE:PolicyFeature(F.ENV,(4,))},
        output_features={ACTION:PolicyFeature(F.ACTION,(6,))},
        n_obs_steps=1,horizon=24,n_action_steps=22,down_dims=(32,64),
        n_groups=8,kernel_size=3,diffusion_step_embed_dim=32,
        noise_scheduler_type='DDIM',prediction_type='sample',num_inference_steps=8,
        clip_sample=False,device='cpu',push_to_hub=False)
    cfg.validate_features()
    return DiffusionConditionalUnet1d(cfg,global_cond_dim=10),Native()

def condition(encoder,q,first,current):
    return torch.cat([q,encoder(first),encoder(current)],-1)

def sample(net,cond,noise,steps=8):
    """DDIM eta=0, predicting clean actions. End directly at the final x0 estimate."""
    alpha=schedule()
    indices=torch.linspace(99,0,steps).round().long()
    x=noise
    for i,t in enumerate(indices):
        clean=net(x,t.expand(len(x)),global_cond=cond)
        if i==len(indices)-1:
            return clean[:,:22]
        a,b=alpha[t],alpha[indices[i+1]]
        eps=(x-a.sqrt()*clean)/(1-a).sqrt()
        x=b.sqrt()*clean+(1-b).sqrt()*eps

