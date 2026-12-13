import sys
import numpy as np
import torch
from lerobot.configs.types import FeatureType as F, PolicyFeature
from lerobot.policies.act.configuration_act import ACTConfig
from lerobot.policies.act.modeling_act import ACTPolicy
from lerobot.utils.constants import ACTION,OBS_STATE,OBS_ENV_STATE

K=10
def policy():
    return ACTPolicy(ACTConfig(
        input_features={OBS_STATE:PolicyFeature(F.STATE,(6,)),
                        OBS_ENV_STATE:PolicyFeature(F.ENV,(3,))},
        output_features={ACTION:PolicyFeature(F.ACTION,(6,))},
        dim_model=64,dim_feedforward=128,n_heads=4,n_encoder_layers=2,
        chunk_size=K,n_action_steps=K,use_vae=False,dropout=0.,device='cpu',
        push_to_hub=False))

def env(x,y,i):
    return [(x-.22)/.03,(y+.06)/.035,i/50-1]

def fit(n,steps=2000):
    torch.manual_seed(42)
    p=policy().train()
    data=np.load('data.npz')
    q,u,xy=[torch.tensor(data[key][:n],dtype=torch.float32) for key in ['q','u','xy']]
    mean=u.mean((0,1))
    std=u.std((0,1)).clamp_min(.01)
    batch={OBS_STATE:((q[:,::K]-mean)/std).reshape(-1,6),
           OBS_ENV_STATE:torch.tensor([env(x,y,i) for x,y in xy for i in range(0,110,K)]),
           ACTION:((u-mean)/std).reshape(-1,K,6),
           'action_is_pad':torch.zeros(n*11,K,dtype=torch.bool)}
    opt=torch.optim.AdamW(p.parameters(),lr=.001)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,steps,eta_min=.00003)
    for i in range(steps):
        idx=torch.randint(n*11,(32,))
        loss,_=p({k:v[idx] for k,v in batch.items()})
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        if i%500==0 or i==steps-1:print(n,i,loss.item(),flush=True)
    torch.save((p.state_dict(),mean,std),f'act{n}.pt')

if __name__=='__main__':
    for n in [10,25,50]: fit(n)
