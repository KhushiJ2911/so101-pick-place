"""Camera feedback ACT with a frozen ImageNet backbone and cached training features."""
import csv
import sys
import numpy as np
import torch
import sim
from study.camera import image, ROOT
from train import ACTConfig, ACTPolicy, PolicyFeature, F, OBS_STATE, ACTION
from lerobot.utils.constants import OBS_IMAGES

class Cache(torch.nn.Module):
    def forward(self, x):
        return {'feature_map':x}

def transform(rgb):
    x = torch.as_tensor(np.asarray(rgb).copy()).float().movedim(-1,-3)/255
    return (x-torch.tensor([.485,.456,.406])[:,None,None])/torch.tensor([.229,.224,.225])[:,None,None]

def policy():
    return ACTPolicy(ACTConfig(
        input_features={OBS_STATE:PolicyFeature(F.STATE,(6,)),
                        OBS_IMAGES+'.top':PolicyFeature(F.VISUAL,(3,128,128))},
        output_features={ACTION:PolicyFeature(F.ACTION,(6,))},
        dim_model=64,dim_feedforward=128,n_heads=4,n_encoder_layers=2,
        chunk_size=22,n_action_steps=22,use_vae=False,dropout=0.,device='cpu',
        push_to_hub=False,pretrained_backbone_weights='ResNet18_Weights.IMAGENET1K_V1'))

def cache(backbone):
    features = []
    for xy,actions in zip(data['xy'],data['u']):
        sim.reset(*xy)
        frames = []
        for i,u in enumerate(actions):
            if i%22==0:
                frames.append(image())
            sim.step(u)
        features.append(backbone(transform(frames))['feature_map'].detach())
    return torch.stack(features)

def train(n,features):
    torch.manual_seed(42)
    p = policy()
    p.model.backbone = Cache()
    q,u = [torch.tensor(data[key][:n],dtype=torch.float32) for key in ['q','u']]
    m,s = u.mean((0,1)),u.std((0,1)).clamp_min(.01)
    batch = {OBS_STATE:((q[:,::22]-m)/s).reshape(-1,6),
             OBS_IMAGES+'.top':features[:n].flatten(0,1),
             ACTION:((u-m)/s).reshape(-1,22,6),
             'action_is_pad':torch.zeros(n*5,22,dtype=torch.bool)}
    opt = torch.optim.AdamW(p.parameters(),lr=.001)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt,2000,eta_min=.00003)
    p.train()
    for i in range(2000):
        idx = torch.randint(n*5,(32,))
        loss,_ = p({key:v[idx] for key,v in batch.items()})
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
    torch.save((p.state_dict(),m,s),ROOT/f'resnet{n}.pt')

@torch.no_grad()
def test(n):
    p = policy().eval()
    weights,m,s = torch.load(ROOT/f'resnet{n}.pt',weights_only=True)
    missing,extras = p.load_state_dict(weights,strict=False)
    assert not extras and all('backbone.' in k for k in missing)
    successes = 0
    with open(ROOT/f'resnet{n}-42-dev.csv','w') as f:
        w = csv.writer(f,lineterminator='\n')
        w.writerow(['case','x','y','result','peak_z','contact_frames','error'])
        for case,(_,xy) in enumerate(sim.tests()):
            sim.reset(*xy)
            h = []
            for _ in range(5):
                obs = {OBS_STATE:((torch.Tensor(sim.d.qpos[:6])-m)/s)[None],
                       OBS_IMAGES+'.top':transform(image())[None]}
                for cmd in (p.predict_action_chunk(obs)[0]*s+m).numpy():
                    sim.step(cmd)
                    h.append(sim.trace())
            a = np.array(h)
            w.writerow([case,*xy,sim.score(h),max(a[:,2]),sum(a[:,5]==2),
                        np.linalg.norm(a[-1,:2]-sim.GOAL)])
            successes += sim.score(h)=='success'
    print(n,successes,flush=True)

if __name__=='__main__':
    data = np.load('data.npz')
    with torch.no_grad():
        features = cache(policy().eval().model.backbone)
    print('features',features.shape,flush=True)
    for n in (25,10,50):
        train(n,features)
        test(n)
