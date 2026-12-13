"""ACT ablations. Execute from the repository root with PYTHONPATH=."""
import csv
import sys
from multiprocessing import get_context
import numpy as np
import torch
import sim
from study.data import ROOT, CENTER, SPAN, fresh
from train import ACTConfig, ACTPolicy, PolicyFeature, F, OBS_STATE, OBS_ENV_STATE, ACTION

def config(name):
    # dataset, count, prediction horizon, observation type, phase-specific normalization
    table = {'base': ('random',25,10,'state',False),
             'short': ('random',25,5,'state',False),
             'long': ('random',25,22,'state',False),
             'grid': ('grid',25,10,'state',False),
             'edge': ('edge',25,10,'state',False),
             'fifty': ('random',50,10,'state',False),
             'phase': ('random',25,10,'state',True),
             'gridphase': ('grid',25,10,'state',True)}
    if name.startswith('rgb'):
        _, size, n = name.split('_')
        return 'random', int(n), 22, size, False
    return table[name]

def model(k, dim):
    return ACTPolicy(ACTConfig(
        input_features={OBS_STATE:PolicyFeature(F.STATE,(6,)),
                        OBS_ENV_STATE:PolicyFeature(F.ENV,(dim,))},
        output_features={ACTION:PolicyFeature(F.ACTION,(6,))},
        dim_model=64,dim_feedforward=128,n_heads=4,n_encoder_layers=2,
        chunk_size=k,n_action_steps=k,use_vae=False,dropout=0.,device='cpu',
        push_to_hub=False))

def fit(name, seed):
    dataset,n,k,kind,phase = config(name)
    torch.manual_seed(seed)
    path = 'data.npz' if dataset=='random' else ROOT/f'{dataset}.npz'
    with np.load(path) as data:
        q,u,xy = [torch.tensor(data[key][:n],dtype=torch.float32) for key in ['q','u','xy']]
    steps = 110//k
    if kind=='state':
        position = (xy-torch.tensor(CENTER).float())/torch.tensor(SPAN).float()
        inputs = torch.cat([position[:,None].expand(-1,steps,-1),
                            (torch.arange(0,110,k)/50-1).expand(n,-1)[...,None]],2)
    else:
        inputs = torch.tensor(np.load(ROOT/f'features{kind}.npy')[:n]).float()
    p = model(k,inputs.shape[-1]).train()
    qm,qs = u.mean((0,1)),u.std((0,1)).clamp_min(.01)
    am,ast = (u.mean(0),u.std(0).clamp_min(.001)) if phase else (qm,qs)
    batch = {OBS_STATE:((q[:,::k]-qm)/qs).reshape(-1,6),
             OBS_ENV_STATE:inputs.flatten(0,1),
             ACTION:((u-am)/ast).reshape(-1,k,6),
             'action_is_pad':torch.zeros(n*steps,k,dtype=torch.bool)}
    opt = torch.optim.AdamW(p.parameters(),lr=.001)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt,2000,eta_min=.00003)
    for _ in range(2000):
        idx = torch.randint(n*steps,(32,))
        loss,_ = p({key:v[idx] for key,v in batch.items()})
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
    torch.save((p.state_dict(),qm,qs,am,ast),ROOT/f'{name}-{seed}.pt')

@torch.inference_mode()
def evaluate(name, seed, split='dev', points=None):
    _,n,k,kind,phase = config(name)
    weights,qm,qs,am,ast = torch.load(ROOT/f'{name}-{seed}.pt',weights_only=True)
    p = model(k,weights['model.encoder_env_state_input_proj.weight'].shape[1]).eval()
    p.load_state_dict(weights)
    if points is None:
        points = [xy for _,xy in sim.tests()]
    points = np.asarray(points)
    if kind!='state':
        from study.camera import observe
    rows = []
    for case,xy in enumerate(points):
        p.reset()
        sim.reset(*xy)
        history = []
        if kind != "state":
            initial = observe(int(kind))
        for i in range(0,110,k):
            q = torch.tensor(sim.d.qpos[:6],dtype=torch.float32)
            feature = np.r_[(xy-CENTER)/SPAN,i/50-1] if kind=='state' else initial
            obs = {OBS_STATE:((q-qm)/qs)[None],
                   OBS_ENV_STATE:torch.tensor(feature,dtype=torch.float32)[None]}
            pred = p.predict_action_chunk(obs)[0]
            actions = pred*ast[i:i+k]+am[i:i+k] if phase else pred*ast+am
            for cmd in actions.numpy():
                sim.step(cmd)
                history.append(sim.trace())
        h = np.array(history)
        rows.append([case,*xy,sim.score(h),h[:,2].max(),sum(h[:,5]==2),
                     np.linalg.norm(h[-1,:2]-sim.GOAL)])
    with open(ROOT/f'{name}-{seed}-{split}.csv','w') as f:
        w = csv.writer(f,lineterminator='\n')
        w.writerow(['case','x','y','result','peak_z','contact_frames','error'])
        w.writerows(rows)
    print(name,seed,split,sum(row[3]=='success' for row in rows),len(rows),flush=True)

def job(pair):
    name,seed = pair
    if not (ROOT/f'{name}-{seed}.pt').exists():
        fit(name,seed)
    evaluate(name,seed)

if __name__=='__main__':
    jobs = [(name,s) for s in [42,43,44] for name in sys.argv[1:]]
    with get_context('fork').Pool(4) as pool:
        pool.map(job,jobs,chunksize=1)
