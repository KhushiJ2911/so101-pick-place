"""Fixed uniform test set, paired across prespecified candidates, independent of dev."""
from multiprocessing import get_context
import sys
import csv
import numpy as np
import torch
from study.run import config, model, ROOT, sim, CENTER, SPAN, OBS_STATE, OBS_ENV_STATE

def points():
    return np.random.default_rng(77813).uniform(CENTER-SPAN,CENTER+SPAN,(300,2))

def load(name,seed):
    _,_,k,kind,phase = config(name)
    assert not phase
    weights,qm,qs,_,_ = torch.load(ROOT/f'{name}-{seed}.pt',weights_only=True)
    p = model(k,3).eval()
    p.load_state_dict(weights)
    return p,qm,qs

@torch.inference_mode()
def confirm(spec, split='test', starts=None):
    name,ensemble = spec
    seeds = [42,43,44] if ensemble=='mean' else [int(ensemble)]
    policies = [load(name,s) for s in seeds]
    _,_,k,kind,_ = config(name)
    path = ROOT/f'{name}-{ensemble}-{split}.csv'
    if kind!='state':
        from study.camera import observe
    with path.open('w') as f:
        writer = csv.writer(f,lineterminator='\n')
        writer.writerow(['case','x','y','result','peak_z','contact_frames','error','localization_mm'])
        count = 0
        for i,xy in enumerate(points() if starts is None else starts):
            sim.reset(*xy)
            history = []
            if kind!='state':
                initial = observe(int(kind))
                scale = 2*(.40-.030)*np.tan(np.deg2rad(12))/5
                err = 1000*np.linalg.norm(initial[:2]*scale+CENTER-xy)
            for t in range(0,110,k):
                q = torch.tensor(sim.d.qpos[:6],dtype=torch.float32)
                env = np.r_[(xy-CENTER)/SPAN,t/50-1] if kind=='state' else initial
                commands = []
                for p,m,s in policies:
                    obs = {OBS_STATE:((q-m)/s)[None],
                           OBS_ENV_STATE:torch.tensor(env,dtype=torch.float32)[None]}
                    commands.append(p.predict_action_chunk(obs)[0]*s+m)
                for cmd in torch.stack(commands).mean(0).numpy():
                    sim.step(cmd)
                    history.append(sim.trace())
            h = np.array(history)
            result = sim.score(h)
            count += result=='success'
            writer.writerow([i,*xy,result,h[:,2].max(),sum(h[:,5]==2),
                             np.linalg.norm(h[-1,:2]-sim.GOAL),err if kind!='state' else ''])
        print(name,ensemble,count,flush=True)

if __name__=='__main__':
    jobs = [(name,seed) for name in sys.argv[1:] for seed in ('42','mean')]
    with get_context('fork').Pool(4) as pool:
        pool.map(confirm,jobs,chunksize=1)
