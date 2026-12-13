import csv
from collections import Counter
from functools import lru_cache
import torch
import numpy as np
import sim
from train import policy,env,K,OBS_STATE,OBS_ENV_STATE

@lru_cache
def load(n):
    weights,mean,std=torch.load(f'act{n}.pt',map_location='cpu',weights_only=True)
    p=policy().eval()
    p.load_state_dict(weights)
    return p,mean,std

@torch.inference_mode()
def rollout(n,xy,callback=None):
    p,mean,std=load(n)
    p.reset()
    sim.reset(*xy)
    history=[]
    for i in range(110):
        q=torch.tensor(sim.d.qpos[:6],dtype=torch.float32)
        obs={OBS_STATE:((q-mean)/std)[None],
             OBS_ENV_STATE:torch.tensor([env(*xy,i)],dtype=torch.float32)}
        u=p.select_action(obs)[0]*std+mean
        sim.step(u.numpy())
        history.append(sim.trace())
        if callback:callback(i,history[-1])
    return np.array(history)

def wilson(k,n):
    z=1.96
    center=(k+z*z/2)/(n+z*z)
    delta=z*np.sqrt(k*(n-k)/n+z*z/4)/(n+z*z)
    return f'{k}/{n} [{center-delta:.1%}, {center+delta:.1%}]'

if __name__=='__main__':
    with open('runs.csv','w') as f:
        w=csv.writer(f)
        w.writerow(['demos','case','region','x','y','result','max_z','final_error'])
        outcomes=[]
        traces={}
        for n in (10,25,50):
            results=[]
            for i,(group,xy) in enumerate(sim.tests()):
                h=rollout(n,xy)
                traces[f'{n}_{i}']=h
                result=sim.score(h)
                w.writerow([n,i,group,*xy,result,max(h[:,2]),np.linalg.norm(h[-1,:2]-sim.GOAL)])
                results.append(result)
            print(n,Counter(results),*[wilson(a.count('success'),len(a)) for a in [results[:20],results[20:]]],flush=True)
            outcomes.append(np.array(results)=='success')
        np.savez_compressed('traces.npz',**traces)
        for a,b in zip(outcomes,outcomes[1:]):
            print('gains',sum(~a&b),'losses',sum(a&~b))
