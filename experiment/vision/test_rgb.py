from vision.train_rgb import input_fn
import csv
import sys
from multiprocessing import get_context
import numpy as np
import torch
import sim
from vision.train_rgb import make, encode, preprocess, ROOT, OBS_STATE, OBS_ENV_STATE
from study.camera import image, renderer
from vision.side import side
from study.resnet import policy,transform,OBS_IMAGES

def top():
    renderer()
    cam = sim.m.camera('view')
    cam.pos[:] = [.22,-.06,.40]
    cam.quat[:] = [1,0,0,0]
    cam.fovy[0] = 24
    return image()

def load(mode,n,seed):
    if mode=='resnet':
        p = policy()
        weights,m,s = torch.load(f'study/resnet{n}.pt',weights_only=True)
        missing,extras = p.load_state_dict(weights,strict=False)
        assert not extras and all('backbone.' in k for k in missing)
        return p.eval(),None,m,s
    p,enc = make(mode)
    weights,ew,m,s = torch.load(ROOT/f'{mode}-{n}-{seed}.pt',weights_only=True)
    p.load_state_dict(weights)
    enc.load_state_dict(ew)
    return p.eval(),enc.eval(),m,s

def starts(split):
    if split=='dev':
        return np.array([xy for _,xy in sim.tests()])
    rng = np.random.default_rng(60127 if split=='fresh' else 71812)
    return rng.uniform([.19,-.095],[.25,-.025],(300,2))

@torch.inference_mode()
def run(job,points=None):
    mode,n,seed,split = job
    from vision.exposure import Exposure
    exposure = Exposure() if split.startswith('locked') or split in ('corrected','mixed') else None
    models = [load(mode,n,s) for s in ([42,43,44] if seed=='mean' else [seed])]
    ok = 0
    path = ROOT/f'{mode}-{n}-{seed}-{split}.csv'
    previous = []
    if points is None:
        points = starts(split)
    if '--resume' in sys.argv and path.exists():
        with path.open() as history_file:
            previous = list(csv.DictReader(history_file))
        for i,row in enumerate(previous):
            assert int(row['case'])==i
            np.testing.assert_allclose([float(row['x']),float(row['y'])],points[i])
        ok = sum(row['result']=='success' for row in previous)
    with path.open('a' if previous else 'w', buffering=1) as f:
        w = csv.writer(f,lineterminator='\n')
        if not previous: w.writerow(['case','x','y','result','peak_z','contact_frames','error'])
        for case,xy in enumerate(points):
            if case<len(previous): continue
            sim.reset(*xy)
            history = []
            for i in range(5):
                q = torch.tensor(sim.d.qpos[:6],dtype=torch.float32)
                if i==0 and mode!='resnet':
                    opening = top()
                    if exposure:
                        exposure.reset(opening)
                        opening = exposure(opening)
                    first = input_fn(mode)(opening)
                if mode=='resnet':
                    live = transform(top())[None]
                elif mode in ('dual','compact'):
                    live = input_fn(mode)(side())
                elif mode=='initial' or i==0:
                    live = first
                else:
                    frame = top()
                    live = input_fn(mode)(exposure(frame) if exposure else frame)
                commands = []
                for p,enc,m,s in models:
                    obs = {OBS_STATE:((q-m)/s)[None]}
                    if mode=='resnet':
                        obs[OBS_IMAGES+'.top'] = live
                    else:
                        obs[OBS_ENV_STATE] = encode(enc,first,live,mode)
                    commands.append(p.predict_action_chunk(obs)[0]*s+m)
                for u in torch.stack(commands).mean(0).numpy():
                    sim.step(u)
                    history.append(sim.trace())
            result = sim.score(history)
            ok += result=='success'
            h = np.asarray(history)
            w.writerow([case,*xy,result,max(h[:,2]),sum(h[:,5]==2),np.linalg.norm(h[-1,:2]-sim.GOAL)])
    print(job,ok,flush=True)

if __name__=='__main__':
    jobs = [(m,50,s,sys.argv[1]) for m in sys.argv[2:] if m!='--resume' for s in ([42] if m=='resnet' else [42,'mean'])]
    with get_context('fork').Pool(min(4,len(jobs))) as pool:
        pool.map(run,jobs,chunksize=1)
