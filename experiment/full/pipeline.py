"""Collection, LeRobot ACT training, autonomous evaluation and integrity checks."""
import csv
import hashlib
import json
import time
from collections import Counter
from pathlib import Path
import numpy as np
from .sim import Sim, Camera, centroid, score, fingerprint, verify_assets, ROOT, LOW, HIGH, LENGTH, GOAL

DATA = ROOT/'results/full-so101'
COUNTS = (10, 25, 50)
SEEDS = {'collection': 1802911, 'development': 1801512, 'test': 18077813, 'confirmation': 18088231}
CHUNK = 22


def write_json(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(value, indent=2)+'\n')


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def ensure_version(meta):
    if meta['environment'] != fingerprint():
        raise ValueError('Environment fingerprint differs. Collect and retrain in a new output directory.')


def smoke(out=DATA, runs=15):
    from PIL import Image, ImageDraw
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    verify_assets()
    sim = Sim()
    camera = Camera(sim, 960, 720)
    # Center, exact corners, edges, then independent interior points. Never filter positions.
    positions = [(.22,-.06)]
    positions += [(x,y) for x in (LOW[0], HIGH[0]) for y in (LOW[1], HIGH[1])]
    positions += [(.19,-.06),(.25,-.06),(.22,-.095),(.22,-.025)]
    positions += list(np.random.default_rng(SEEDS['development']).uniform(LOW,HIGH,(max(0,runs-len(positions)),2)))
    rows, pictures = [], []
    for i, xy in enumerate(positions[:runs]):
        trajectory = sim.script(*xy)
        sim.reset(*xy)
        if i == 0:
            for name in ('presentation','side'):
                Image.fromarray(camera.image(name)).save(out/f'{name}.png')
        rollout = sim.replay(xy, trajectory)
        result = score(rollout['h'])
        rows.append({'case':i,'x':float(xy[0]),'y':float(xy[1]),'result':result,
                     'peak_z':float(rollout['h'][:,2].max()),'final_error':float(np.linalg.norm(rollout['h'][-1,:2]-GOAL)),
                     'two_jaw_frames':int(sum(rollout['h'][:,5]==2))})
        print('expert smoke', i, xy, result, flush=True)
    camera.close()
    camera = Camera(sim)
    for xy in positions[:runs]:
        sim.reset(*xy)
        rgb = camera.image()
        feature, mask = centroid(rgb)
        img = Image.fromarray(rgb).resize((256,256))
        overlay = rgb.copy(); overlay[mask] = [40,255,80]
        pictures.append(np.hstack([np.array(img), np.array(Image.fromarray(overlay).resize((256,256)))]))
    camera.close()
    Image.fromarray(np.vstack(pictures)).save(out/'segmentation.png')
    with (out/'expert_smoke.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader();w.writerows(rows)
    audit = dict(environment=fingerprint(), upstream=verify_assets(),mesh_count=sim.m.nmesh,
                 actuator_count=sim.m.nu,joints=[sim.m.joint(i).name for i in range(6)],
                 joint_ranges=sim.m.jnt_range[:6].tolist(), gains=sim.m.actuator_gainprm.tolist(),
                 jaw_geometries=[dict(id=i,body=sim.m.body(int(sim.m.geom_bodyid[i])).name,
                                     name=sim.m.geom(i).name,group=int(sim.m.geom_group[i]),
                                     mesh_id=int(sim.m.geom_dataid[i])) for i in sim.jaws],
                 successes=sum(r['result']=='success' for r in rows), attempts=len(rows),
                 wall_seconds=time.perf_counter()-start)
    write_json(out/'model_audit.json',audit)
    # Metric positive and negative controls; complete trajectory is also checked above.
    good=np.tile([*GOAL,.015,0.,.48,0.],(110,1));good[:60,2]=.06;good[:60,5]=2
    assert score(good)=='success'
    bad=good.copy();bad[:,5]=0;assert score(bad)=='missed grasp'
    bad=good.copy();bad[:,2]=.015;assert score(bad)=='insufficient lift'
    bad=good.copy();bad[-1,3]=.02;assert score(bad)=='placement or release'
    sim.reset(.22,-.06); initial=sim.d.qpos.copy(); commands=sim.script(.22,-.06)
    np.testing.assert_array_equal(initial,sim.d.qpos)  # IK did not mutate physics.
    a=sim.replay((.22,-.06),commands);b=sim.replay((.22,-.06),commands)
    np.testing.assert_array_equal(a['h'],b['h'])
    print('smoke summary',audit['successes'], '/',len(rows),'in',round(audit['wall_seconds'],1),'s',flush=True)
    return audit


def collect(out=DATA, count=50):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    if (out/'dataset.npz').exists():
        raise FileExistsError('Dataset exists; choose --out for a new collection')
    sim=Sim();camera=Camera(sim)
    rng=np.random.default_rng(SEEDS['collection'])
    saved=[];attempts=[]
    for trial in range(500):
        xy=rng.uniform(LOW,HIGH)
        commands=sim.script(*xy)
        sim.reset(*xy)
        rgb=camera.image();feature,mask=centroid(rgb)
        rollout=sim.replay(xy,commands)
        result=score(rollout['h'])
        attempts.append(dict(attempt=trial,x=float(xy[0]),y=float(xy[1]),result=result))
        if result=='success':
            saved.append((rollout,xy,rgb,feature))
        print('collect',trial+1,'successful',len(saved),result,flush=True)
        if len(saved)==count:break
    camera.close()
    with (out/'expert_attempts.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(attempts[0]));w.writeheader();w.writerows(attempts)
    if len(saved)<count:raise RuntimeError(f'Only {len(saved)} successes in {len(attempts)} attempts; do not train')
    arrays={k:np.array([v[0][k] for v in saved]) for k in ('q','u','h','physics','poses')}
    arrays.update(xy=np.array([v[1] for v in saved]),rgb=np.array([v[2] for v in saved]),
                  feature=np.array([v[3] for v in saved]),episode_offsets=np.arange(count+1)*LENGTH)
    assert arrays['q'].shape==arrays['u'].shape==(count,LENGTH,6)
    np.testing.assert_array_equal(arrays['q'][:,1:],arrays['physics'][:,:-1,:6])
    assert all(score(h)=='success' for h in arrays['h'])
    np.savez_compressed(out/'dataset.npz',**arrays)
    write_json(out/'dataset.json',dict(environment=fingerprint(),upstream=verify_assets(),
        seed=SEEDS['collection'],attempted=len(attempts),successful=count,
        success_rate=count/len(attempts),sha256=digest(out/'dataset.npz'),
        shapes={k:list(v.shape) for k,v in arrays.items()},
        alignment='q[t] measured before u[t]; physics[t] and h[t] measured after u[t]',
        observation='six measured joints + initial RGB red-mask centroid; no object state in policy',
        subset='nested first 10, first 25, first 50 successful demos',command_hz=20,timestep=.002))


def policy():
    from lerobot.configs.types import FeatureType as F,PolicyFeature
    from lerobot.policies.act.configuration_act import ACTConfig
    from lerobot.policies.act.modeling_act import ACTPolicy
    return ACTPolicy(ACTConfig(input_features={'observation.state':PolicyFeature(F.STATE,(6,)),
        'observation.environment_state':PolicyFeature(F.ENV,(2,))},
        output_features={'action':PolicyFeature(F.ACTION,(6,))},dim_model=64,
        dim_feedforward=128,n_heads=4,n_encoder_layers=2,chunk_size=CHUNK,n_action_steps=CHUNK,
        use_vae=False,dropout=0.,device='cpu',push_to_hub=False))


def train(out=DATA, counts=COUNTS, seeds=(42,), steps=2000):
    import torch
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    out=Path(out);meta=json.loads((out/'dataset.json').read_text());ensure_version(meta)
    assert digest(out/'dataset.npz')==meta['sha256']
    training_source=Path(__file__).read_bytes()
    snapshot=out/'training_source.py'
    if snapshot.exists():
        assert snapshot.read_bytes()==training_source, 'Training source changed; use a new experiment directory'
    else:snapshot.write_bytes(training_source)
    data=np.load(out/'dataset.npz')
    for seed in seeds:
        for n in counts:
            path=out/f'act-{n}-{seed}.pt'
            if path.exists():raise FileExistsError(path)
            torch.manual_seed(seed);p=policy().train()
            q,u=[torch.tensor(data[k][:n],dtype=torch.float32) for k in ('q','u')]
            qm,qs=q.mean((0,1)),q.std((0,1)).clamp_min(.01)
            am,ast=u.mean((0,1)),u.std((0,1)).clamp_min(.01)
            f=torch.tensor(data['feature'][:n],dtype=torch.float32)
            fm,fs=f.mean(0),f.std(0).clamp_min(.01)
            batch={'observation.state':((q[:,::CHUNK]-qm)/qs).reshape(-1,6),
                   'observation.environment_state':((f-fm)/fs)[:,None].expand(-1,5,-1).reshape(-1,2),
                   'action':((u-am)/ast).reshape(-1,CHUNK,6),
                   'action_is_pad':torch.zeros(n*5,CHUNK,dtype=torch.bool)}
            opt=torch.optim.AdamW(p.parameters(),lr=.001)
            sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,steps,eta_min=.00003)
            losses=[];start=time.perf_counter()
            for step in range(steps):
                ix=torch.randint(n*5,(32,));loss,_=p({k:v[ix] for k,v in batch.items()})
                if not torch.isfinite(loss):raise RuntimeError('Nonfinite loss')
                opt.zero_grad();loss.backward();opt.step();sched.step()
                losses.append([step+1,float(loss.detach()),sched.get_last_lr()[0]])
                if (step+1)%100==0 or step==0:
                    print('train',n,seed,step+1,round(loss.item(),5),round(time.perf_counter()-start,1),'s',flush=True)
            config=dict(environment=fingerprint(),dataset_sha256=meta['sha256'],demos=n,seed=seed,
                        steps=steps,chunk=CHUNK,batch_size=32,observation='initial_rgb_centroid_and_measured_joints',
                        architecture=dict(dim_model=64,dim_feedforward=128,n_heads=4,n_encoder_layers=2,
                                          n_decoder_layers=p.config.n_decoder_layers,use_vae=False,dropout=0),
                        wall_seconds=time.perf_counter()-start,training_code_sha256=hashlib.sha256(training_source).hexdigest(),
                        torch_version=str(torch.__version__),numpy_version=np.__version__,
                        checkpoint_selection='final fixed update; no test-set selection')
            torch.save(dict(weights=p.state_dict(),qm=qm,qs=qs,am=am,ast=ast,fm=fm,fs=fs,config=config),path)
            with (out/f'loss-{n}-{seed}.csv').open('w') as h:
                writer=csv.writer(h);writer.writerow(['update','loss','learning_rate']);writer.writerows(losses)
            write_json(out/f'config-{n}-{seed}.json',config)


def load(out,n,seed):
    import torch
    ckpt=torch.load(Path(out)/f'act-{n}-{seed}.pt',map_location='cpu',weights_only=True)
    ensure_version(ckpt['config'])
    p=policy().eval();p.load_state_dict(ckpt['weights']);p.reset()
    return p,ckpt


def rollout(sim,camera,p,c,xy):
    import torch
    p.reset();sim.reset(*xy)
    feature,_=centroid(camera.image())
    commands=[];history=[];physics=[];poses=[];states=[]
    with torch.inference_mode():
        for t in range(0,LENGTH,CHUNK):
            q=torch.tensor(sim.d.qpos[:6],dtype=torch.float32)
            obs={'observation.state':((q-c['qm'])/c['qs'])[None],
                 'observation.environment_state':((torch.tensor(feature)-c['fm'])/c['fs'])[None]}
            predicted=p.predict_action_chunk(obs)[0]*c['ast']+c['am']
            for action in predicted.numpy():
                states.append(sim.d.qpos[:6].copy());commands.append(action.copy())
                sim.step(action);history.append(sim.trace());physics.append(sim.d.qpos.copy());poses.append(sim.gripper())
    return {k:np.array(v) for k,v in dict(q=states,u=commands,h=history,physics=physics,poses=poses).items()}


def evaluate(out=DATA, counts=COUNTS, seeds=(42,), runs=300, split='test', resume=False):
    import torch
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    out=Path(out); dest=out/split;dest.mkdir(exist_ok=True)
    positions=np.random.default_rng(SEEDS[split]).uniform(LOW,HIGH,(runs,2))
    meta=json.loads((out/'dataset.json').read_text());ensure_version(meta)
    for xy in np.load(out/'dataset.npz')['xy']:
        assert not np.any(np.all(positions==xy,axis=1))
    manifest=dict(environment=fingerprint(),split=split,position_seed=SEEDS[split],runs=runs,
                  positions=positions.tolist(),no_retries=True,models={f'{n}-{s}':digest(out/f'act-{n}-{s}.pt') for s in seeds for n in counts},
                  success_criterion='same strict trajectory rule; body-based contacts include collision meshes')
    manifest_path=dest/'manifest.json'
    if manifest_path.exists():
        assert json.loads(manifest_path.read_text())==manifest, 'Frozen protocol mismatch; use new output'
    else:write_json(manifest_path,manifest)
    sim=Sim();camera=Camera(sim);start=time.perf_counter()
    for seed in seeds:
        for n in counts:
            path=dest/f'trials-{n}-{seed}.csv'
            if path.exists():
                if not resume:raise FileExistsError(path)
                existing=list(csv.DictReader(path.open()))
                assert len(existing)==runs and (dest/f'rollouts-{n}-{seed}.npz').exists(), 'Incomplete model output'
                print('resume: verified completed file',path,flush=True)
                continue
            p,c=load(out,n,seed);rows=[];saved={}
            for case,xy in enumerate(positions):
                perception=''
                try:
                    r=rollout(sim,camera,p,c,xy);result=score(r['h'])
                except ValueError as error:
                    if not str(error).startswith('Missing red cube'):raise
                    result='perception failure';perception=str(error)
                    r=dict(h=np.tile(sim.trace(),(LENGTH,1)),u=np.empty((0,6)),q=np.empty((0,6)),
                           physics=np.tile(sim.d.qpos,(LENGTH,1)),poses=np.tile(sim.gripper(),(LENGTH,1)))
                h=r['h'];edge=np.max(np.abs((xy-(LOW+HIGH)/2)/((HIGH-LOW)/2)))>.8
                rows.append(dict(trial_id=case,demos=n,training_seed=seed,x=float(xy[0]),y=float(xy[1]),
                    condition=split,region='edge' if edge else 'interior',result=result,
                    success=int(result=='success'),failure_category='' if result=='success' else result,
                    max_z=float(h[:,2].max()),final_goal_distance=float(np.linalg.norm(h[-1,:2]-GOAL)),
                    two_jaw_frames=int(sum(h[:,5]==2)),held_frames=int(sum((h[:,5]==2)&(h[:,2]>.045))),
                    final_speed=float(h[-1,3]),perception_error=perception))
                for k,v in r.items():saved[f'{case}_{k}']=v
                if (case+1)%25==0:print('eval',split,n,seed,case+1,sum(x['success'] for x in rows),round(time.perf_counter()-start,1),'s',flush=True)
            with path.open('w') as f:
                writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
            np.savez_compressed(dest/f'rollouts-{n}-{seed}.npz',**saved)
    camera.close()
    summarize(out,split)


def wilson(k,n):
    z=1.959963984540054
    center=(k+z*z/2)/(n+z*z);half=z*np.sqrt(k*(n-k)/n+z*z/4)/(n+z*z)
    return [float(center-half),float(center+half)]


def summarize(out=DATA,split='test'):
    out=Path(out);summary=[];all_rows=[]
    for path in sorted((out/split).glob('trials-*.csv')):
        rows=list(csv.DictReader(path.open()));all_rows+=rows
        k=sum(r['result']=='success' for r in rows);n=len(rows)
        summary.append(dict(demos=int(rows[0]['demos']),training_seed=int(rows[0]['training_seed']),
             successes=k,trials=n,rate=k/n,ci95=wilson(k,n),
             failures=dict(Counter(r['result'] for r in rows if r['result']!='success')),
             region={region:dict(successes=sum(r['result']=='success' for r in rows if r['region']==region),
                                  trials=sum(r['region']==region for r in rows)) for region in ('edge','interior')}))
    write_json(out/split/'summary.json',summary)
    with (out/split/'trials.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=list(all_rows[0]));writer.writeheader();writer.writerows(all_rows)
    print(json.dumps(summary,indent=2),flush=True)
    return summary
