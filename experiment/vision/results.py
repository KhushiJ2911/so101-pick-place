"""Rebuild results directly from per-episode records without training."""
import csv
from pathlib import Path
from collections import Counter
import numpy as np
from scipy.stats import beta
import sim

ROOT = Path('vision')
modes = ['resnet','initial','live','memory','dual','compact','native']
dev = np.array([p for _,p in sim.tests()])
def fresh(seed):
    return np.random.default_rng(seed).uniform([.19,-.095],[.25,-.025],(300,2))
test = fresh(60127)
rep = fresh(71812)
all_xy = np.vstack([dev,test,rep,np.load('data.npz')['xy']])
assert len(np.unique(all_xy,axis=0))==len(all_xy)

def check(path,xy):
    rows = list(csv.DictReader(path.open()))
    assert len(rows)==len(xy),path
    assert all(int(r['case'])==i for i,r in enumerate(rows))
    np.testing.assert_allclose([[float(r['x']),float(r['y'])] for r in rows],xy,atol=1e-12)
    return np.array([r['result'] for r in rows])

print('# Live RGB evaluation\n')
print('## Development starts\n')
print('| Model | 42 | 43 | 44 | Averaged commands |')
print('|---|---:|---:|---:|---:|')
for mode in modes:
    counts = []
    for seed in [42,43,44,'mean']:
        path = ROOT/f'{mode}-50-{seed}-dev.csv'
        if mode=='resnet':
            path = Path('study/resnet50-42-dev.csv')
            if seed!=42:
                counts.append('–')
                continue
        if not path.exists():
            counts.append('–')
            continue
        counts.append(str(sum(check(path,dev)=='success'))+'/40')
    print('|',mode,'|',' | '.join(counts),'|')
print('\n## First attempts on matched uniform starts\n')
print('| Model | Pass | Rate | 95% lower bound | Miss | Unstable | Transfer | Release |')
print('|---|---:|---:|---:|---:|---:|---:|---:|')
for mode in modes:
    for seed in [42,43,'mean']:
        path = ROOT/f'{mode}-50-{seed}-fresh.csv'
        if not path.exists():
            continue
        results = check(path,test)
        c = Counter(results)
        k = c['success']
        lo = beta.ppf(.05,k,301-k) if k else 0
        print(f"| {mode} {seed} | {k}/300 | {k/300:.1%} | {lo:.2%} | {c['no lift']} | {c['unstable grasp']} | {c['lost in transfer']} | {c['placement or release']} |")
print('\nBounds use the one-sided exact binomial method per frozen policy. Shared starts are paired. Model selection and training uncertainty are excluded.')
print('\n## Independent live ensemble check\n')
for split in ['replication','dim']:
    k = sum(check(ROOT/f'live-50-mean-{split}.csv',rep[:100])=='success')
    print(f'- {split} passed {k}/100 on the same 100 new positions.')
print('\n## Paired comparison\n')
a = check(ROOT/'resnet-50-42-fresh.csv',test)=='success'
b = check(ROOT/'live-50-mean-fresh.csv',test)=='success'
edge = np.max(abs((test-[.22,-.06])/[.03,.035]),axis=1)>.8
print(f'The live ensemble gained {sum(~a&b)} and lost {sum(a&~b)} relative to ResNet. '
      f'It passed {sum(b&edge)}/{sum(edge)} edge starts and {sum(b&~edge)}/{sum(~edge)} interior starts.')
print('\n## Exposure tests\n')
extra = np.random.default_rng(47043).uniform([.19,-.095],[.25,-.025],(100,2))
for split,pts in [('corrected',rep[:100]),('mixed',extra)]:
    ok = check(ROOT/f'live-50-mean-{split}.csv',pts)=='success'
    print(f'- {split} passed {sum(ok)}/100.')
rng = np.random.default_rng(127609)
pts = rng.uniform([.19,-.095],[.25,-.025],(300,2))
factors = rng.uniform(.60,1.,300)
unique = np.vstack((all_xy,extra,pts))
assert len(np.unique(unique,axis=0))==len(unique)
print('\n## Second 300 starts with random lighting\n')
for name in ['live-50-43','native-50-mean']:
    files = [ROOT/f'{name}-locked{i}.csv' for i in range(3)]
    values = np.concatenate([check(path,pts[i*100:i*100+100]) for i,path in enumerate(files)])
    k = sum(values=='success')
    lo = beta.ppf(.05,k,301-k)
    print(f'- {name} passed {k}/300 ({k/300:.2%}). One-sided 95% lower bound {lo:.2%}.')
    with (ROOT/f'{name}-lighting.csv').open('w') as f:
        w = csv.writer(f,lineterminator='\n')
        w.writerow(['case','x','y','light_multiplier','result'])
        for i,(xy,light,result) in enumerate(zip(pts,factors,values)):
            w.writerow([i,*xy,light,result])
