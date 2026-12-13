"""Validate every paired start and summarize the study from raw CSVs."""
import csv

import numpy as np
from scipy.stats import beta
from study.confirm import ROOT, points, sim, CENTER, SPAN

def read(file):
    with file.open() as f:
        return list(csv.DictReader(f))

def check(file,starts):
    rows = read(file)
    assert len(rows)==len(starts), file
    for case,(r,point) in enumerate(zip(rows,starts)):
        assert int(r['case'])==case
        np.testing.assert_allclose([float(r['x']),float(r['y'])],point,atol=1e-12)
    return np.array([r['result']=='success' for r in rows])

dev = np.array([xy for _,xy in sim.tests()])
test = points()
train = np.vstack([np.load(f)['xy'] for f in ('data.npz','study/grid.npz','study/edge.npz')])
assert len(set(map(tuple,test)) & set(map(tuple,np.vstack((train,dev)))))==0
assert len(set(map(tuple,test)))==300
print('## Development results\n')
print('| Variant | Seed 42 | Seed 43 | Seed 44 | Mean |')
print('|---|---:|---:|---:|---:|')
for name in ('short','base','long','grid','edge','fifty','phase','gridphase',
             'rgb_128_10','rgb_32_25','rgb_128_25','rgb_128_50','resnet10','resnet25','resnet50'):
    seeds = [42] if name.startswith('resnet') else [42,43,44]
    scores = [check(ROOT/f'{name}-{s}-dev.csv',dev).sum() for s in seeds]
    print('|',name,'|',' | '.join([str(v)+'/40' for v in scores]+['–']*(3-len(scores))),
          '|',f'{np.mean(scores)/40:.1%}','|')
print('\n## Uniform held-out starts\n')
print('| Variant | Pass | Rate | One-sided 95% lower bound | Interior | Edge |')
print('|---|---:|---:|---:|---:|---:|')
edge = np.max(np.abs((test-CENTER)/SPAN),axis=1)>.8
results = {}
for name in ('base','long','rgb_128_10','rgb_32_25','rgb_128_25','rgb_128_50'):
    for seed in ('42','mean'):
        key = f'{name}-{seed}'
        ok = check(ROOT/f'{key}-test.csv',test)
        results[key] = ok
        k = ok.sum()
        lo = beta.ppf(.05,k,301-k) if k else 0
        print(f'| {key} | {k}/300 | {k/300:.2%} | {lo:.2%} | {ok[~edge].sum()}/{sum(~edge)} | {ok[edge].sum()}/{sum(edge)} |')
print('\n## Paired changes\n')
for a,b in [('base-42','long-42'),('long-42','long-mean'),('rgb_32_25-42','rgb_128_25-42'),
            ('rgb_128_25-mean','rgb_128_50-mean')]:
    x,y = results[a],results[b]
    gains,losses = sum(~x&y),sum(x&~y)
    print(f'- {a} to {b} gained {gains} and lost {losses}.')
print('\n## Initial localization\n')
for size in (32,128):
    rows = read(ROOT/f'rgb_{size}_25-42-test.csv')
    med,p95 = np.percentile([float(r['localization_mm']) for r in rows],[50,95])
    print(f'- {size} px had median {med:.2f} mm and 95th percentile {p95:.2f} mm.')
print('\n## Original failure diagnostics\n')
diag = read(ROOT/'diagnosis.csv')
assert len(diag)==120
fails = [r for r in diag if r['result']!='success']
assert len(fails)==18
for key in ('approach_only','close_lift_only','transfer_only','through_lift'):
    print(f"- {key} rescued {sum(r[key]=='success' for r in fails)}/18.")
for success in [True,False]:
    vals = [float(r['preclose_xyz_mm']) for r in diag if (r['result']=='success')==success]
    print(f"- Median pre-close error on {'passes' if success else 'failures'} was {np.median(vals):.2f} mm.")

print('\n## Independent RGB replication\n')
rep = np.random.default_rng(31893).uniform(CENTER-SPAN,CENTER+SPAN,(300,2))
assert len(set(map(tuple,rep)) & set(map(tuple,np.vstack((train,dev,test)))))==0
for n in (50,25):
    for split in ('replication','dim'):
        ok = check(ROOT/f'rgb_128_{n}-mean-{split}.csv',rep)
        k = ok.sum()
        print(f'- {n} demos, {split} passed {k}/300. One-sided 95% exact lower bound {beta.ppf(.05,k,301-k):.2%}.')
print('\n## Exploratory corner challenge\n')
corner = np.random.default_rng(32156).uniform([.19,-.095],[.20,-.085],(100,2))
for n in (50,25):
    k = check(ROOT/f'rgb_128_{n}-mean-corner.csv',corner).sum()
    print(f'- {n} demos passed {k}/100.')
