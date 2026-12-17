"""Generate aggregate tables and diagnostic interventions from saved autonomous trials."""
import csv
import json
from collections import Counter
from pathlib import Path
import numpy as np
from .sim import Sim, score, ROOT, LOW, HIGH
from .pipeline import summarize, write_json, load


def diagnose(out,split='test',limit=18):
    out=Path(out);sim=Sim();rows=[]
    for path in sorted((out/split).glob('trials-*.csv')):
        per_model=0
        for row in csv.DictReader(path.open()):
            if row['result']=='success' or row['training_seed']!='42':continue
            n,s,case=map(int,(row['demos'],row['training_seed'],row['trial_id']))
            stored=np.load(out/split/f'rollouts-{n}-{s}.npz')
            u=stored[f'{case}_u'];xy=[float(row['x']),float(row['y'])]
            if len(u)!=110:continue
            original=sim.replay(xy,u)
            np.testing.assert_array_equal(original['h'],stored[f'{case}_h'])
            expert=sim.replay(xy,sim.script(*xy))
            entry=dict(demos=n,training_seed=s,trial_id=case,original=row['result'],
                       expert_result=score(expert['h']),
                       preclose_error_mm=float(1000*np.linalg.norm(original['poses'][25]-expert['poses'][25])))
            for name,start,end in [('approach',0,26),('closure_lift',26,46),('transfer',46,69),('through_lift',0,46)]:
                altered=u.copy();altered[start:end]=expert['u'][start:end]
                entry[name]=score(sim.replay(xy,altered)['h'])
            rows.append(entry);per_model+=1
            print('diagnose',n,case,entry,flush=True)
            if per_model>=limit//3:break
        if len(rows)>=limit:break
    if rows:
        with (out/'diagnostics.csv').open('w') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    write_json(out/'diagnostics.json',dict(split=split,selection=f'first {limit//3} failures per seed-42 demo-count controller in case order (at most {limit})',
        failures_examined=len(rows),expert_successes=sum(r['expert_result']=='success' for r in rows),
        rescued={name:sum(r[name]=='success' for r in rows) for name in ('approach','closure_lift','transfer','through_lift')},
        median_preclose_mm=float(np.median([r['preclose_error_mm'] for r in rows])) if rows else None,
        interpretation='Offline interventions overlap and change later states. They are not autonomous successes or isolated joint causes.'))


def report(out,split='test'):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    out=Path(out);summary=summarize(out,split)
    assets=ROOT/'assets';assets.mkdir(exist_ok=True)
    primary=sorted([r for r in summary if r['training_seed']==42],key=lambda r:r['demos'])
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':12,'axes.spines.top':False,'axes.spines.right':False})
    fig,ax=plt.subplots(figsize=(7.5,4.2),layout='constrained')
    x=np.array([r['demos'] for r in primary]);y=np.array([100*r['rate'] for r in primary]);cis=np.array([r['ci95'] for r in primary])*100
    ax.errorbar(x,y,yerr=[y-cis[:,0],cis[:,1]-y],fmt='o-',color='#177a69',capsize=5,lw=2)
    for a,b,r in zip(x,y,primary):
        ax.annotate(f"{r['successes']}/{r['trials']}",(a,b),xytext=(0,-18 if b>95 else 22),
                    textcoords='offset points',ha='center',va='top' if b>95 else 'bottom',fontsize=11)
    ax.set(xticks=x,xlabel='Scripted demonstrations',ylabel='First-attempt success (%)',ylim=(0,110),yticks=np.arange(0,101,20),
           title='Full SO-101 · LeRobot ACT · training seed 42')
    ax.grid(axis='y',alpha=.2)
    fig.savefig(assets/'success_rates.png',dpi=180);plt.close(fig)
    fig,ax=plt.subplots(figsize=(7.5,4),layout='constrained')
    for n in (10,25,50):
        rows=list(csv.DictReader((out/f'loss-{n}-42.csv').open()))
        losses=np.array([float(r['loss']) for r in rows]);window=50
        smooth=np.convolve(losses,np.ones(window)/window,mode='valid')
        ax.plot(np.arange(window,len(losses)+1),smooth,label=f'{n} demos')
    ax.set(xlabel='Training update',ylabel='Normalized action L1 loss (50-update mean)',yscale='log')
    ax.legend();ax.grid(alpha=.2);fig.savefig(assets/'training_loss.png',dpi=160);plt.close(fig)
    allrows=list(csv.DictReader((out/split/'trials.csv').open()))
    rows42=[r for r in allrows if r['training_seed']=='42']
    failures=Counter(r['result'] for r in rows42 if r['result']!='success')
    lines=['# Full SO-101 results','',f'Environment: `{json.loads((out/"dataset.json").read_text())["environment"]}`','',
           f'Split: {split}. Seed 42 is the primary controller; seeds are repeated controllers on paired positions.','',
           '| Demos | Training seed | Success | Rate | Wilson 95% interval |','|---:|---:|---:|---:|---:|']
    for r in sorted(summary,key=lambda r:(r['training_seed'],r['demos'])):
        lo,hi=r['ci95'];lines.append(f"| {r['demos']} | {r['training_seed']} | {r['successes']}/{r['trials']} | {r['rate']:.1%} | {lo:.1%}–{hi:.1%} |")
    from scipy.stats import binomtest
    paired=[]
    for a,b in ((10,25),(25,50),(10,50)):
        left=list(csv.DictReader((out/split/f'trials-{a}-42.csv').open()))
        right=list(csv.DictReader((out/split/f'trials-{b}-42.csv').open()))
        gains=sum(x['result']!='success' and y['result']=='success' for x,y in zip(left,right))
        losses=sum(x['result']=='success' and y['result']!='success' for x,y in zip(left,right))
        paired.append(dict(from_demos=a,to_demos=b,gains=gains,losses=losses,
                           mcnemar_exact_p=float(binomtest(gains,gains+losses,.5).pvalue) if gains+losses else 1.))
    write_json(out/'paired_comparisons.json',paired)
    lines+=['','## Paired changes (seed 42)','', '| Comparison | Recovered | Regressed | Exact McNemar p |', '|---|---:|---:|---:|']
    for r in paired:
        lines.append(f"| {r['from_demos']} → {r['to_demos']} | {r['gains']} | {r['losses']} | {r['mcnemar_exact_p']:.3g} |")
    lines+=['','## Primary failure stages','',f'Across {len(rows42)} attempts by the three seed-42 controllers, with the same positions repeated at each demo count.','',
            '| Category | Count | Fraction of failures |','|---|---:|---:|']
    for name,n in failures.most_common():lines.append(f'| {name} | {n} | {n/sum(failures.values()):.1%} |')
    lines+=['','## Edge vs interior','', '| Demos | Seed | Edge success | Interior success |','|---:|---:|---:|---:|']
    for r in primary:
        a,b=r['region']['edge'],r['region']['interior']
        lines.append(f"| {r['demos']} | 42 | {a['successes']}/{a['trials']} | {b['successes']}/{b['trials']} |")
    lines+=['','## Training seed variability','']
    for n in (10,25,50):
        values=[r['rate'] for r in summary if r['demos']==n]
        lines.append(f'- {n} demos: mean {np.mean(values):.1%}; standard deviation across {len(values)} seeds {100*np.std(values,ddof=1) if len(values)>1 else 0:.1f} percentage points.')
    lines+=['','Intervals describe position sampling for a frozen controller, not uncertainty across demonstration datasets or hardware. No results are pooled as independent positions across seeds.','']
    (out/'RESULTS.md').write_text('\n'.join(lines))
    write_json(out/'failure_summary.json',dict(population='seed 42, three demo counts on paired test positions',
        attempts=len(rows42),failures=sum(failures.values()),categories=dict(failures)))
    if (out/'confirmation/summary.json').exists() and (out/'diagnostics.json').exists() and len(summary)==9:
        from .readme import write_readme
        write_readme(out)
    print('Wrote plots, RESULTS.md and failure_summary.json',flush=True)
