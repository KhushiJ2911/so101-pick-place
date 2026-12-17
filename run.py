"""Reproduce the full-mesh experiment; old results require an explicit legacy command."""
import argparse
import os
from pathlib import Path
import sys


def main():
    for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','LP_NUM_THREADS'):
        os.environ[key]='1'
    os.environ.setdefault('MUJOCO_GL','egl')
    os.environ.setdefault('MPLCONFIGDIR','/tmp/so101-matplotlib')
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=['check','collect','train','eval','full','confirm','diagnose','video','report','reproduce','legacy'])
    parser.add_argument('--out',type=Path,default=Path(__file__).resolve().parent/'results/full-so101')
    parser.add_argument('--runs',type=int,default=None)
    parser.add_argument('--resume',action='store_true',help='resume completed evaluation files under the same frozen manifest')
    parser.add_argument('--steps',type=int,default=2000)
    parser.add_argument('--seeds',type=int,nargs='+',default=[42])
    parser.add_argument('--counts',type=int,nargs='+',choices=[10,25,50],default=[10,25,50])
    parser.add_argument('--split',choices=['development','test','confirmation'],default=None)
    args,rest=parser.parse_known_args()
    if args.command=='legacy':
        import subprocess
        subprocess.run([sys.executable,str(Path(__file__).with_name('legacy_run.py')),*rest],check=True)
        return
    if rest:parser.error('Unrecognized arguments: '+' '.join(rest))
    if args.steps<1:parser.error('--steps must be positive')
    if args.runs is not None and not 1<=args.runs<=300:parser.error('--runs must be between 1 and 300')
    # Supplied results are immutable: replay into a fresh directory instead of overwriting them.
    import shutil
    import tempfile
    root=Path(__file__).resolve().parent
    split=args.split or ('confirmation' if args.command=='confirm' else 'test')
    needs_copy=args.command in ('eval','full','confirm') and any((args.out/split).glob('trials-*.csv')) and not args.resume
    new_reproduction=args.command=='reproduce' and (args.out/'dataset.npz').exists()
    if needs_copy or new_reproduction:
        parent=root/'outputs/full-so101';parent.mkdir(parents=True,exist_ok=True)
        dest=Path(tempfile.mkdtemp(prefix=args.command+'-',dir=parent))
        if needs_copy:
            for source in [args.out/'dataset.npz',args.out/'dataset.json',*args.out.glob('act-*.pt')]:
                shutil.copy2(source,dest/source.name)
        args.out=dest
    print('Experiment directory:',args.out,flush=True)
    if args.command=='reproduce':
        # Isolate native EGL and Torch initialization between pipeline stages.
        import subprocess
        common=['--out',str(args.out)]
        stages=[['collect'],['train','--steps',str(args.steps),'--seeds',*map(str,args.seeds),'--counts',*map(str,args.counts)],
                ['full','--seeds',*map(str,args.seeds),'--counts',*map(str,args.counts),'--runs',str(args.runs or 300)],['report']]
        for stage in stages:
            subprocess.run([sys.executable,str(Path(__file__).resolve()),*stage,*common],check=True)
        return
    if args.command=='check':
        import torch  # Load Torch before opening the Mesa/EGL context.
    from experiment.full import pipeline as p
    if args.command=='check':
        parent=root/'outputs/full-so101';parent.mkdir(parents=True,exist_ok=True)
        check_dir=Path(tempfile.mkdtemp(prefix='check-',dir=parent))
        print('Check artifacts:',check_dir,flush=True)
        p.smoke(check_dir,args.runs or 15)
        if (args.out/'dataset.json').exists():
            from experiment.full.verify import verify
            verify(args.out,check_dir)
    if args.command in ('collect','reproduce'):p.collect(args.out)
    if args.command in ('train','reproduce'):p.train(args.out,args.counts,args.seeds,args.steps)
    if args.command in ('eval','full','confirm','reproduce'):
        split=args.split or ('confirmation' if args.command=='confirm' else 'test')
        runs=args.runs or (20 if args.command=='eval' else 300)
        p.evaluate(args.out,args.counts,args.seeds,runs,split,args.resume)
    if args.command=='diagnose':
        from experiment.full.analysis import diagnose
        diagnose(args.out,args.split or 'test')
    if args.command in ('report','reproduce'):
        from experiment.full.analysis import report
        report(args.out,args.split or 'test')
    if args.command=='video':
        from experiment.full.video import make_video
        make_video(args.out)


if __name__=='__main__':main()
