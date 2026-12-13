from vision.test_rgb import run, ROOT, get_context
from time import sleep

def ready(job):
    mode,n,seed,split = job
    for s in ([42,43,44] if seed=='mean' else [seed]):
        for _ in range(180):
            if (ROOT/f'{mode}-{n}-{s}.pt').exists():
                break
            sleep(2)
        else:
            raise FileNotFoundError(mode)
    run(job)

if __name__=='__main__':
    jobs = [(m,50,s,'dev') for s in ['mean',42,43,44] for m in ['dual','live','memory','initial']
           ]
    with get_context('fork').Pool(3) as pool:
        pool.map(ready,jobs,chunksize=1)
