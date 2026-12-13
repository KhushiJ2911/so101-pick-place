"""Second sample for the single overhead controller. Three disjoint batches."""
import numpy as np
from multiprocessing import get_context
from vision.checklight import changed,evaluation,run

def locked(args):
    mode,seed,batch=args
    rng = np.random.default_rng(127609)
    pts = rng.uniform([.19,-.095],[.25,-.025],(300,2))
    factors = rng.uniform(.60,1.,300)
    subset = slice(100*batch,100*(batch+1))
    run((mode,50,seed,f'locked{batch}'),points=changed(pts[subset],factors[subset]))

if __name__=='__main__':
    with get_context('fork').Pool(3) as pool:
        import sys
        mode = sys.argv[1] if len(sys.argv)>1 else "live"
        pool.map(locked,[(mode,43 if mode=="live" else "mean",batch) for batch in range(3)])
