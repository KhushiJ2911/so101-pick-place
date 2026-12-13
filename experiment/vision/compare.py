"""Compare the same fixed models on disjoint matched starts."""
from vision.test_rgb import get_context,run
import sys

if __name__=='__main__':
    with get_context('fork').Pool(min(3,len(sys.argv)-2)) as pool:
        pool.map(run,[(m,50,'mean',sys.argv[1]) for m in sys.argv[2:] if m!="--resume"],chunksize=1)
