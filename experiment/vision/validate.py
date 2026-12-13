"""Check the live ensemble with new starts and a paired lighting shift."""
import sys
from multiprocessing import get_context
import vision.test_rgb as evaluation
from vision.test_rgb import sim,run

def validate(split):
    points = evaluation.starts('replication')[:100]
    if split=='dim':
        for field in ('ambient','diffuse','specular'):
            getattr(sim.m.vis.headlight,field)[:] *= .65
            getattr(sim.m,'light_'+field)[:] *= .65
    run(('live',50,'mean',split),points=points)

if __name__=='__main__':
    with get_context('fork').Pool(2) as pool:
        pool.map(validate,['replication','dim'])
