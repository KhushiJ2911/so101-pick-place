import numpy as np
from multiprocessing import get_context
import vision.test_rgb as evaluation
from vision.test_rgb import sim,run

def changed(points,factors):
    lamps = []
    for field in ('ambient','diffuse','specular'):
        for lamp in (getattr(sim.m.vis.headlight,field),getattr(sim.m,'light_'+field)):
            lamps.append((lamp,lamp.copy()))
    try:
        for point,factor in zip(points,factors):
            for lamp,base in lamps:
                lamp[:] = base*factor
            yield point
    finally:
        for lamp,base in lamps:
            lamp[:] = base

def test(split):
    if split=='corrected':
        pts = evaluation.starts('replication')[:100]
        factors = [.65]*100
    else:
        rng = np.random.default_rng(47043)
        pts = rng.uniform([.19,-.095],[.25,-.025],(100,2))
        factors = rng.uniform(.60,1.,100)
    run(('live',50,'mean',split),points=changed(pts,factors))

if __name__=='__main__':
    with get_context('fork').Pool(2) as pool:
        pool.map(test,['corrected','mixed'])
