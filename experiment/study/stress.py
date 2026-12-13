"""Independent validation at nominal lighting and a dimmer scene."""
from multiprocessing import get_context
import numpy as np
from study.confirm import sim, CENTER, SPAN, confirm

def stress(factor):
    starts = np.random.default_rng(31893).uniform(CENTER-SPAN,CENTER+SPAN,(300,2))
    for field in ('ambient','diffuse','specular'):
        getattr(sim.m.vis.headlight, field)[:] *= factor
        getattr(sim.m, 'light_'+field)[:] *= factor
    for name in ('rgb_128_50','rgb_128_25'):
        confirm((name,'mean'),'dim' if factor<1 else 'replication', starts)

if __name__=='__main__':
    with get_context('spawn').Pool(2) as pool:
        pool.map(stress,[1.,.65])
