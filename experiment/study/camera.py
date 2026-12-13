"""Overhead RGB camera. No simulator object measurements enter the image features."""
import atexit
from functools import lru_cache
import numpy as np
import sim
from study.data import ROOT

@lru_cache
def renderer():
    camera = sim.m.camera('view')
    camera.pos[:] = [.22,-.06,.40]
    camera.quat[:] = [1,0,0,0]
    camera.fovy[0] = 24
    sim.m.geom_group[:] = 0
    r = sim.mj.Renderer(sim.m,128,128)
    atexit.register(r.close)
    return r

def image():
    r = renderer()
    sim.mj.mj_forward(sim.m,sim.d)
    r.update_scene(sim.d,camera='view')
    return r.render()

def reduce(rgb,size):
    s = 128//size
    return rgb.reshape(size,s,size,s,3).mean((1,3))

def feature(rgb,size):
    r,g,b = reduce(rgb,size).transpose(2,0,1)
    mask = (r>110)&(r>1.24*g)&(r>1.45*b)&(b>.55*g)
    mask[:size*15//100] = False
    y,x = np.where(mask)
    if len(x)==0:
        return np.zeros(3)
    return np.array([((x.mean()+.5)/size-.5)*5,(.5-(y.mean()+.5)/size)*5,
                     0.0])

def observe(size):
    return feature(image(),size)

if __name__=='__main__':
    from PIL import Image
    data = np.load('data.npz')
    images = []
    for xy,actions in zip(data['xy'],data['u']):
        sim.reset(*xy)
        episode = []
        for i,u in enumerate(actions):
            if i%10==0:
                episode.append(image())
            sim.step(u)
        images.append(episode)
    Image.fromarray(np.hstack(images[0][:6])).save(ROOT/'camera.png')
    for size in (32,128):
        features = np.array([[feature(eps[0],size)]*5 for eps in images])
        np.save(ROOT/f'features{size}.npy',features)
        print(size,features[0],flush=True)
