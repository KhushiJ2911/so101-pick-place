from study.camera import renderer
import sim
import numpy as np
from PIL import Image

def side():
    r = renderer()
    cam = sim.m.camera('view')
    cam.pos[:] = [.59,0,.19]
    angle = np.arctan2(.59-.22,.19-.032)
    # Camera local x along world Y and local Y approximately up.
    mat = np.array([[0,-np.cos(angle),np.sin(angle)],[1,0,0],[0,np.sin(angle),np.cos(angle)]])
    sim.mj.mju_mat2Quat(cam.quat,mat.ravel())
    cam.fovy[0] = 36
    sim.mj.mj_forward(sim.m,sim.d)
    r.update_scene(sim.d,camera='view')
    return r.render()

if __name__=='__main__':
    data=np.load('data.npz')
    frames=[]
    for xy,commands in zip(data['xy'],data['u']):
        sim.reset(*xy)
        seq=[]
        for i,u in enumerate(commands):
            if i%22==0:
                seq.append(side())
            sim.step(u)
        frames.append(seq)
        if len(frames)==4:
            Image.fromarray(np.vstack([np.hstack(x) for x in frames])).save('vision/side.png')
    np.savez_compressed('vision/side.npz',rgb=frames)
