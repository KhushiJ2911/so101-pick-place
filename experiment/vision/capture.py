import numpy as np
from PIL import Image
from study.camera import image
import sim

def capture():
    data=np.load('data.npz')
    frames=[]
    for xy,actions in zip(data['xy'],data['u']):
        sim.reset(*xy)
        seq=[]
        for i,cmd in enumerate(actions):
            if i%22==0:
                seq.append(image())
            sim.step(cmd)
        frames.append(seq)
    frames=np.array(frames)
    Image.fromarray(np.vstack([np.hstack(x) for x in frames[:4]])).save('vision/observations.png')
    np.savez_compressed('vision/images.npz',rgb=frames)

if __name__=='__main__':
    capture()
