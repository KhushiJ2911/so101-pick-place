"""Exposure compensation using the same fixed tabletop patch at reset."""
import numpy as np
from pathlib import Path

def level(frame):
    return frame[115:125,55:75].mean()

class Exposure:
    def __init__(self):
        frames = np.load(Path('vision/images.npz'))['rgb'][:,0]
        self.reference = np.median([level(im) for im in frames])

    def reset(self,image):
        self.gain = np.clip(self.reference/max(1.,level(image)),.5,2.)

    def __call__(self,image):
        return (image.astype(np.float32)*self.gain).clip(0,255).round().astype(np.uint8)
