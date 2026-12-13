"""Verify development case 20 and show the camera decisions at half speed."""
import csv
import subprocess
import sys
from PIL import Image,ImageDraw,ImageFont
import torch
import numpy as np
import sim
from vision.controller import VisualACT
from vision.test_rgb import top, side, starts, load, transform, OBS_IMAGES, OBS_STATE, ROOT

@torch.inference_mode()
def record(mode,case):
    xy = starts('dev')[case]
    cam = sim.m.camera('view')
    sim.reset(*xy)
    if mode=='resnet':
        p,_,mean,std = load(mode,50,42)
    else:
        agent = VisualACT(mode, seeds=(43,) if mode=="live" else (42,43,44), calibrate=False)
        agent.reset(top())
    pictures,history = [],[]
    for _ in range(5):
        q = sim.d.qpos[:6].copy()
        if mode=='resnet':
            rgb = top()
            obs = {OBS_STATE:((torch.Tensor(q)-mean)/std)[None],OBS_IMAGES+'.top':transform(rgb)[None]}
            cmds = (p.predict_action_chunk(obs)[0]*std+mean).numpy()
        else:
            rgb = side() if mode in ('compact','dual') else top()
            cmds = agent.predict(q,rgb)
        for cmd in cmds:
            sim.step(cmd)
            history.append(sim.trace())
            pictures.append((side(),rgb))
    result = sim.score(history)
    path = 'study/resnet50-42-dev.csv' if mode=='resnet' else ROOT/f'{mode}-50-{43 if mode=="live" else "mean"}-dev.csv'
    row = list(csv.DictReader(open(path)))[case]
    assert result==row['result'],(result,row)
    print(mode,result,flush=True)
    return pictures,history,result

def video(mode,case):
    episodes = [record(key,case) for key in ('resnet',mode)]
    font = ImageFont.truetype('DejaVuSans.ttf',20)
    title = ImageFont.truetype('DejaVuSans-Bold.ttf',24)
    proc = subprocess.Popen(('ffmpeg -loglevel error -y -f rawvideo -pix_fmt rgb24 -s 960x600 -r 10 -i - '
                             '-c:v libx264 -threads 2 -crf 18 -pix_fmt yuv420p -movflags +faststart vision/overhead.mp4').split(),
                            stdin=subprocess.PIPE)
    for i in range(110):
        canvas=Image.new('RGB',(960,600),'#101c29')
        d=ImageDraw.Draw(canvas)
        d.text((26,15),f'CASE {case}     /     50 DEMOS     /     SAME START     /     HALF SPEED',font=title)
        for j,(pictures,h,result) in enumerate(episodes):
            x = 480*j+22
            color = '#6de6cd' if result=='success' else '#ffca79'
            label = 'Frozen ResNet-18' if j==0 else f'Visual ACT   /   {mode}'
            d.text((x,66),label,font=title,fill=color)
            view,decision = pictures[i]
            canvas.paste(Image.fromarray(view).resize((314,314)),(x,116))
            canvas.paste(Image.fromarray(decision).resize((112,112)),(x+323,116))
            d.text((x+324,240),'Policy\nframe',font=font)
            d.text((x,447),f'Cube height {1000*h[i][2]:.1f} mm    Jaws {int(h[i][5])}/2',font=font)
            d.text((x,486),result.upper(),font=title,fill=color)
        d.text((22,550),'Large views show the same side camera. Insets update once per action chunk.',font=font)
        proc.stdin.write(canvas.tobytes())
    proc.stdin.close()
    assert proc.wait()==0

if __name__=='__main__':
    video(sys.argv[1],int(sys.argv[2]))
