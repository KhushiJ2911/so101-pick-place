"""Side-by-side held-out development case 34 at half speed."""
import subprocess
from PIL import Image, ImageDraw, ImageFont
import torch
import numpy as np
from study.confirm import sim, load, OBS_STATE, OBS_ENV_STATE, ROOT
from study.camera import observe
from evaluate import rollout

xy = list(sim.tests())[34][1]
camera = sim.m.camera('view')
original = camera.pos.copy(),camera.quat.copy(),camera.fovy.copy()
sim.reset(*xy)
initial = observe(128)
camera.pos[:],camera.quat[:],camera.fovy[:] = original
policies = [load('rgb_128_50',s) for s in (42,43,44)]
frames = [[],[]]
with sim.mj.Renderer(sim.m,360,480) as r:
    def record(index):
        r.update_scene(sim.d,camera='view')
        frames[index].append((r.render().copy(),sim.trace()))
    old = rollout(50,xy,lambda *_:record(0))
    sim.reset(*xy)
    with torch.no_grad():
        for i in range(5):
            cmds = []
            for p,m,s in policies:
                q = torch.tensor(sim.d.qpos[:6],dtype=torch.float32)
                obs = {OBS_STATE:((q-m)/s)[None],OBS_ENV_STATE:torch.Tensor(initial)[None]}
                cmds.append(p.predict_action_chunk(obs)[0]*s+m)
            for cmd in torch.stack(cmds).mean(0).numpy():
                sim.step(cmd)
                record(1)
new = np.array([item[1] for item in frames[1]])
print(sim.score(old),sim.score(new),old[:,2].max(),new[:,2].max(),flush=True)
proc = subprocess.Popen(('ffmpeg -loglevel error -y -f rawvideo -pix_fmt rgb24 -s 960x540 -r 10 -i - '
                         '-c:v libx264 -threads 2 -crf 17 -pix_fmt yuv420p -movflags +faststart study/case34.mp4').split(),
                        stdin=subprocess.PIPE)
font = ImageFont.truetype('DejaVuSans.ttf',18)
title = ImageFont.truetype('DejaVuSans-Bold.ttf',23)
for i in range(110):
    canvas = Image.new('RGB',(960,540),'#101c2a')
    draw = ImageDraw.Draw(canvas)
    draw.text((18,12),'CASE 34    /    SAME START    /    50 DEMOS    /    HALF SPEED',font=title,fill='#f3f6fa')
    for j,(label,history,color) in enumerate([('Original state ACT   /   10 steps',old,'#ffd46b'),
                                             ('RGB centroid   /   22 steps   /   3 models',new,'#60ebc2')]):
        x = 480*j
        draw.text((x+18,54),label,font=font,fill=color)
        im,row = frames[j][i]
        canvas.paste(Image.fromarray(im),(x,86))
        draw.text((x+18,461),f'Cube height {row[2]*1000:.1f} mm     Jaws touching {int(row[5])}/2',font=font)
        draw.text((x+18,494),sim.score(history).upper(),font=title,fill=color)
    proc.stdin.write(canvas.tobytes())
proc.stdin.close()
assert proc.wait()==0
