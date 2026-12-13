"""Build a camera comparison from captured training frames."""
import numpy as np
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
root=Path('vision')
canvas=Image.new('RGB',(1190,696),'#101c29')
d=ImageDraw.Draw(canvas)
def label(x,y,s,sz=21,fill='#e4edf8'):
    d.text((x,y),s,fill=fill,font=ImageFont.truetype('DejaVuSans.ttf',sz))
label(25,18,'What can the policy see during a pick?',33)
label(25,72,'SO-101     /     One expert demonstration, sampled at the five ACT decisions',21,'#7be3c3')
for i,s in enumerate(['Start','Descent','Lift','Above target','Retreat']):
    label(27+i*232,116,f'{i*1.1:.1f}s    {s}',18)
for j,(key,tag) in enumerate([('images','Overhead camera'),('side','Side camera')]):
    y=151+j*265
    label(27,y,tag,20,'#f8c66a')
    for i,frame in enumerate(np.load(root/f'{key}.npz')['rgb'][0]):
        canvas.paste(Image.fromarray(frame).resize((217,217)),(26+i*232,y+32))
canvas.save(root/'views.png')
