"""Paired evaluation summary from raw runs."""
import csv
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

root = Path('study')
img = Image.new('RGB',(1300,860),'#0d1a29')
d = ImageDraw.Draw(img)
white,muted,mint,amber = '#f2f6ff','#b6c6d9','#63e5bf','#ffc770'
def label(x,y,text,size=23,fill=white,bold=False):
    font = ImageFont.truetype('DejaVuSans'+('-Bold' if bold else '')+'.ttf',size)
    d.text((x,y),text,font=font,fill=fill)

label(48,28,'SO-101   /   LeRobot ACT                                      300 MATCHED STARTS',22,mint,True)
label(46,78,'How often did the first pick fail?',46,white,True)
label(48,147,'25 demonstrations per policy. Each row uses the same uniform sample of unseen positions.',23,muted)
label(48,216,'Input and controller',21,muted)
label(524,216,'Failures per 300 attempts',21,muted)
label(1090,216,'Success',21,muted)
for i,(name,desc) in enumerate([
    ('base-42','True XY + time, 10 actions'),
    ('long-42','True XY + time, 22 actions'),
    ('rgb_32_25-42','32 px RGB centroid, 22 actions'),
    ('rgb_128_25-42','128 px RGB centroid, 22 actions'),
    ('rgb_128_25-mean','128 px centroid, 3-model average')]):
    with (root/f'{name}-test.csv').open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows)==300
    failures = sum(r['result']!='success' for r in rows)
    y = 276+74*i
    label(48,y,desc,23)
    d.rectangle((526,y+5,976,y+27),fill='#24364b')
    if failures:
        d.rectangle((526,y+5,525+15*failures,y+27),fill=amber)
    label(990,y,str(failures),22,amber,True)
    label(1090,y,f'{1-failures/300:.1%}',24,mint,True)
d.line((48,650,1246,650),fill='#385068',width=2)
label(48,680,'What changed on a second sample?',27,white,True)
label(48,732,'The 50-demo RGB ensemble passed 299/300 under each lighting condition.',24)
label(48,783,'One cube, fixed camera, first attempts only. The RGB centroid comes from the initial frame.',21,muted)
img.save(root/'reliability.png')
