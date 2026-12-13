import csv
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
root=Path('vision')
canvas=Image.new('RGB',(1220,802),'#101c29')
d=ImageDraw.Draw(canvas)
def text(x,y,s,sz=21,fill='#e4edf8'):
    d.text((x,y),s,fill=fill,font=ImageFont.truetype('DejaVuSans.ttf',sz))
mint='#78e8c6'
gold='#ffd277'
text(43,29,'SO-101   /   50 EXPERT DEMONSTRATIONS    /    300 MATCHED STARTS',22,mint)
text(43,84,'How many first attempts failed?',39)
text(43,156,'Camera and encoder',21)
text(524,156,'Failures out of 300',21)
text(1052,156,'Success',21)
for i,(name,label) in enumerate([
    ('resnet-50-42','Frozen ResNet-18, one model'),
    ('live-50-43','Live overhead, selected single seed'),
    ('initial-50-mean','First overhead frame only'),
    ('live-50-mean','Live overhead'),
    ('memory-50-mean','First frame + live overhead'),
    ('dual-50-mean','First frame + live side view'),
    ('compact-50-mean','Side view with a smaller encoder'),
    ('native-50-mean','First frame + full-resolution overhead')]):
    with (root/f'{name}-fresh.csv').open() as f:
        rows=list(csv.DictReader(f))
    assert len(rows)==300
    n=sum(r['result']!='success' for r in rows)
    y=209+59*i
    text(43,y,label,21)
    d.rectangle((526,y+3,962,y+26),fill='#294052')
    if n: d.rectangle((526,y+3,526+5.4*n,y+26),fill=gold)
    text(982,y,str(n),21,gold)
    text(1052,y,f'{1-n/300:.1%}',21,mint)
d.line((43,700,1178,700),fill='#566b7b')
text(43,727,'Rows 3–8 average the joint commands of three models. No trial uses simulator cube coordinates.',20)
canvas.save(root/'comparison.png')
