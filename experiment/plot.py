"""Plot the same 40 test starts on common axes."""
import csv
from PIL import Image, ImageDraw, ImageFont

img=Image.new('RGB',(1260,530),'#101c2a')
d=ImageDraw.Draw(img)
def text(x,y,s,size=20,color='white'):
    d.text((x,y),s,font=ImageFont.truetype('DejaVuSans.ttf',size),fill=color)

text(38,20,'SO-101    /    Outcomes by starting position',30)
text(39,68,'Green dots pass. Gold crosses fail. The inner rectangle marks the interior test region.',21,'#b8ccdd')
rows=list(csv.DictReader(open('runs.csv')))
for i,n in enumerate([10,25,50]):
    left=42+i*415
    subset=[r for r in rows if int(r['demos'])==n]
    count=sum(r['result']=='success' for r in subset)
    text(left,120,f'{n} demos      {count} / 40',25)
    d.rectangle((left,170,left+340,480),fill='#253950')
    d.rectangle((left+34,201,left+306,449),outline='#6e899d',width=2)
    for row in sorted(subset,key=lambda r:r['result']!='success'):
        x=left+(float(row['x'])-.19)/.06*340
        y=170+(-.025-float(row['y']))/.07*310
        if row['result']=='success':
            d.ellipse((x-6,y-6,x+6,y+6),fill='#60ebc2',outline='#101c2a')
        else:
            for k in [-7,7]:
                d.line((x-7,y-k,x+7,y+k),fill='#ffd46b',width=4)
    text(left,490,'190 mm               x                 250 mm',17,'#b8ccdd')
img.save('positions.png')
