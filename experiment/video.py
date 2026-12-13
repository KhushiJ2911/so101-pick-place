"""Render exactly 120 seconds from verified policy replays."""
import subprocess
from PIL import Image, ImageDraw, ImageFont
import numpy as np
from evaluate import rollout,sim

W,H=960,540
ink='#101c2a'
mint='#60ebc2'
white='#f3f6fa'
muted='#aac1d6'
gold='#ffd46b'
fonts={}
def label(x,y,s,size,color=white,bold=False):
    key=(size,bold)
    if key not in fonts:
        fonts[key]=ImageFont.truetype('DejaVuSans'+('-Bold' if bold else '')+'.ttf',size)
    draw.text((x,y),s,font=fonts[key],fill=color)

def base():
    global frame,draw
    frame=Image.new('RGB',(W,H),ink)
    draw=ImageDraw.Draw(frame)
    label(38,28,'SO-101    /    MUJOCO                                     LEROBOT   +   ACT',19,mint,True)
    draw.line((38,72,920,72),fill='#365068',width=2)

def card(title,*lines):
    base()
    label(38,117,title,36,white,True)
    for i,s in enumerate(lines):
        label(40,210+55*i,s,24,gold if i==0 else muted)
    buf=frame.tobytes()
    for _ in range(180): proc.stdin.write(buf)

proc=subprocess.Popen('ffmpeg -loglevel error -y -f rawvideo -pix_fmt rgb24 -s 960x540 -r 20 -i - -c:v libx264 -threads 3 -preset veryfast -crf 18 -pix_fmt yuv420p -movflags +faststart comparison.mp4'.split(),stdin=subprocess.PIPE)
card('How many demos does a pick need?',
     '10, 25 or 50 scripted demonstrations',
     'Each policy faces the same 40 unseen cube positions.',
     'Inputs include joint angles, initial cube XY and time.',
     'The camera shows the replay. ACT gets no pixels.')
card('What counts as a success?',
     'Lift the cube 30 mm with both jaws in contact.',
     'Carry it above the green target, release and retreat.',
     'Finish within 23 mm of center and stable for 0.5 s.',
     'Next up are four selected starts, each replayed three times.')
traces=np.load('traces.npz')
sim.m.geom_group[:]=0
cases=[
(21,'A drop during transfer','With 10 demos the cube rises, then slips away.'),
(23,'A regression at 50 demos','The last policy never establishes two-jaw contact.'),
(34,'A shared blind spot','All three touch both sides but fail to lift high enough.'),
(35,'A near miss on the scorecard','The 50-demo run ends on target but peaks below 45 mm.')]
with sim.mj.Renderer(sim.m,360,480) as renderer:
    for case,title,caption in cases:
        xy=list(sim.tests())[case][1]
        for n in [10,25,50]:
            ref=traces[f'{n}_{case}']
            outcome=sim.score(ref)
            def show(i,row):
                base()
                renderer.update_scene(sim.d,camera='view')
                frame.paste(Image.fromarray(renderer.render()),(38,90))
                label(545,94,f'EDGE    /    CASE {case}',18,muted,True)
                label(545,134,f'{n} demos',34,white,True)
                label(545,194,title,22,gold)
                label(545,253,f'Cube center     {row[2]*1000:4.0f} mm',21)
                label(545,290,f'Jaws touching     {int(row[5])} / 2',21)
                label(545,350,'FINAL VERDICT',15,muted,True)
                label(545,378,outcome.upper(),23,mint if outcome=='success' else gold,True)
                label(38,468,caption,22)
                draw.rectangle((38,516,38+int(882*(i+1)/110),520),fill=mint)
                proc.stdin.write(frame.tobytes())
            np.testing.assert_allclose(rollout(n,xy,show),ref,atol=1e-7)
card('25 and 50 tied overall',
     'Demos          Interior           Edge              Combined',
     '10                  18 / 20             12 / 20            75%',
     '25                  18 / 20             18 / 20            90%',
     '50                  20 / 20             16 / 20            90%',
     'From 25 to 50, three cases improved and three regressed.')
card('Where did the 18 failures start?',
     '13    Both jaws touched, but the lift criterion failed.',
     '  3    No simultaneous contact with both jaws.',
     '  2    Lift succeeded but transfer failed.',
     'These are first failed stages across all 120 trials.')
card('What would I change next?',
     'Test whether more edge examples help at a fixed budget.',
     'Compare 25 uniform demos with 25 edge-weighted demos.',
     'Repeat across seeds and score on fresh held-out starts.',
     'Inspect contact timing and slip before changing the gripper.')
card('25 demos reached 90% in this run.',
     'That leaves four failures in 40 attempts.',
     'One training seed, one cube and perfect initial localization.',
     'The result says little about camera errors or real hardware.',
     'A deployment threshold needs a larger, independent test.')
proc.stdin.close()
assert proc.wait()==0
