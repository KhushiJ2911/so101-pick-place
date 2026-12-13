"""Six 20-second clips from logged trials. Render from the saved simulation states."""
import csv
import subprocess
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import sim
from protocol import points, rollout, LOG
from diffusion.predict import Controller


def render():
    with (LOG / "trials.csv").open() as f:
        labels = {(int(r["demos"]),int(r["case"])):r["result"] for r in csv.DictReader(f)
                  if r["policy"]=="dp" and r["seed"]=="42"}
    agents = {n:Controller("dp", n, 42) for n in (10,25,50)}
    clips = [(n,i) for i in (7,0) for n in agents]
    fonts = [ImageFont.truetype("DejaVuSans.ttf",s) for s in (16,21,32)]
    cam = sim.mj.MjvCamera()
    sim.mj.mjv_defaultCamera(cam)
    cam.lookat[:] = [.22,.0,.065]
    cam.azimuth, cam.elevation, cam.distance = 150,-28,.46
    replay = sim.mj.MjData(sim.m)
    with sim.mj.Renderer(sim.m,height=320,width=400) as renderer:
        ff = subprocess.Popen("ffmpeg -loglevel error -y -f rawvideo -pix_fmt rgb24 -s 800x448 -r 5 -i - -c:v libx264 -threads 1 -preset veryfast -crf 19 -pix_fmt yuv420p -movflags +faststart comparison.mp4".split(),stdin=subprocess.PIPE)
        try:
            for n,i in clips:
                states = []
                result,h = rollout(agents[n],points()[i],31300+i,
                                   capture=lambda _: states.append(sim.d.qpos.copy()))
                assert result == labels[n,i], (n,i,result,labels[n,i])
                print("Verified replay",n,i,result,flush=True)
                for index in range(100):
                    t = int(np.clip((index-8)*109/79,0,109))
                    replay.qpos[:] = states[t]
                    sim.mj.mj_forward(sim.m,replay)
                    renderer.update_scene(replay,camera=cam)
                    frame = Image.new("RGB",(800,448),"#0e2132")
                    frame.paste(Image.fromarray(renderer.render()),(20,68))
                    draw = ImageDraw.Draw(frame)
                    def text(x,y,s,font=0,color="#f5f8fa"):
                        draw.text((x,y),s,font=fonts[font],fill=color)
                    text(20,18,"SO-101   /   DIFFUSION U-NET",1)
                    text(500,18,"MUJOCO   +   LEROBOT",1)
                    text(448,80,f"HELD-OUT START {i}    /    SEED 42")
                    text(448,118,f"{n} demos",2)
                    text(448,183,f"Cube height    {1000*h[t,2]:4.0f} mm",1)
                    text(448,220,f"Jaws touching    {int(h[t,5])} / 2",1)
                    text(448,297,"FINAL RESULT")
                    text(448,326,result.upper(),1,"#7fe6ce" if result=="success" else "#ffce80")
                    text(20,406,"Slow replay   /   Side view for display. The policy sees overhead RGB and joint angles.")
                    ff.stdin.write(frame.tobytes())
        finally:
            ff.stdin.close()
            if ff.wait():
                raise RuntimeError("FFmpeg failed")
