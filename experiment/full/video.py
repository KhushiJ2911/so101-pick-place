"""120-second presentation made only from recorded full-model physics rollouts."""
import csv
import hashlib
import json
import subprocess
from functools import lru_cache
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import mujoco as mj
from .sim import Sim, Camera, score, ROOT, fingerprint, verify_assets
from .pipeline import write_json, ensure_version, digest

W,H,FPS=1280,720,30
BG='#101b28';WHITE='#f5f7fa';MUTED='#c1cbd5';GREEN='#71e4bb';AMBER='#ffca72'


@lru_cache
def font(size,bold=False):
    name='DejaVuSans-Bold.ttf' if bold else 'DejaVuSans.ttf'
    return ImageFont.truetype('/usr/share/fonts/truetype/dejavu/'+name,size)


def text(img,xy,value,size=28,color=WHITE,bold=False):
    ImageDraw.Draw(img).text(xy,value,font=font(size,bold),fill=color)


def canvas(title,sub=''):
    img=Image.new('RGB',(W,H),BG)
    text(img,(32,18),title,30,bold=True)
    if sub:text(img,(32,61),sub,21,MUTED)
    return img


def set_presentation(sim):
    camera=sim.m.camera('presentation')
    z=camera.pos-np.array([.16,0,.15]);z=z/np.linalg.norm(z)
    x=np.cross([0,0,1],z);x=x/np.linalg.norm(x)
    y=np.cross(z,x)
    quat=np.empty(4);mj.mju_mat2Quat(quat,np.column_stack([x,y,z]).ravel())
    camera.quat[:]=quat;camera.fovy[0]=32


def make_video(out):
    out=Path(out);assets=ROOT/'assets';assets.mkdir(exist_ok=True)
    ensure_version(json.loads((out/'dataset.json').read_text()));verify_assets()
    identity={'source_sha256':digest(__file__),'test_manifest_sha256':digest(out/'test/manifest.json'),
              'primary_sha256':{str(n):digest(out/'test'/f'trials-{n}-42.csv') for n in (10,25,50)}}
    completed=out/'video_identity.json'
    if completed.exists() and (assets/'comparison.mp4').exists() and (assets/'demo.gif').exists():
        previous=json.loads(completed.read_text())
        if all(previous.get(k)==v for k,v in identity.items()) and previous.get('mp4_sha256')==digest(assets/'comparison.mp4'):
            print('Verified cached film matches source and frozen evaluation.',flush=True);return
    cache=ROOT/'outputs/full-so101/video-cache';cache.mkdir(parents=True,exist_ok=True)
    pending=out/'comparison.pending.mp4';gif_pending=out/'demo.pending.gif'
    summary=json.loads((out/'test/summary.json').read_text())
    primary=sorted([r for r in summary if r['training_seed']==42],key=lambda r:r['demos'])
    tables={n:list(csv.DictReader((out/'test'/f'trials-{n}-42.csv').open())) for n in (10,25,50)}
    recordings={n:np.load(out/'test'/f'rollouts-{n}-42.npz') for n in tables}
    sim=Sim()
    set_presentation(sim)
    data=np.load(out/'dataset.npz')
    expert=sim.replay(data['xy'][0],data['u'][0]);assert score(expert['h'])=='success'
    np.testing.assert_array_equal(expert['h'],data['h'][0])
    chosen=[]
    # Selected examples, never used to calculate aggregate results.
    for predicate in (
        lambda i:len({tables[n][i]['result'] for n in tables})>1,
        lambda i:all(tables[n][i]['result']=='success' for n in tables),
        lambda i:tables[50][i]['result']!='success'):
        matches=[i for i in range(len(tables[10])) if predicate(i) and i not in chosen]
        if matches:chosen.append(matches[0])
    for i in range(len(tables[10])):
        if len(chosen)>=3:break
        if i not in chosen:chosen.append(i)
    failure_cases=[];seen=set()
    for n in (10,25,50):
        for r in tables[n]:
            if r['result']!='success' and r['result'] not in seen:
                failure_cases.append((n,int(r['trial_id'])));seen.add(r['result'])
    for n in (10,25,50):
        for r in tables[n]:
            item=(n,int(r['trial_id']))
            if len(failure_cases)>=4:break
            if r['result']!='success' and item not in failure_cases:failure_cases.append(item)
    failure_cases=failure_cases[:4]
    # Re-execute every selected policy sequence, checking against the actual saved outcome and trace.
    for n,i in set([(n,i) for n in tables for i in chosen]+failure_cases):
        r=tables[n][i];xy=[float(r['x']),float(r['y'])]
        replay=sim.replay(xy,recordings[n][f'{i}_u'])
        np.testing.assert_array_equal(replay['h'],recordings[n][f'{i}_h'])
        assert score(replay['h'])==r['result']
    write_json(out/'video_selection.json',dict(comparison_cases=chosen,failure_cases=failure_cases,
               source='test seed-42 autonomous rollouts; selected examples, not aggregate estimates',
               resolution=[W,H],fps=FPS,duration_seconds=120))
    @lru_cache(maxsize=6)
    def frames(n,case,width,height,camera='presentation'):
        states=expert['physics'] if n==0 else recordings[n][f'{case}_physics']
        key=hashlib.sha256(states.tobytes()+fingerprint().encode()+sim.m.cam_pos.tobytes()+sim.m.cam_quat.tobytes()+sim.m.cam_fovy.tobytes()+f'{width}-{height}-{camera}'.encode()).hexdigest()
        path=cache/f'{key}.npz'
        if path.exists():
            images=np.load(path)['frames'];assert images.shape==(110,height,width,3)
            print('cached render',n,case,width,height,flush=True);return images
        renderer=Camera(sim,width,height);images=[]
        for index,q in enumerate(states):
            if index%55==0:print('render',n,case,width,height,index,flush=True)
            sim.d.qpos[:]=q;mj.mj_forward(sim.m,sim.d)
            images.append(renderer.image(camera))
        renderer.close()
        np.savez_compressed(path,frames=np.array(images))
        return images
    # Saved failure montage uses actual recorded frames, not illustrative outcomes.
    if failure_cases:
        montage=Image.new('RGB',(1280,350*len(failure_cases)),BG)
        for row,(n,case) in enumerate(failure_cases):
            history=recordings[n][f'{case}_h'];peak=int(np.argmax(history[:,2]))
            renderer=Camera(sim,640,300)
            for column,index in enumerate((25,peak)):
                sim.d.qpos[:]=recordings[n][f'{case}_physics'][index];mj.mj_forward(sim.m,sim.d)
                montage.paste(Image.fromarray(renderer.image('presentation')),(column*640,row*350+50))
            renderer.close()
            text(montage,(18,row*350+10),f'{n} demos · case {case} · {tables[n][case]["result"]} | before closure / peak height',23)
        montage.save(assets/'failure_examples.png')
    proc=subprocess.Popen(['ffmpeg','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24',
        '-s',f'{W}x{H}','-r',str(FPS),'-i','-','-an','-c:v','libx264','-threads','3',
        '-preset','fast','-crf','19','-pix_fmt','yuv420p','-movflags','+faststart',str(pending)],stdin=subprocess.PIPE)
    total=0;previews=[]
    def emit(image):
        nonlocal total
        proc.stdin.write(image.tobytes());total+=1
        if total in (1,360,750,1500,2250,3000,3500):
            image.save(out/f'video-frame-{total:04d}.jpg',quality=92)
    def hold(image,seconds):
        for _ in range(round(seconds*FPS)):emit(image)
    def still():
        sim.reset(.22,-.06)
        cam=Camera(sim,1280,590);rgb=cam.image('presentation');cam.close();return Image.fromarray(rgb)
    hero=still();hero.save(assets/'so101_overview.png')
    intro=canvas('How much demonstration data does reliable pick-and-place need?',
                 'SO-101  |  MuJoCo  |  LeRobot ACT  |  10 / 25 / 50 scripted demos')
    intro.paste(hero,(0,110));hold(intro,8)
    # 8–20: one scripted expert, at half speed (11 seconds), then a one-second hold.
    sequence=frames(0,0,1280,590)
    for k in range(11*FPS):
        i=min(109,int(k/FPS*20*.5))
        img=canvas('Scripted expert demonstration','Bounded inverse kinematics + smooth joint targets  |  0.5x playback')
        img.paste(Image.fromarray(sequence[i]),(0,110));emit(img)
    ImageDraw.Draw(img).rectangle((0,55,W,100),fill=BG)
    text(img,(32,61),'Final expert frame held for one second.',21,MUTED)
    hold(img,1)
    # 20–35: stages visible in a second expert replay; all labels explicitly identify it as expert.
    stages=[(14,'Approach'),(26,'Descend'),(33,'Close'),(46,'Lift'),(69,'Transport'),(79,'Lower'),(86,'Release'),(98,'Retreat'),(110,'Settle')]
    for k in range(15*FPS):
        i=min(109,int(k/FPS*20*.5));stage=next(name for end,name in stages if i<end)
        img=canvas('Task and scoring  |  scripted expert',f'{stage}  |  0.5x playback; final pose held after the episode')
        img.paste(Image.fromarray(sequence[i]),(0,110))
        ImageDraw.Draw(img).rectangle((16,520,1264,706),fill=BG)
        text(img,(36,535),'Two jaws + lift >45 mm; held near target within 35 mm.',27)
        text(img,(36,580),'Release within 23 mm; speed <10 mm/s; open gripper.',27)
        text(img,(36,625),'All final 10 control samples must satisfy stable placement.',27)
        emit(img)
    # 35–70: three paired starts, each played at 0.5x for eleven seconds.
    for case in chosen:
        sequences={n:frames(n,case,426,470) for n in tables}
        for k in range(11*FPS):
            i=min(109,int(k/FPS*20*.5))
            img=canvas(f'Same held-out start  |  case {case}  |  training seed 42',
                       'Selected autonomous examples  |  initial RGB centroid + measured joints  |  0.5x playback')
            for j,n in enumerate((10,25,50)):
                x=j*426
                text(img,(x+22,105),f'{n} demos',28,bold=True)
                img.paste(Image.fromarray(sequences[n][i]),(x,154))
                result=tables[n][case]['result']
                text(img,(x+16,632),result.upper(),21,GREEN if result=='success' else AMBER,True)
            emit(img)
        print('video comparison',case,flush=True)
    ImageDraw.Draw(img).rectangle((0,55,W,100),fill=BG)
    text(img,(32,61),'End of the selected episodes; final frames held.',21,MUTED)
    hold(img,2)
    # 70–95: real evaluation failures; each full episode plays in 5.5 seconds at 1x.
    if failure_cases:
        for n,case in failure_cases:
            r=tables[n][case];sequence=frames(n,case,1280,590)
            for k in range(round(5.5*FPS)):
                i=min(109,int(k/FPS*20))
                img=canvas(f'Failure replay  |  {n} demos  |  case {case}',
                           f"Recorded outcome: {r['result']}  |  selected autonomous trial  |  1x playback")
                img.paste(Image.fromarray(sequence[i]),(0,110))
                emit(img)
            print('video failure',n,case,flush=True)
        ImageDraw.Draw(img).rectangle((0,55,W,100),fill=BG)
        text(img,(32,61),'End of the selected failure replay; final frame held.',21,MUTED)
        hold(img,25-5.5*len(failure_cases))
    else:
        img=canvas('No failures observed in this test sample','Finite simulation success does not establish perfect reliability.')
        img.paste(hero,(0,110));hold(img,25)
    # 95–110: actual CSV-derived metrics.
    img=canvas('First-attempt autonomous results','Same 300 held-out positions per controller  |  seed 42  |  Wilson 95% intervals')
    text(img,(65,125),'DEMOS',24,MUTED,True);text(img,(300,125),'SUCCESS',24,MUTED,True)
    text(img,(580,125),'RATE',24,MUTED,True);text(img,(850,125),'95% INTERVAL',24,MUTED,True)
    for j,r in enumerate(primary):
        y=190+j*98;lo,hi=r['ci95']
        text(img,(65,y),str(r['demos']),42,bold=True)
        text(img,(300,y),f"{r['successes']} / {r['trials']}",42)
        text(img,(580,y),f"{100*r['rate']:.1f}%",42,GREEN)
        text(img,(850,y),f'{100*lo:.1f}–{100*hi:.1f}%',34)
    failures=json.loads((out/'failure_summary.json').read_text())
    text(img,(65,535),f"{failures['failures']} failures across {failures['attempts']} primary attempts.",29)
    text(img,(65,590),'Positions repeat across demo counts; they are paired comparisons.',25,MUTED)
    text(img,(65,634),'Single models shown here. Additional training seeds are in the report.',25,MUTED)
    hold(img,15)
    # 110–120: measured conclusion and the next experiment.
    best=max(primary,key=lambda r:r['rate'])
    img=canvas('What this experiment establishes','Fixed red cube and target  |  scripted demos  |  limited workspace  |  simulation only')
    text(img,(55,145),f"Seed 42 best: {best['demos']} demos, {best['successes']}/{best['trials']} trials.",39,GREEN,True)
    extra=[r['rate'] for r in summary if r['demos']==50]
    if len(extra)==3:
        text(img,(55,230),f'50 demos across 3 seeds: {100*np.mean(extra):.1f}% mean, {100*np.std(extra,ddof=1):.1f} pp SD.',30)
    else:text(img,(55,230),'The result measures this controller and this scene.',31)
    text(img,(55,300),'Perception: initial red-mask centroid, not live visual feedback.',29,MUTED)
    top=max(failures['categories'],key=failures['categories'].get) if failures['categories'] else 'unobserved failures'
    text(img,(55,385),f'Most common failed stage: {top}.',29)
    text(img,(55,465),'Next: targeted grasp and recovery demos; shorter execution chunks.',28)
    text(img,(55,530),'Evaluate the frozen change on new starts and new demo collections.',28)
    text(img,(55,620),'Code, checkpoints and every trial: github.com/KhushiJ2911/so101-pick-place',22,MUTED)
    hold(img,10)
    proc.stdin.close();assert proc.wait()==0;assert total==120*FPS,total
    # Preview the matched autonomous success/failure comparison; retain the speed and outcome labels.
    subprocess.run(['ffmpeg','-loglevel','error','-y','-ss','35','-t','11','-i',str(pending),
        '-filter_complex','fps=10,scale=960:-1:flags=lanczos,split[a][b];[a]palettegen[p];[b][p]paletteuse',
        str(gif_pending)],check=True)
    probe=json.loads(subprocess.check_output(['ffprobe','-v','quiet','-show_format','-show_streams','-of','json',str(pending)]))
    write_json(out/'video_probe.json',probe)
    assert abs(float(probe['format']['duration'])-120)<.1
    stream=next(x for x in probe['streams'] if x['codec_type']=='video')
    assert (stream['width'],stream['height'],stream['codec_name'],stream['pix_fmt'])==(1280,720,'h264','yuv420p')
    pending.replace(assets/'comparison.mp4');gif_pending.replace(assets/'demo.gif')
    identity.update(mp4_sha256=digest(assets/'comparison.mp4'),gif_sha256=digest(assets/'demo.gif'))
    write_json(completed,identity)
    print('Verified video: 1280x720, H.264, 30 fps, 120 seconds',flush=True)
