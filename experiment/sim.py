from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
import mujoco as mj
from scipy.optimize import least_squares

GOAL = np.array([.22, .09])
root = ET.parse(Path(__file__).with_name("original.xml")).getroot()
for parent in root.iter():
    for child in list(parent):
        if child.tag == 'mesh' or 'mesh' in child.attrib:
            parent.remove(child)
root.find('option').set('timestep','.002')
world=root.find('worldbody')
for g in world.iter('geom'):
    g.set('rgba','1 .67 .07 1' if g.get('class')=='collision' else '.12 .16 .22 1')
world.find('body').append(ET.fromstring('<geom type="cylinder" size=".048 .03" pos=".03 0 .03" rgba=".15 .17 .21 1" contype="0" conaffinity="0"/>'))
world.extend(ET.fromstring('''<task>
<light pos=".2 -.3 .9" dir="0 .3 -1"/>
<light pos=".6 -.4 .45" dir="-.5 .4 -.4" diffuse=".6 .6 .6" castshadow="false"/>
<camera name="view" pos=".57 -.52 .48" xyaxes=".778 .628 0 -.285 .352 .892" fovy="42"/>
<geom type="plane" size="1 1 .01" rgba=".23 .3 .39 1"/>
<site type="cylinder" pos=".22 .09 .0001" size=".045 .0001" rgba=".15 .82 .6 1"/>
<body name="block" pos=".21 -.06 .015"><freejoint/>
<geom name="cube" type="box" size=".015 .015 .015" mass=".025" rgba=".97 .2 .12 1"/>
</body></task>'''))
m=mj.MjModel.from_xml_string(ET.tostring(root,encoding='unicode'))
d=mj.MjData(m)
def ik(x,y,z):
    def err(q):
        d.qpos[:5]=q
        mj.mj_forward(m,d)
        R=d.body('gripper').xmat.reshape(3,3)
        p=d.body('gripper').xpos+R@[.006,0,-.094]
        return np.r_[p-[x,y,z],.1*(R[:,2]-[0,0,1]),.1*R[1,0]]
    sol=least_squares(err,[-np.arctan2(y,x-.039),0,0,1,0],bounds=m.jnt_range[:5].T)
    if sol.cost>1e-7: raise ValueError((x,y,z,sol.x,sol.fun))
    return sol.x

def script(x,y):
    a,b=ik(x,y,.06),ik(x,y,.016)
    c,e=ik(*GOAL,.06),ik(*GOAL,.021)
    prev=np.r_[ik(.22,0,.06),.48]
    out=[]
    for q,g,n in [(a,.48,14),(b,.48,12),(b,.12,7),(a,.12,13),(c,.12,23),
                  (e,.12,10),(e,.48,7),(c,.48,12),(c,.48,12)]:
        target=np.r_[q,g]
        for t in np.arange(1,n+1)/n:
            out.append(prev+(target-prev)*t*t*(3-2*t))
        prev=target
    return np.array(out)

HOME=np.r_[ik(.22,0,.06),.48]
def reset(x,y):
    mj.mj_resetData(m,d)
    d.qpos[:6]=d.ctrl[:]=HOME
    d.qpos[6:8]=x,y
    mj.mj_forward(m,d)

def step(u):
    d.ctrl[:]=u
    mj.mj_step(m,d,nstep=25)

def trace():
    touching=set()
    for contact in d.contact:
        names=[m.geom(int(i)).name for i in contact.geom]
        if 'cube' in names:
            touching.update(s.split('_')[0] for s in names if 'jaw' in s)
    return [*d.qpos[6:9],np.linalg.norm(d.qvel[6:9]),d.qpos[5],len(touching)]

def score(history):
    x,y,z,v,g,j=np.array(history).T
    dist=np.hypot(x-GOAL[0],y-GOAL[1])
    held=(z>.045)&(j==2)
    if not held.any():
        return 'no lift' if not (j==2).any() else 'unstable grasp'
    if not np.any(held & (dist<.035)):
        return 'lost in transfer'
    settled=(dist<.023)&(abs(z-.015)<.002)&(v<.01)&(g>.32)&(j==0)
    return 'success' if settled[-10:].all() else 'placement or release'

def positions():
    rng=np.random.default_rng(2911)
    return rng.uniform([.19,-.095],[.25,-.025],(200,2))

def tests():
    rng=np.random.default_rng(1512)
    for group in ['interior','edge']:
        n=0
        while n<20:
            p=rng.uniform(-1,1,2)
            if (abs(p).max()>.8)==(group=='edge'):
                yield group, np.array([.22,-.06])+p*[.03,.035]
                n+=1

if __name__=='__main__':
    episodes=[]
    with open('expert.csv','w') as f:
        print('x,y,result',file=f)
        for xy in positions():
            actions=script(*xy)
            reset(*xy)
            states,h=[],[]
            for u in actions:
                states.append(d.qpos[:6].copy())
                step(u)
                h.append(trace())
            result=score(h)
            print(*xy,result,sep=',',file=f)
            if result=='success':
                episodes.append((states,actions,xy))
            if len(episodes)==50: break
    assert len(episodes)==50
    q,u,xy=map(np.array,zip(*episodes))
    np.savez('data.npz',q=q,u=u,xy=xy)
