"""Official SO-101 plus task objects. All robot dynamics remain upstream defaults."""
from pathlib import Path
import hashlib
import json
import xml.etree.ElementTree as ET
import numpy as np
import mujoco as mj
from scipy.optimize import least_squares

ROOT = Path(__file__).resolve().parents[2]
MODEL = ROOT / 'models/so101'
GOAL = np.array([.22, .09])
LOW, HIGH = np.array([.19, -.095]), np.array([.25, -.025])
JOINTS = ['shoulder_pan', 'shoulder_lift', 'elbow_flex', 'wrist_flex', 'wrist_roll', 'gripper']
DT, SUBSTEPS, LENGTH = .002, 25, 110
GRASP_OFFSET = np.array([.006, 0, -.094])


def fingerprint():
    h = hashlib.sha256()
    for p in [Path(__file__), MODEL/'so101.xml', MODEL/'provenance.json']:
        h.update(p.read_bytes())
    return h.hexdigest()


def build():
    root = ET.parse(MODEL/'so101.xml').getroot()
    root.find('compiler').set('meshdir', str(MODEL/'assets'))
    root.find('option').set('timestep', str(DT))
    visual = root.find('visual')
    ET.SubElement(visual, 'global', offwidth='1920', offheight='1080')
    ET.SubElement(visual, 'quality', shadowsize='4096', offsamples='4')
    ET.SubElement(visual, 'headlight', ambient='.25 .25 .25', diffuse='.55 .55 .55', specular='.1 .1 .1')
    root.find('worldbody').extend(ET.fromstring('''<task>
      <light pos=".1 -.25 1.1" dir=".1 .1 -1" diffuse=".75 .75 .75"/>
      <light pos=".6 .4 .8" dir="-.4 -.3 -1" diffuse=".45 .45 .45" castshadow="false"/>
      <camera name="presentation" pos=".62 -.57 .43" xyaxes=".778 .628 0 -.285 .352 .892" fovy="40"/>
      <camera name="side" pos=".5 .5 .38" xyaxes="-.747 .665 0 -.27 -.304 .914" fovy="43"/>
      <camera name="overhead" pos=".22 -.06 .40" quat="1 0 0 0" fovy="24"/>
      <geom name="table" type="plane" size="1 1 .01" rgba=".65 .67 .69 1"/>
      <site name="target" type="cylinder" pos=".22 .09 .0001" size=".045 .0001" rgba=".08 .62 .45 .6" group="0"/>
      <body name="block" pos=".21 -.06 .015"><freejoint name="block_free"/>
        <geom name="cube" type="box" size=".015 .015 .015" mass=".025" rgba=".97 .12 .08 1"/>
      </body></task>'''))
    return mj.MjModel.from_xml_string(ET.tostring(root, encoding='unicode'))


class Sim:
    def __init__(self):
        self.m = build()
        self.d = mj.MjData(self.m)
        self.kin = mj.MjData(self.m)  # IK never mutates a running physics episode.
        assert [self.m.joint(i).name for i in range(6)] == JOINTS
        assert self.m.nu == 6 and self.m.nmesh == 18
        self.cube = self.m.geom('cube').id
        # Body AND active geom group identify the actual jaw, including unnamed meshes.
        fixed = self.m.body('gripper').id
        moving = self.m.body('moving_jaw_so101_v1').id
        self.jaws = {i: 0 if int(self.m.geom_bodyid[i]) == fixed else 1
                     for i in range(self.m.ngeom)
                     if int(self.m.geom_bodyid[i]) in (fixed, moving)
                     and int(self.m.geom_group[i]) in (3, 4)
                     and (self.m.geom_contype[i] or self.m.geom_conaffinity[i])}
        self.home = np.r_[self.ik(.22, 0, .06), .48]
        self.reset(.22, -.06)

    def gripper(self, data=None):
        b = (data or self.d).body('gripper')
        return b.xpos + b.xmat.reshape(3, 3) @ GRASP_OFFSET

    def ik(self, x, y, z):
        def residual(q):
            self.kin.qpos[:5] = q
            mj.mj_forward(self.m, self.kin)
            R = self.kin.body('gripper').xmat.reshape(3, 3)
            return np.r_[self.gripper(self.kin)-[x, y, z], .1*(R[:, 2]-[0, 0, 1]), .1*R[1, 0]]
        fit = least_squares(residual, [-np.arctan2(y, x-.039), 0, 0, 1, 0],
                            bounds=self.m.jnt_range[:5].T, ftol=1e-11, xtol=1e-11, gtol=1e-11)
        if fit.cost > 1e-7:
            raise ValueError(f'Unreachable IK: {(x,y,z)} residual {fit.fun}')
        return fit.x

    def script(self, x, y):
        above, grasp = self.ik(x, y, .06), self.ik(x, y, .016)
        transfer, release = self.ik(*GOAL, .06), self.ik(*GOAL, .021)
        prev = self.home.copy()
        actions = []
        for q, g, n in [(above,.48,14), (grasp,.48,12), (grasp,.12,7), (above,.12,13),
                         (transfer,.12,23), (release,.12,10), (release,.48,7),
                         (transfer,.48,12), (transfer,.48,12)]:
            target = np.r_[q, g]
            for t in np.arange(1, n+1)/n:
                actions.append(prev + (target-prev)*t*t*(3-2*t))
            prev = target
        actions = np.array(actions)
        assert actions.shape == (LENGTH, 6)
        assert (actions >= self.m.actuator_ctrlrange[:, 0]-1e-6).all()
        assert (actions <= self.m.actuator_ctrlrange[:, 1]+1e-6).all()
        return actions

    def reset(self, x, y):
        mj.mj_resetData(self.m, self.d)
        self.d.qpos[:6] = self.d.ctrl[:] = self.home
        self.d.qpos[6:8] = x, y
        mj.mj_forward(self.m, self.d)

    def step(self, action):
        if not np.isfinite(action).all():
            raise ValueError('Nonfinite action')
        self.d.ctrl[:] = action
        mj.mj_step(self.m, self.d, nstep=SUBSTEPS)

    def contacts(self):
        touching = set()
        for c in self.d.contact:
            a, b = map(int, c.geom)
            if a == self.cube and b in self.jaws:
                touching.add(self.jaws[b])
            if b == self.cube and a in self.jaws:
                touching.add(self.jaws[a])
        return touching

    def trace(self):
        return np.r_[self.d.qpos[6:9], np.linalg.norm(self.d.qvel[6:9]),
                     self.d.qpos[5], len(self.contacts())]

    def replay(self, xy, commands, callback=None):
        self.reset(*xy)
        states, history, poses, physics = [], [], [], []
        for i, u in enumerate(commands):
            states.append(self.d.qpos[:6].copy())
            self.step(u)
            history.append(self.trace())
            poses.append(self.gripper())
            physics.append(self.d.qpos.copy())
            if callback:
                callback(i, self)
        return {k: np.array(v) for k, v in dict(q=states, u=commands, h=history,
                                               poses=poses, physics=physics).items()}


def score(history):
    x, y, z, speed, opening, jaws = np.asarray(history).T
    distance = np.hypot(x-GOAL[0], y-GOAL[1])
    held = (z > .045) & (jaws == 2)
    if not held.any():
        return 'missed grasp' if not (jaws == 2).any() else 'insufficient lift'
    if not np.any(held & (distance < .035)):
        return 'lost in transport'
    settled = (distance < .023) & (abs(z-.015) < .002) & (speed < .01) & (opening > .32) & (jaws == 0)
    return 'success' if len(settled) >= 10 and settled[-10:].all() else 'placement or release'


def render_options():
    opt = mj.MjvOption()
    opt.geomgroup[:] = [1, 1, 1, 0, 0, 0]  # visual meshes visible, collisions still active
    opt.sitegroup[:] = [1, 0, 0, 0, 0, 0]
    return opt


class Camera:
    def __init__(self, sim, width=128, height=128):
        self.sim = sim
        self.renderer = mj.Renderer(sim.m, height, width)
        self.options = render_options()

    def image(self, name='overhead'):
        self.renderer.update_scene(self.sim.d, camera=name, scene_option=self.options)
        return self.renderer.render().copy()

    def close(self):
        self.renderer.close()


def centroid(rgb):
    r, g, b = rgb.astype(float).transpose(2, 0, 1)
    mask = (r > 110) & (r > 1.4*g) & (r > 1.6*b)
    y, x = np.where(mask)
    if len(x) < 8:
        raise ValueError(f'Missing red cube: {len(x)} pixels')
    h, w = rgb.shape[:2]
    return np.array([((x.mean()+.5)/w-.5)*5, (.5-(y.mean()+.5)/h)*5], np.float32), mask


def verify_assets():
    meta = json.loads((MODEL/'provenance.json').read_text())
    for name, digest in meta['sha256'].items():
        assert hashlib.sha256((MODEL/name).read_bytes()).hexdigest() == digest, name
    return meta['commit']
