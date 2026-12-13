"""Offline fault isolation only. Expert interventions never contribute to policy scores."""
import csv
import numpy as np
import sim
from evaluate import rollout

def gripper():
    body = sim.d.body('gripper')
    return body.xpos + body.xmat.reshape(3,3) @ [.006,0,-.094]

def replay(xy,commands):
    sim.reset(*xy)
    h, poses = [], []
    for cmd in commands:
        sim.step(cmd)
        h.append(sim.trace())
        poses.append(gripper())
    return sim.score(h), np.array(poses)

with open('runs.csv') as src, open('study/diagnosis.csv','w') as dst:
    out = csv.writer(dst,lineterminator='\n')
    out.writerow(['demos','case','result','preclose_xyz_mm','lift_xyz_mm','approach_only',
                  'close_lift_only','transfer_only','through_lift'])
    for row in csv.DictReader(src):
        xy = np.array([float(row[key]) for key in ('x','y')])
        expert = sim.script(*xy)
        verdict,reference = replay(xy,expert)
        assert verdict=='success'
        cmds = []
        history = rollout(int(row['demos']),xy,lambda *_:cmds.append(sim.d.ctrl.copy()))
        assert sim.score(history)==row['result']
        verdict,poses = replay(xy,cmds)
        assert verdict==row['result']
        diffs = np.linalg.norm(poses-reference,axis=1)*1000
        tests = []
        if verdict!='success':
            for first,end in [(0,26),(26,46),(46,69),(0,46)]:
                altered = np.array(cmds)
                altered[first:end] = expert[first:end]
                tests.append(replay(xy,altered)[0])
        out.writerow([row['demos'],row['case'],verdict,diffs[25],diffs[45],*(tests or ['']*4)])
