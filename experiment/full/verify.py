"""Verify assets, unchanged robot dynamics, contact identities and saved experiment records."""
import csv
import json
from pathlib import Path
import numpy as np
import mujoco as mj
from .sim import Sim, MODEL, JOINTS, score, fingerprint, verify_assets, Camera, centroid
from .pipeline import digest, ensure_version, SEEDS, LOW, HIGH, wilson


def verify(out,audit_dir=None):
    out=Path(out)
    verify_assets()
    sim=Sim();upstream=mj.MjModel.from_xml_path(str(MODEL/'so101.xml'))
    assert sim.m.nmesh==upstream.nmesh==18
    assert sim.m.nu==6 and sim.m.opt.timestep==.002
    np.testing.assert_array_equal(sim.m.jnt_qposadr[:6],np.arange(6))
    assert sim.m.joint('block_free').qposadr[0]==6
    np.testing.assert_allclose(sim.m.geom_size[sim.cube],[.015,.015,.015],rtol=0,atol=0)
    assert sim.m.body_mass[sim.m.body('block').id]==.025
    for field in ('jnt_range','jnt_axis','jnt_pos','dof_damping','dof_frictionloss','dof_armature'):
        np.testing.assert_array_equal(getattr(sim.m,field)[:6],getattr(upstream,field))
    for field in ('actuator_gainprm','actuator_biasprm','actuator_ctrlrange','actuator_forcerange'):
        np.testing.assert_array_equal(getattr(sim.m,field),getattr(upstream,field))
    for field in ('body_mass','body_inertia','body_ipos','body_iquat','body_pos','body_quat'):
        np.testing.assert_array_equal(getattr(sim.m,field)[:upstream.nbody],getattr(upstream,field))
    robot_geoms=np.flatnonzero((sim.m.geom_bodyid>0)&(sim.m.geom_bodyid<upstream.nbody))
    assert len(robot_geoms)==upstream.ngeom
    for field in ('geom_type','geom_bodyid','geom_group','geom_pos','geom_quat','geom_size',
                  'geom_contype','geom_conaffinity','geom_friction','geom_solref','geom_condim'):
        np.testing.assert_array_equal(getattr(sim.m,field)[robot_geoms],getattr(upstream,field))
    meshes=[i for i in sim.jaws if sim.m.geom_type[i]==mj.mjtGeom.mjGEOM_MESH]
    assert len(meshes)==3 and {sim.jaws[i] for i in meshes}=={0,1}
    assert len({sim.jaws[i] for i in sim.jaws if sim.jaws[i]==0})==1
    ik_rows=[]
    points=[(.22,-.06),(.19,-.095),(.19,-.025),(.25,-.095),(.25,-.025),
            (.19,-.06),(.25,-.06),(.22,-.095),(.22,-.025)]
    targets=[(x,y,z) for x,y in points for z in (.016,.06)]+[(.22,.09,.021),(.22,.09,.06)]
    for xyz in targets:
        q=sim.ik(*xyz);sim.kin.qpos[:5]=q;mj.mj_forward(sim.m,sim.kin)
        actual=sim.gripper(sim.kin);R=sim.kin.body('gripper').xmat.reshape(3,3)
        error=float(np.linalg.norm(actual-xyz))
        margin=float(np.min(np.minimum(q-sim.m.jnt_range[:5,0],sim.m.jnt_range[:5,1]-q)))
        assert error<.00045 and margin>=0
        ik_rows.append(dict(target=list(xyz),joints=q.tolist(),grasp_position=actual.tolist(),
                            position_error_mm=error*1000,min_joint_limit_margin_rad=margin,
                            vertical_axis_error=float(np.linalg.norm(R[:,2]-[0,0,1]))))
    ((Path(audit_dir) if audit_dir is not None else out)/'ik_audit.json').write_text(json.dumps(ik_rows,indent=2)+'\n')
    meta=json.loads((out/'dataset.json').read_text());ensure_version(meta)
    assert digest(out/'dataset.npz')==meta['sha256']
    data=np.load(out/'dataset.npz')
    assert data['q'].shape==data['u'].shape==(50,110,6)
    assert np.isfinite(data['q']).all() and np.isfinite(data['u']).all()
    np.testing.assert_array_equal(data['q'][:,1:],data['physics'][:,:-1,:6])
    import torch
    for path in out.glob('act-*.pt'):
        c=torch.load(path,map_location='cpu',weights_only=True)
        ensure_version(c['config']);assert c['config']['dataset_sha256']==meta['sha256']
        if (out/'training_source.py').exists():
            assert digest(out/'training_source.py')==c['config']['training_code_sha256']
        n=c['config']['demos']
        q,u,f=[torch.tensor(data[k][:n],dtype=torch.float32) for k in ('q','u','feature')]
        for name,expected in [('qm',q.mean((0,1))),('qs',q.std((0,1)).clamp_min(.01)),
                              ('am',u.mean((0,1))),('ast',u.std((0,1)).clamp_min(.01)),
                              ('fm',f.mean(0)),('fs',f.std(0).clamp_min(.01))]:
            torch.testing.assert_close(c[name],expected,rtol=0,atol=0)
        assert c['config']['chunk']==22 and c['config']['batch_size']==32
    camera=Camera(sim)
    for i in range(50):
        sim.reset(*data['xy'][i]);np.testing.assert_array_equal(data['q'][i,0],sim.d.qpos[:6])
        f,_=centroid(camera.image());np.testing.assert_array_equal(f,data['feature'][i])
        r=sim.replay(data['xy'][i],data['u'][i])
        np.testing.assert_array_equal(r['h'],data['h'][i]);assert score(r['h'])=='success'
    camera.close()
    verified=0
    for split in ('development','test','confirmation'):
        dest=out/split
        if not (dest/'manifest.json').exists():continue
        manifest=json.loads((dest/'manifest.json').read_text());ensure_version(manifest)
        positions=np.random.default_rng(SEEDS[split]).uniform(LOW,HIGH,(manifest['runs'],2))
        np.testing.assert_array_equal(positions,manifest['positions'])
        for key,sha in manifest['models'].items():assert digest(out/f'act-{key}.pt')==sha
        summary=json.loads((dest/'summary.json').read_text())
        for item in summary:
            n,s=item['demos'],item['training_seed']
            rows=list(csv.DictReader((dest/f'trials-{n}-{s}.csv').open()))
            recordings=np.load(dest/f'rollouts-{n}-{s}.npz')
            assert len(rows)==manifest['runs']
            successes=0
            for case,row in enumerate(rows):
                xy=positions[case];np.testing.assert_array_equal([float(row['x']),float(row['y'])],xy)
                h=recordings[f'{case}_h'];assert row['result']==score(h)
                assert int(row['success'])==int(row['result']=='success')
                successes+=int(row['success']);verified+=1
                if case in (0,len(rows)-1):
                    replay=sim.replay(xy,recordings[f'{case}_u'])
                    np.testing.assert_array_equal(h,replay['h'])
            assert successes==item['successes']
            np.testing.assert_allclose(wilson(successes,len(rows)),item['ci95'])
    print(f'Verified official dynamics, 18 meshes, 3 jaw collision meshes, 50 expert replays and {verified} policy records.',flush=True)
    return verified
