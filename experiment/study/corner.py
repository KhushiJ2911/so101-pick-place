"""Post-hoc challenge based on the cluster of errors in the low-X low-Y corner."""
from study.confirm import confirm, load, torch, np, sim, ROOT, OBS_STATE, OBS_ENV_STATE, CENTER, SPAN
from study.camera import observe

@torch.inference_mode()
def inspect():
    xy = np.random.default_rng(31893).uniform(CENTER-SPAN,CENTER+SPAN,(300,2))[252]
    sim.reset(*xy)
    feature = torch.Tensor(observe(128))[None]
    policies = [load('rgb_128_50',seed) for seed in (42,43,44)]
    h = []
    for i in range(5):
        q = torch.Tensor(sim.d.qpos[:6])
        predictions = []
        for p,m,s in policies:
            obs = {OBS_STATE:((q-m)/s)[None], OBS_ENV_STATE:feature}
            predictions.append(p.predict_action_chunk(obs)[0]*s+m)
        for cmd in torch.stack(predictions).mean(0).numpy():
            sim.step(cmd)
            h.append(sim.trace())
    print(sim.score(h),np.round(h[-10:],5),flush=True)
    np.savetxt(ROOT/'replication-case252.csv',h,delimiter=',',header='x,y,z,speed,angle,jaws',comments='')

if __name__=='__main__':
    inspect()
    starts = np.random.default_rng(32156).uniform([.19,-.095],[.20,-.085],(100,2))
    for name in ['rgb_128_50','rgb_128_25']:
        confirm((name,'mean'),'corner',starts)
