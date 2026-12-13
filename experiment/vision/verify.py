"""Verify native pooling and the public RGB inference interface on three logged trials."""
import csv
import torch
import numpy as np
from vision.test_rgb import sim,top,ROOT
from vision.controller import VisualACT
from vision.checklight import changed

agent = VisualACT('native',(42,43,44))
rng = np.random.default_rng(127609)
pts = rng.uniform([.19,-.095],[.25,-.025],(300,2))
factors = rng.uniform(.60,1.,300)
rows = list(csv.DictReader((ROOT/'native-50-mean-lighting.csv').open()))
for idx,point in zip([0,100,200],changed(pts[::100],factors[::100])):
    sim.reset(*point)
    rgb = top()
    agent.reset(rgb)
    encoder = agent.models[0][1]
    x = torch.tensor(agent.exposure(rgb)).float().view(-1,3)
    x = x/(x.mean(1,keepdim=True)+4)
    colors = (((x[:,:2]-x[:,1:])*12+16).floor().clamp(0,31)+.5-16)/12
    weights = (6*encoder.score(colors).tanh()).double().softmax(0)
    a = ((torch.arange(128)+.5)/128-.5)*5
    y,x = torch.meshgrid(a,a,indexing='ij')
    direct = weights.T@torch.stack([x,-y],-1).reshape(-1,2).double()
    torch.testing.assert_close(direct.float(),encoder(agent.reference),atol=5e-5,rtol=1e-4)
    h = []
    for _ in range(5):
        for u in agent.predict(sim.d.qpos[:6],top()):
            sim.step(u)
            h.append(sim.trace())
    assert sim.score(h)==rows[idx]['result']
    print(idx,sim.score(h))
