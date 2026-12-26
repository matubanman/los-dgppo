"""Supplementary mixed-obstacle illustration for Fig. 4(b).

From los_dgppo run python -m scenario_study.mixed_fig4. The generator never
queries the policy. Each episode has 8 axis-aligned boxes and 10 disks.
"""
import argparse
import json
from pathlib import Path
import numpy as np
from .maps import ObstacleScene, init, check_all, obstacle_gap
from .run import ROOT, STEPS, evaluate, metrics


def layout(rng, index):
    corners = np.array([[1, 1], [-1, 1], [1, -1], [-1, -1]])
    start, goal = [p + .095*corners + rng.uniform(-.012, .012, (4,2))
                   for p in (.285, 1.715)]
    # Separate all obstacles and reserve clear pockets around both formations.
    rect, disks = [], []
    for j in range(18):
        if j < 8:
            half = rng.uniform([.097,.048], [.165,.085])
            if rng.random() < .5:
                half = half[::-1]
            rad = 0.
        else:
            half = np.zeros(2)
            rad = rng.uniform(.066,.104)
        low = half + rad + .026
        samples = rng.uniform(low, 2.-low, (256,2))
        usable = np.ones(len(samples),bool)
        for a,h,r in ([(p,0.,.174) for p in (.285,1.715)] +
                      [(a,h,0.) for a,h in rect]+[(a,0.,r) for a,r in disks]):
            gap = np.linalg.norm(np.maximum(abs(samples-a)-half-h,0),axis=1)-rad-r
            usable &= gap >= .114
        if not usable.any():
            # Rebuild incomplete maps before evaluating any policy.
            return layout(rng,index)
        c = samples[usable][0]
        if rad:
            disks.append((c,rad))
        else:
            rect.append((c,half))
    signs = np.array([1 if index%2==0 else -1, 1 if index%4<2 else -1])
    def reflect(p):
        return 1+(p-1)*signs
    return (reflect(start), reflect(goal),
            [np.r_[reflect(c),r] for c,r in disks],
            [np.r_[reflect(c),2*h] for c,h in rect])


def generate(seed,n):
    rng = np.random.default_rng(seed)
    values = zip(*(layout(rng,i) for i in range(n)))
    start,goal,c,b = (np.asarray(v,np.float32) for v in values)
    sc = ObstacleScene(c[:,:,:2], c[:,:,2], c[:,:,2]>0, b[:,:,:2], b[:,:,2:],
                       np.zeros(b.shape[:2],np.float32), b[:,:,2]>0,
                       np.full(n,2.,np.float32),np.ones(n,bool))
    return init(start,goal,sc)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--seed',type=int,default=20261213)
    p.add_argument('--n',type=int,default=256)
    p.add_argument('--out',type=Path,default=ROOT/'results/scenario_study/mixed_fig4')
    a = p.parse_args()
    states = generate(a.seed,a.n)
    gap = float(obstacle_gap(states.scene))
    endpoints = np.asarray(check_all(states))
    assert gap >= .11399 and endpoints[:,:,0].min() >= .072
    assert endpoints[:,:,1].min() >= .122 and endpoints[:,:,2].max() <= .44
    assert endpoints[:,:,3].min() >= .05 and (np.asarray(states.tree).sum((1,2))==6).all()
    print('Minimum obstacle gap',gap,flush=True)
    steps = STEPS["DenseClutter"]
    x,record = evaluate(states,'los_dgppo',steps)
    protocol = json.loads((ROOT/'results/scenario_study/cbf_test/protocol.json').read_text())
    assert protocol['methods']['los_dgppo']['sha256'] == record['sha256']
    scores = {k: v.item() if isinstance(v,np.generic) else v for k,v in metrics(x).items()}
    print(scores,flush=True)
    out = a.out
    out.mkdir(parents=True,exist_ok=False)
    np.savez_compressed(out/'MixedClutter__los_dgppo.npz',**x)
    (out/'protocol.json').write_text(json.dumps(dict(seed=a.seed,n=a.n,steps=steps,
        cases=['MixedClutter'],methods={'los_dgppo':record},pillars=10,rectangles=8,
        min_obstacle_gap=gap,metrics=scores),indent=2)+'\n')


if __name__ == '__main__':
    main()
