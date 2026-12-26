"""Run Table II's four methods on the same 256 Fig. 4(b) layouts.
Execute python -m scenario_study.mixed_table2 in the los_dgppo repository.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from .mixed_fig4 import generate
from .run import ROOT, STEPS, evaluate, metrics


def main():
    study = ROOT / 'results/scenario_study'
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=study/'mixed_table2')
    args = parser.parse_args()
    cfg = json.loads((study/'cbf_test/protocol.json').read_text())
    ref = json.loads((study/'mixed_fig4/protocol.json').read_text())
    assert ref['seed'] == cfg['seed'] and ref['n'] == cfg['n'] == 256
    assert ref['steps'] == STEPS['DenseClutter'] == 240
    states = generate(ref['seed'],ref['n'])
    records = dict(ref)
    records.pop('metrics')
    records['methods'] = {}
    scores = []
    args.out.mkdir(parents=True,exist_ok=False)
    with np.load(study/'mixed_fig4/MixedClutter__los_dgppo.npz') as original:
        for method in ['los_dgppo','gnn_ppo_penalty','vanilla_dgppo','dec_cbf_qp']:
            if method == 'los_dgppo':
                # Use the full archived experiment that supplied Fig. 4(b).
                x,model = dict(original),ref['methods'][method]
            else:
                x,model = evaluate(states,method,ref['steps'],alpha=cfg['methods']['dec_cbf_qp']['alpha'])
            assert json.loads(json.dumps(model)) == cfg['methods'][method], (model,cfg['methods'][method])
            for key in ('centers','radii','valid','rect','wh','rect_valid','tree','goal','size'):
                np.testing.assert_array_equal(x[key],original[key])
            np.testing.assert_array_equal(x['pos'][:,0],original['pos'][:,0])
            scores.append(dict(case='MixedClutter',variant='10_pillars_8_boxes',method=method,**metrics(x)))
            print(scores[-1],flush=True)
            np.savez_compressed(args.out/f'MixedClutter__{method}.npz',**x)
            records['methods'][method] = model
    with (args.out/'results.csv').open('w',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=scores[0])
        writer.writeheader()
        writer.writerows(scores)
    (args.out/'protocol.json').write_text(json.dumps(records,indent=2)+'\n')


if __name__=='__main__':
    main()
