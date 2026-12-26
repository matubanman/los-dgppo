"""Evaluate the frozen policy on fresh layouts drawn from the training generator.
Run python -m scenario_study.training_fig4 from los_dgppo.
"""
import json
import jax
import numpy as np
import yaml
from .run import ROOT, EnvConfig, LosLidarEnv, evaluate, metrics, resolve_model_dir


def main():
    study = ROOT/'results/scenario_study'
    cfg = EnvConfig(**yaml.safe_load((resolve_model_dir('los_dgppo_n4_s0')/'config.yaml').read_text())['env_cfg'])
    assert (cfg.scenario, cfg.area_size, cfg.n_obs, cfg.num_agents, cfg.max_steps) == ('RandomClutter', 2., 8, 4, 200)
    env = LosLidarEnv(cfg)
    n, seed = 64, 20261216
    keys = jax.random.split(jax.random.PRNGKey(seed), n)
    states = jax.jit(jax.vmap(lambda key: env.reset(key).env_state))(keys)
    data, checkpoint = evaluate(states, 'los_dgppo', cfg.max_steps)
    for folder in ('mixed_fig4', 'six_turn_filled_table2', 'cbf_test'):
        other = json.loads((study/folder/'protocol.json').read_text())
        assert checkpoint['sha256'] == other['methods']['los_dgppo']['sha256']
    out = study/'training_fig4'
    out.mkdir(exist_ok=False)
    np.savez_compressed(out/'RandomClutter__los_dgppo.npz', **data)
    record = dict(seed=seed, n=n, scenario=cfg.scenario, steps=cfg.max_steps,
                  env_cfg=cfg._asdict(), methods={'los_dgppo': checkpoint}, metrics=metrics(data))
    (out/'protocol.json').write_text(json.dumps(record, indent=2, default=lambda v:v.item())+'\n')
    print(record['metrics'])


if __name__ == '__main__':
    main()
