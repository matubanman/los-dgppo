# Paper 3 extension

This directory contains the code and paper sources for the third-paper extension
of LoS-DGPPO. The extension studies communication-free heterogeneous
leader-follower navigation and compares a stateless smooth LoS-Gabriel graph
against the Boolean RWPC controller.

## Contents

- `het_los_dgppo/` contains the JAX environment, dual-policy DGCBF training
  code, evaluation scripts, stress tests, and the best reference checkpoints.
- `minimal_sim/` contains the communication-free analytical simulator and dense
  clutter experiments.
- `paper/` contains the English and Chinese LaTeX sources, bibliography, and
  figures.

The reference checkpoints and compact summary files are included so the main
evaluation and paper-figure commands can run without retraining.

## Setup

Run these commands from the repository root.

```bash
python3 -m pip install -e .
python3 -m pip install -r paper3/requirements.txt
```

The extension reuses the root `los_dgppo` package. A GPU is useful for training,
while the included evaluation and analytical simulation scripts can run on CPU.

## Evaluation

```bash
python3 paper3/het_los_dgppo/eval_lgg_minimal.py
python3 paper3/het_los_dgppo/eval_render_het.py \
  --ckpt paper3/het_los_dgppo/runs/het_los_dgppo_s0/checkpoints/best/checkpoint.pkl
python3 paper3/het_los_dgppo/test_scaleup.py --episodes 8
python3 paper3/het_los_dgppo/test_dense_scaleup.py --episodes 8
python3 paper3/het_los_dgppo/stress_test_lgg.py --episodes 4
```

The scripts use the bundled `runs/*/checkpoints/best/checkpoint.pkl` files by
default. Generated evaluation outputs stay under the corresponding local output
directories and are ignored by Git.

## Training

```bash
python3 paper3/het_los_dgppo/train_het.py --seed 0
python3 paper3/het_los_dgppo/train_lgg_minimal.py --seed 0
```

Use `--out-dir` to keep new training runs separate from the bundled reference
runs.

## Analytical simulation

```bash
python3 paper3/minimal_sim/sim_comm_free_los.py
python3 paper3/minimal_sim/render_results.py
python3 paper3/minimal_sim/test_dense_clutter.py
python3 paper3/minimal_sim/render_dense_clutter.py
python3 paper3/minimal_sim/run_pure_system.py
```

The simulation scripts write generated files relative to `paper3/minimal_sim`,
so they are portable across machines.

## Paper figures

The plotting script consumes the bundled compact CSV and JSON summaries.

```bash
python3 paper3/paper/make_paper_figures.py
```

The LaTeX sources are `paper/main_lgg.tex` and `paper/main_lgg_zh.tex`.

## License

The extension is distributed under the repository MIT license.
