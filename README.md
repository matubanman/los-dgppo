# LOS-DGPPO: Line-of-Sight Connectivity-Preserving Multi-Robot Safe Optimal Control via Discrete Graph Control Barrier Functions

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![JAX](https://img.shields.io/badge/Accelerated%20by-JAX%20%2F%20Flax-orange.svg)](https://github.com/jax-ml/jax)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

**[English](README.md) | [简体中文](README_CN.md)**

Official JAX/Flax implementation of **LOS-DGPPO**, a centralized-training decentralized-execution (CTDE) safe multi-robot reinforcement learning and optimal control framework that jointly certifies **2-D LiDAR collision avoidance** and **all-time unoccluded line-of-sight (LoS) network connectivity** under bounded double-integrator dynamics in $\mathcal{O}(1)$ per-robot inference time.

---

## Visual Overview

| Untrained Policy vs. Trained LOS-DGPPO (`RandomClutter`) | Zero-Shot Generalization (`18` Rotated Rectangular Blocks) | Zero-Shot Team Scale-Up (`N = 4 -> 16` Robots) |
| :---: | :---: | :---: |
| ![Random Clutter](assets/random_clutter_before_vs_after.gif) | ![Dense Scattered](assets/dense_scattered_demo.gif) | ![Scale-Up N=16](assets/scaleup_n16_zeroshot.gif) |

---

## Key Contributions & Code Correspondence

1. **Four-Head Local LiDAR-LoS Constraints (`los_dgppo/env/los_lidar_env.py`)**
   Formulates dimensionless, purely local sensor-based constraint heads $h_i^{(1:4)}(o_{i,k}) \le 0$ over an episode-fixed bounded-degree Euclidean minimum spanning tree (MST) $T_\star$:
   - $h_i^{(1)}$: LiDAR obstacle avoidance;
   - $h_i^{(2)}$: inter-robot separation;
   - $h_i^{(3)}$: designated spanning-tree communication range ($\le R_{\mathrm{LoS}}$);
   - $h_i^{(4)}$: closed-form LiDAR point-to-segment unoccluded visibility ($\tilde{c}_{ij}^{\mathrm{LoS}} \ge r_{\mathrm{LoS}}$).

2. **Occluder-Aware Local Heterogeneous Graph & Role-Differentiated Smooth Cutoff (`los_dgppo/nn/gnn.py`)**
   Combines dual-criterion LiDAR ray selection ($K_{\mathrm{ego}}$ closest rays $\cup$ $K_{\mathrm{seg}}$ rays closest to each designated LoS link), 10-D occluder-augmented edge features $e_{ij,k}^{\mathrm{aug}}$, and a $C^1$ cosine role-differentiated gate $w_{ij}$ that preserves full attention weight $w_{ij} \equiv 1$ on tree neighbors up to $R_{\mathrm{LoS}}$ while guaranteeing zero topological jump when non-tree robots enter or exit $R_s$. Fixed per-robot local token capacity (`30` tokens) yields $\mathcal{O}(1)$ per-robot execution time (`< 0.03 ms/robot` on GPU).

3. **Interior-Zero Cooperative LoS Margin Cost (`los_dgppo/env/los_lidar_env.py`)**
   Couples hard barrier projection with a $C^1$ piecewise-quadratic margin cost $l_{\mathrm{LoS}}(x_k)$ that vanishes identically inside the comfort zone ($\|p_j - p_i\|_2 \le R_{\mathrm{des}}$ and $\bar{c}_{ij}^{\mathrm{LoS}} \ge r_{\mathrm{buf}}$), eliminating steady-state goal offset while inducing emergent corner-relay behavior in nonconvex passages.

4. **Dual-Rollout Constrained PPO (`los_dgppo/algo/los_dgppo.py`)**
   Trains a centralized translation-invariant cost critic $V_\phi^l(x_k)$ on stochastic rollouts and a decentralized 4-head neural LoS-DGCBF critic $\{V_\psi^{h^{(m)}}(o_{i,k})\}_{m=1}^4$ via per-head independent discounted max-Bellman backups on deterministic rollouts, updating the policy via decoupled violation projection.

---

## Installation

```bash
git clone https://github.com/matubanman/los-dgppo.git
cd los-dgppo

python -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -e .
```

> **GPU Acceleration (Optional, Recommended for Training):** Install the CUDA-enabled build of JAX matching your CUDA version following the [official JAX installation guide](https://jax.readthedocs.io/en/latest/installation.html), e.g. `pip install -U "jax[cuda12]"`. Evaluation and the interactive manual simulator run smoothly on both GPU and CPU.

---

## 30-Second Quickstart (With Bundled Pretrained Weights)

A pretrained `N = 4` checkpoint is bundled at `pretrained/los_dgppo_n4_s0/`, so you can evaluate and interact with the learned policy immediately without training from scratch:

### 1. Launch the Interactive Visual Simulator (`manual_tester.py`)

```bash
python manual_tester.py --port 8765
```

Open `http://127.0.0.1:8765` in your browser to:
- Draw, drag, resize, rotate (mouse wheel), and delete cylindrical or rotated-rectangle obstacles live with **zero JAX recompilation**;
- Drag robot start positions, drag goal stars `★` dynamically mid-flight, or manually edit spanning-tree edges $T_\star$;
- Compare **LOS-DGPPO**, **Reactive LoS-CBF-QP**, and **Nominal PD** back-to-back on the exact same custom map;
- Drive any robot manually with `WASD` / Arrow keys to observe emergent LoS corner-relay positioning from teammates;
- Monitor real-time 32-beam LiDAR hits, $h_i^{(1:4)}$, and neural barrier values $V_\psi^{h^{(1:4)}}$, and export `.gif` replays with one click.

### 2. Evaluate the Pretrained Checkpoint Across Scenarios & Team Sizes

```bash
# In-distribution RandomClutter (256 unseen maps) and GIF export
python evaluate.py --run pretrained/los_dgppo_n4_s0 --scenario RandomClutter --episodes 256 --render-gif demo_clutter.gif

# Zero-shot generalization to Nonconvex L-Corridor & Narrow Doorway
python evaluate.py --run pretrained/los_dgppo_n4_s0 --scenario LCorridor --episodes 256
python evaluate.py --run pretrained/los_dgppo_n4_s0 --scenario NarrowDoorway --episodes 256

# Zero-shot generalization to 18 dense scattered rotated-rectangle obstacles
python test_dense_scattered.py --run pretrained/los_dgppo_n4_s0 --episodes 64

# Zero-shot team-size scale-up (N = 16, 32, 64, 128) with per-robot latency benchmark
for N in 16 32 64 128; do
  python evaluate.py --run pretrained/los_dgppo_n4_s0 --scenario ScaleUp -n $N --episodes 32 --batch-size 8 --measure-latency
done
```

### 3. Verify Theoretical Invariants

```bash
python verify_theory_and_env.py
```
Verifies initial $T_\star$-LoS feasibility across all scenarios, exact interior zero-bias ($l_{\mathrm{LoS}} = 0, \|\nabla l_{\mathrm{LoS}}\| = 0$), zero boundary jump across $R_s$ (`0.00e+00`), and zero-shot $N = 4 \to 32$ graph execution.

---

## Training & Reproducing Paper Experiments

### Single Training Run

```bash
# Proposed full model: LOS-DGPPO
python train.py --scenario RandomClutter --variant los_dgppo -n 4 --n-env 128 --updates 3000 --seed 0

# Baselines (Table I): vanilla_dgppo | gnn_ppo_penalty | mappo_lagrangian
python train.py --scenario RandomClutter --variant vanilla_dgppo -n 4 --n-env 128 --updates 3000 --seed 0
python evaluate.py --reactive-cbf-qp --scenario LCorridor -n 4 --episodes 256

# Ablations (Table II): w_o_los_dgcbf | w_o_los_cost | w_o_occlusion_head | w_o_role_cutoff
python train.py --scenario RandomClutter --variant w_o_los_cost -n 4 --n-env 128 --updates 3000 --seed 0
```

### Automated Batch Reproduction & LaTeX Table Export

`run_paper_experiments.py` orchestrates training and held-out blind testing in isolated subprocesses with automatic checkpoint resume and live export of IEEE `booktabs` LaTeX tables (`results/paper_tables/`):

```bash
# Preview full 5-seed job plan and estimated GPU hours
python run_paper_experiments.py --suite all --seeds 0,1,2,3,4 --dry-run

# Reproduce Table I comparative benchmark (seed 0)
python run_paper_experiments.py --suite table1 --seeds 0

# Reproduce full 5-seed Table I + Table II + Scale-Up suite
python run_paper_experiments.py --suite all --seeds 0,1,2,3,4
```

---

## Repository Structure

```text
los-dgppo/
├── los_dgppo/
│   ├── graph.py                 # Per-robot local heterogeneous star graph structure
│   ├── env/
│   │   ├── geometry.py          # Pure-JAX 2-D raycasting, segment clearance & bounded-degree MST
│   │   └── los_lidar_env.py     # Double-integrator LiDAR-LoS dynamics, 4-head constraints & benchmarks
│   ├── nn/
│   │   ├── gnn.py               # Role-gated multi-head Graph Transformer (O(1) per-robot tokens)
│   │   ├── policy.py            # Bounded-std Tanh-Gaussian decentralized policy
│   │   └── critic.py            # 4-head neural LoS-DGCBF critic & translation-invariant CTDE cost critic
│   └── algo/
│       ├── los_dgppo.py         # Dual-rollout constrained PPO (Algorithm 1) + MARL baselines
│       └── baselines.py         # Paper metric evaluator & Reactive LoS-CBF-QP baseline
├── pretrained/los_dgppo_n4_s0/  # Bundled pretrained N=4 checkpoint & config
├── assets/                      # Animated GIF & trajectory overview demonstrations
├── train.py                     # CLI training entry point (supports all baselines & ablations)
├── evaluate.py                  # Held-out evaluation, zero-shot scale-up & latency benchmark
├── manual_tester.py             # Interactive browser-based 2-D visual simulator
├── run_paper_experiments.py     # Automated multi-seed batch runner with resume & lock protection
├── export_paper_tables.py       # Markdown, CSV, and IEEE LaTeX Table I/II/Scale-Up exporter
├── test_dense_scattered.py      # Zero-shot evaluation on dense scattered rotated-rectangle maps
├── render_visualizations.py     # Multi-scenario GIF & learning-curve figure generator
└── verify_theory_and_env.py     # Unit verification of Propositions 1, 3, Remark 1 & Theorem 2
```

---

## Citation

If you find this repository useful in your research, please consider citing our paper:

```bibtex
@article{los_dgppo2026,
  title   = {Line-of-Sight Connectivity-Preserving Multi-Robot Safe Optimal Control via Discrete Graph Control Barrier Functions},
  author  = {Author, First A. and Author, Second B. and Author, Third C.},
  journal = {arXiv preprint},
  year    = {2026}
}
```

## Acknowledgements

This framework is inspired by and designed for compatibility with the open-source neural graph control barrier function benchmarks [GCBF+](https://github.com/MIT-REALM/gcbfplus) and [DGPPO](https://github.com/MIT-REALM/dgppo).

## License

Released under the [MIT License](LICENSE).
