# LoS-DGPPO: Learning Local Graph Policies for Decentralized Multi-Robot Navigation With Line-of-Sight Connectivity Constraints

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![JAX](https://img.shields.io/badge/Accelerated%20by-JAX%20%2F%20Flax-orange.svg)](https://github.com/jax-ml/jax)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

**[English](README.md) | [简体中文](README_CN.md)**

Official JAX/Flax implementation, **complete pretrained checkpoints (all 3 seeds, baselines, and ablations)**, and **one-command reproduction suite** for **LoS-DGPPO** (*"Learning Local Graph Policies for Decentralized Multi-Robot Navigation With Line-of-Sight Connectivity Constraints"*).

LoS-DGPPO is a decentralized local-graph navigation policy that preserves a pre-assigned spanning tree of pairwise line-of-sight (LoS) links unbroken and unoccluded throughout motion using only onboard **2-D LiDAR** and **16-byte relative neighbor states** per step—without exchanging visible-region polygons or estimating global algebraic connectivity online.

---

## Visual Overview

| Untrained vs. Trained (`RandomClutter`) | Zero-Shot Mixed Blocks | Zero-Shot Scale-Up (`N = 16`) | Diff-Drive Physical Arena (`r = 0.15 m`, `v ≤ 0.20 m/s`) |
| :---: | :---: | :---: | :---: |
| ![Random Clutter](assets/random_clutter_before_vs_after.gif) | ![Dense Scattered](assets/dense_scattered_demo.gif) | ![Scale-Up N=16](assets/scaleup_n16_zeroshot.gif) | ![Hardware Closed-Loop](assets/hardware_r015m_slow_demo.gif) |

---

## Installation (Clone & Run Directly on Any Machine)

All trained weights (`pretrained/`, ~14 MB total) and reference evaluation results (`tii_reproduction/reference_results/`) are included directly in this repository—**no retraining is required** to reproduce any paper experiment or deploy on physical robots.

```bash
git clone https://github.com/matubanman/los-dgppo.git
cd los-dgppo

python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -e .
```

> **Optional GPU Acceleration:** To run large-batch evaluations or train from scratch on an NVIDIA GPU, install CUDA-enabled JAX (e.g., `pip install -U "jax[cuda12]"`). All bundled evaluations, interactive web testing, Gazebo inference, and physical robot simulations also run out-of-the-box on **CPU**.

---

## Bundled Pretrained Models (`pretrained/`)

| Directory | Role in Paper | Included Checkpoints & Logs |
| :--- | :--- | :--- |
| `pretrained/los_dgppo_n4_s0` | **LoS-DGPPO (Seed 0, primary deployment weight)** | `checkpoints/best`, `checkpoints/3000`, `metrics.jsonl` |
| `pretrained/los_dgppo_n4_s1` | **LoS-DGPPO (Seed 1)** | `checkpoints/best`, `checkpoints/3000`, `metrics.jsonl` |
| `pretrained/los_dgppo_n4_s2` | **LoS-DGPPO (Seed 2)** | `checkpoints/best`, `checkpoints/3000`, `metrics.jsonl` |
| `pretrained/vanilla_dgppo_n4_s0` | **DGPPO** baseline (collision barriers only) | `checkpoints/2800`, `checkpoints/best`, `metrics.jsonl` |
| `pretrained/gnn_ppo_penalty_n4_s0` | **MAPPO** soft-penalty baseline | `checkpoints/best`, `metrics.jsonl` |
| `pretrained/mappo_lagrangian_n4_s0` | Primal-dual Lagrangian baseline | `checkpoints/best`, `metrics.jsonl` |
| `pretrained/w_o_los_dgcbf_n4_s0` | Ablation: **w/o LoS barriers ($h_i^{(3)}, h_i^{(4)}$)** | `checkpoints/best`, `metrics.jsonl` |
| `pretrained/w_o_role_cutoff_n4_s0` | Ablation: **w/o role-aware graph** | `checkpoints/best`, `metrics.jsonl` |
| `pretrained/w_o_occlusion_head_n4_s0` | Ablation: **w/o occlusion barrier $h_i^{(4)}$** | `checkpoints/best`, `metrics.jsonl` |
| `pretrained/w_o_los_cost_n4_s0` | Ablation: **w/o predictive buffer cost $l_{\mathrm{LoS}}$** | `checkpoints/best`, `metrics.jsonl` |

---

## Direct Reproduction Guide (Zero Retraining Required)

### 1. Interactive Browser Visual Simulator (`manual_tester.py`)

```bash
python manual_tester.py --port 8765
```
Open `http://127.0.0.1:8765` to draw/drag/rotate obstacles live, move goal stars `★` mid-flight, edit designated tree links, compare **LoS-DGPPO**, **LoS-CBF-QP**, and **Nominal PD** side-by-side, drive any robot with `WASD`, and export `.gif` animations.

### 2. Four-Robot Benchmarks & Ablations (Paper Table II)

Evaluates **DGPPO**, **LoS-CBF-QP**, **MAPPO**, all ablations, and **3 seeds of LoS-DGPPO** across 256 paired episodes each in *Dense clutter*, *Mixed obstacles*, and the *Six-turn aisle* under strict designated-link preservation ($\mathcal{E}_{\mathcal{T}} \subseteq \mathcal{E}(x_k)$ for all $k$):

```bash
# Full 256-episode paired Table II reproduction (compare against tii_reproduction/reference_results/)
python -m tii_reproduction.reproduce_table2_four_robot

# Fast 16-episode smoke test on CPU
python -m tii_reproduction.reproduce_table2_four_robot --episodes 16
```

### 3. Zero-Shot Scaling to Dense $4\times4$–$7\times7$ Square Formations (Paper Table III & Fig. 7)

Deploys the four-robot frozen policy zero-shot onto $N \in \{16, 25, 36, 49\}$ square formations among $19$–$59$ uniformly random solid pillars across all 3 seeds:

```bash
# Full 3-seed Table III evaluation + trajectory export
python -m tii_reproduction.reproduce_table3_scaleup

# Render 1x4 vector trajectory figure (Fig. 7) from the exported trajectories
python generate_paper_scale_fig.py

# Fast smoke test on N=16 (8 episodes)
python -m tii_reproduction.reproduce_table3_scaleup --sizes 16 --episodes 8
```

### 4. Held-Out Validation Learning Curves (Paper Fig. 5) & Theoretical Invariants

```bash
# Plot 3-seed held-out validation curves directly from pretrained/*/metrics.jsonl
python -m tii_reproduction.plot_learning_curves

# Verify initial MST feasibility, interior zero-bias, C^1 boundary continuity, and O(1) graph scaling
python verify_theory_and_env.py
```

### 5. Differential-Drive Physical Robot Closed-Loop Simulation & Arena Layout (Section V-B & Fig. 9)

Simulates 4 nonholonomic differential-drive robots (50 Hz continuous physical collision & LoS verification + 10 Hz policy with look-ahead feedback linearization) inside the `3.94 m × 3.26 m` motion-capture arena on both the **5-barrel narrow-slit morphing** and **S-shaped overlapping double-baffle relay** tasks. Supports arbitrary robot collision radius (`S = r_real / 0.05`) and speed scaling without retraining:

```bash
# Default lab setup: r = 0.15 m (Ø30 cm chassis), slow speed <= 0.20 m/s, omega <= 1.80 rad/s
python -m tii_reproduction.simulate_hardware_closedloop

# Customize physical collision radius and wheel speed cap for your chassis:
python -m tii_reproduction.simulate_hardware_closedloop --robot-radius 0.15 --max-wheel-speed 0.18
```
Pre-verified arena blueprints, obstacle/start/goal coordinate tables, and closed-loop CSV trajectories for both `r = 0.10 m` and `r = 0.15 m` (slow-speed) are archived in `tii_reproduction/reference_results/hardware_r010m/` and `tii_reproduction/reference_results/hardware_r015m_slow/`.

### 6. 3-D ROS/Gazebo Full-Stack Comparison (Section V-A4, Table IV & Fig. 8)

`ros_gazebo_benchmark/` contains the ROS Noetic / Gazebo Pioneer 3-AT closed-loop benchmark node (`gazebo_bench_controller.py`), the zero-GPU `< 0.5 ms` CPU JAX inference worker (`los_dgppo_jax_worker.py`, automatically loading `pretrained/los_dgppo_n4_s0`), task definitions (`tasks_tii_aligned.yaml`), and reference metrics (`tii_reproduction/reference_results/table4_ros_gazebo_summary.json`).

---

## Training From Scratch (Optional)

```bash
# Train LoS-DGPPO (3 seeds: --seed 0, 1, 2; ~2.7 h per seed on an RTX 5080 GPU)
python train.py --scenario RandomClutter --variant los_dgppo -n 4 --n-env 128 --updates 3000 --seed 0

# Train baselines: vanilla_dgppo | gnn_ppo_penalty
python train.py --scenario RandomClutter --variant vanilla_dgppo -n 4 --n-env 128 --updates 3000 --seed 0
python train.py --scenario RandomClutter --variant gnn_ppo_penalty -n 4 --n-env 128 --updates 3000 --seed 0

# Train ablations: w_o_los_dgcbf | w_o_role_cutoff | w_o_occlusion_head | w_o_los_cost
python train.py --scenario RandomClutter --variant w_o_los_dgcbf -n 4 --n-env 128 --updates 3000 --seed 0
python train.py --scenario RandomClutter --variant w_o_role_cutoff -n 4 --n-env 128 --updates 3000 --seed 0
```

---

## Repository Structure

```text
los-dgppo/
├── los_dgppo/
│   ├── graph.py                                   # Bounded 30-token local star graph
│   ├── env/
│   │   ├── geometry.py                            # Pure-JAX 2-D raycasting, segment clearance & bounded-degree MST
│   │   └── los_lidar_env.py                       # Double-integrator LiDAR-LoS dynamics, 4-head barriers & buffer cost
│   ├── nn/
│   │   ├── gnn.py                                 # Role-differentiated C^1 cosine-gated Graph Transformer
│   │   ├── policy.py                              # Bounded-std Tanh-Gaussian decentralized actor
│   │   └── critic.py                              # 4-head DGCBF critic & translation-invariant CTDE cost critic
│   └── algo/
│       ├── los_dgppo.py                           # Dual-rollout constrained PPO + MARL baselines
│       ├── dec_cbf_qp.py                          # Analytical decentralized LoS-CBF-QP filter
│       └── baselines.py                           # Episode metrics & rollout utilities
├── pretrained/                                    # All 10 trained checkpoints (3 seeds + baselines + ablations) & logs
├── tii_reproduction/                              # One-command reproduction scripts & reference CSV/JSON/NPZ results
│   ├── reproduce_table2_four_robot.py             # Table II 4-robot paired benchmarks & ablations
│   ├── reproduce_table3_scaleup.py                # Table III N=16..49 dense square zero-shot scale-up
│   ├── plot_learning_curves.py                    # Fig. 5 3-seed held-out validation curves
│   ├── simulate_hardware_closedloop.py            # Physical diff-drive closed-loop simulator (any radius & speed)
│   └── reference_results/                         # Pre-computed paper tables, trajectories & hardware layouts
├── ros_gazebo_benchmark/                          # 3-D ROS/Gazebo Pioneer 3-AT benchmark & CPU JAX worker
├── scenario_study/                                # Paired map generators & fixed-tree evaluation helpers
├── train.py                                       # CLI training entry point
├── evaluate.py                                    # General checkpoint / LoS-CBF-QP evaluation CLI
├── manual_tester.py                               # Interactive browser-based 2-D simulator
└── verify_theory_and_env.py                       # Automated theoretical invariant verification
```

---

## License

Released under the [MIT License](LICENSE).
