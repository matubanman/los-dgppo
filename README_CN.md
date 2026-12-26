# LoS-DGPPO：面向视线连通约束多机器人去中心化导航的局部图策略学习

**[English](README.md) | [简体中文](README_CN.md)**

本仓库是论文 **《Learning Local Graph Policies for Decentralized Multi-Robot Navigation With Line-of-Sight Connectivity Constraints》** 的官方开源实现，**内置了论文全部 10 组训练好的策略检查点（含主方法 3 个随机种子、全部对比基线与消融模型）及训练验证曲线日志**，并提供了**跨设备零重训一键复现套件**。

LoS-DGPPO 仅凭机载 **32 线二维激光雷达** 与每步 **16 字节一跳邻居相对状态**（无需共享可见多边形，也无需在线估计全图拉普拉斯代数连通度），即可在避障、机间避碰的同时，全程 100% 保持预设指定生成树上的全部成对视距（LoS）链路不断开、不受遮挡。

| 训练前 vs 训练后 (`RandomClutter`) | 零样本混合障碍泛化 | 零样本密集方阵扩展 (`N = 16`) | 差速实物场地闭环 (`r = 0.15 m`, `v ≤ 0.20 m/s`) |
| :---: | :---: | :---: | :---: |
| ![Random Clutter](assets/random_clutter_before_vs_after.gif) | ![Dense Scattered](assets/dense_scattered_demo.gif) | ![Scale-Up N=16](assets/scaleup_n16_zeroshot.gif) | ![Hardware Closed-Loop](assets/hardware_r015m_slow_demo.gif) |

---

## 1. 在任意新设备上克隆即用（无需重新训练）

仓库已在 `pretrained/` 目录（总计约 14 MB）打包了所有训练好的权重，并在 `tii_reproduction/reference_results/` 归档了论文全部表格及实物实验参考数据：

```bash
git clone https://github.com/matubanman/los-dgppo.git
cd los-dgppo

python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -e .
```

> **GPU 加速说明（可选）**：若需跑大规模批量评测或从头训练，可按本机 CUDA 版本安装 GPU 版 JAX（例如 `pip install -U "jax[cuda12]"`）。交互测试器、实物差速闭环仿真、学习曲线绘制与小批量复现评测在纯 **CPU** 设备上同样可直接运行。

---

## 2. 内置预训练权重清单（`pretrained/`）

| 权重目录 | 对应论文模块 | 包含文件 |
| :--- | :--- | :--- |
| `pretrained/los_dgppo_n4_s0` | **LoS-DGPPO（种子 0，Gazebo 与实物部署主权重）** | `checkpoints/best`, `3000`, `metrics.jsonl` |
| `pretrained/los_dgppo_n4_s1` | **LoS-DGPPO（种子 1）** | `checkpoints/best`, `3000`, `metrics.jsonl` |
| `pretrained/los_dgppo_n4_s2` | **LoS-DGPPO（种子 2）** | `checkpoints/best`, `3000`, `metrics.jsonl` |
| `pretrained/vanilla_dgppo_n4_s0` | **DGPPO** 基线（仅含避碰屏障） | `checkpoints/2800`, `best`, `metrics.jsonl` |
| `pretrained/gnn_ppo_penalty_n4_s0` | **MAPPO** 软惩罚基线 | `checkpoints/best`, `metrics.jsonl` |
| `pretrained/mappo_lagrangian_n4_s0` | 拉格朗日受限强化学习基线 | `checkpoints/best`, `metrics.jsonl` |
| `pretrained/w_o_los_dgcbf_n4_s0` | 消融：**无视距屏障（$h_i^{(3)}, h_i^{(4)}$）** | `checkpoints/best`, `metrics.jsonl` |
| `pretrained/w_o_role_cutoff_n4_s0` | 消融：**无角色感知图** | `checkpoints/best`, `metrics.jsonl` |
| `pretrained/w_o_occlusion_head_n4_s0` | 消融：**无遮挡屏障头 $h_i^{(4)}$** | `checkpoints/best`, `metrics.jsonl` |
| `pretrained/w_o_los_cost_n4_s0` | 消融：**无前瞻视距缓冲代价 $l_{\mathrm{LoS}}$** | `checkpoints/best`, `metrics.jsonl` |

---

## 3. 论文与实物实验一键复现命令

### A. 浏览器可视化交互手动测试器
```bash
python manual_tester.py --port 8765
```
浏览器打开 `http://127.0.0.1:8765`：支持鼠标手绘/拖拽/旋转墙体与圆柱、飞行途中实时拖动目标点、手动修改指定视距树、同图对比 **LoS-DGPPO / LoS-CBF-QP / Nominal PD**、键盘 `WASD` 接管单车观察队友自动拐角中继，以及一键导出 `.gif`。

### B. 复现四机三场景严格保链基准与消融（论文 Table II）
在 *Dense clutter*（密集圆柱）、*Mixed obstacles*（混合障碍物）、*Six-turn aisle*（连续六弯通道）三个场景各 256 个配对回合上，按严格全时指定树边保持（$\mathcal{E}_{\mathcal{T}} \subseteq \mathcal{E}(x_k)$）评测全部基线、消融与 3 个随机种子：
```bash
# 完整 256 回合配对复现（输出与 tii_reproduction/reference_results/ 对齐）
python -m tii_reproduction.reproduce_table2_four_robot

# 在笔记本 CPU 上快速跑 16 回合冒烟验证
python -m tii_reproduction.reproduce_table2_four_robot --episodes 16
```

### C. 复现 $4\times4$–$7\times7$ 密集立柱方阵零样本扩展（论文 Table III & Fig. 7）
```bash
# 完整复现 N = 16, 25, 36, 49（19–59 根随机立柱）3 种子统计与轨迹归档
python -m tii_reproduction.reproduce_table3_scaleup

# 根据归档轨迹渲染 1x4 规模扩展矢量图（论文 Fig. 7）
python generate_paper_scale_fig.py

# 快速验证 N = 16（8 回合）
python -m tii_reproduction.reproduce_table3_scaleup --sizes 16 --episodes 8
```

### D. 复现 3 种子验证集收敛曲线（论文 Fig. 5）与理论不变量检验
```bash
python -m tii_reproduction.plot_learning_curves
python verify_theory_and_env.py
```

### E. 四机差速实物场地闭环仿真与自定义车径/车速测试（论文 Section V-B & Fig. 9）
在 `3.94 m × 3.26 m` 光学动捕场地中运行 50 Hz 连续物理差速非完整运动学闭环（五桶窄缝变阵穿行 + S 型双隔板走廊盲角中继）。通过空间缩放 `S = r_real / 0.05` 与速度系数 `k_v`，**无需重新训练**即可适配不同底盘碰撞半径与期望车速：
```bash
# 默认实车稳妥配置：碰撞半径 r = 0.15 m（车径 30 cm），合线速度 <= 0.20 m/s，角速度 <= 1.80 rad/s
python -m tii_reproduction.simulate_hardware_closedloop

# 自定义您实测的车体碰撞半径与最大轮速：
python -m tii_reproduction.simulate_hardware_closedloop --robot-radius 0.15 --max-wheel-speed 0.18
```
`r = 0.10 m` 与 `r = 0.15 m`（慢速平稳版）的场地平面布置图、障碍物与起终点精确坐标 CSV、差速闭环轨迹 CSV 已完整内置于 `tii_reproduction/reference_results/hardware_r010m/` 与 `tii_reproduction/reference_results/hardware_r015m_slow/`。

### F. 三维 ROS/Gazebo 与 Realm 全栈系统对比（论文 Table IV & Fig. 8）
`ros_gazebo_benchmark/` 包含 ROS Noetic + Gazebo 四台 Pioneer 3-AT 闭环对比控制器（`gazebo_bench_controller.py`）、纯 CPU 亚毫秒级 JAX 推理子进程（`los_dgppo_jax_worker.py`，默认自动加载 `pretrained/los_dgppo_n4_s0`）及任务配置（`tasks_tii_aligned.yaml`）。

---

## 4. 从头重新训练命令（可选）

```bash
# 主方法 LoS-DGPPO（可设 --seed 0, 1, 2；单种子在 RTX 5080 上约 2.7 小时）
python train.py --scenario RandomClutter --variant los_dgppo -n 4 --n-env 128 --updates 3000 --seed 0

# 学习类对比基线：vanilla_dgppo | gnn_ppo_penalty
python train.py --scenario RandomClutter --variant vanilla_dgppo -n 4 --n-env 128 --updates 3000 --seed 0
python train.py --scenario RandomClutter --variant gnn_ppo_penalty -n 4 --n-env 128 --updates 3000 --seed 0

# 消融变体：w_o_los_dgcbf | w_o_role_cutoff | w_o_occlusion_head | w_o_los_cost
python train.py --scenario RandomClutter --variant w_o_los_dgcbf -n 4 --n-env 128 --updates 3000 --seed 0
python train.py --scenario RandomClutter --variant w_o_role_cutoff -n 4 --n-env 128 --updates 3000 --seed 0
```
