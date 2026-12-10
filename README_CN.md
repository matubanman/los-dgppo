# LOS-DGPPO：基于离散图控制屏障函数的视线连通保持多机器人安全最优控制

**[English](README.md) | [简体中文](README_CN.md)**

本仓库是论文 **《Line-of-Sight Connectivity-Preserving Multi-Robot Safe Optimal Control via Discrete Graph Control Barrier Functions》** 的官方纯 JAX/Flax 开源实现。

| 训练前 vs 训练后 (`RandomClutter`) | 零样本泛化测试（18 个密集旋转矩形） | 零样本集群规模扩展 (`N = 4 -> 16`) |
| :---: | :---: | :---: |
| ![Random Clutter](assets/random_clutter_before_vs_after.gif) | ![Dense Scattered](assets/dense_scattered_demo.gif) | ![Scale-Up N=16](assets/scaleup_n16_zeroshot.gif) |

---

## 1. 与论文公式的逐项对应关系

| 论文模块 / 公式 | 代码实现位置 | 说明 |
|---|---|---|
| 双积分器裁剪动力学与单步位移界 $\bar{d}$（式 2–5） | `los_dgppo/env/los_lidar_env.py::step` | $\Delta t = 0.03\text{ s}, r = 0.05\text{ m}, v_{\max}=0.5\text{ m/s}, a_{\max}=10\text{ m/s}^2$；外边界对 LiDAR 可见 |
| 初始无碰撞 LoS 连通采样 + 有界度欧氏 MST $T_\star$（Lemma 1） | `los_dgppo/env/geometry.py::bounded_degree_euclidean_mst` | 每回合初自动构建有界度欧氏最小生成树（$\Delta(T_\star) \le 3$） |
| 4 头无量纲纯局部观测约束 $h_i^{(1:4)}(o_{i,k})$（式 18–23, Prop. 1） | `los_dgppo/env/los_lidar_env.py::_sensor_quantities` | $h^{(1)}$ 避障、$h^{(2)}$ 车距、$h^{(3)}$ 树边距离、$h^{(4)}$ 激光点云到线段闭式投影遮挡裕量 |
| 内部零偏置协同 LoS 裕量代价 $l_{\text{task}} + l_{\text{LoS}}$（式 25–27, Remark 1） | `los_dgppo/env/los_lidar_env.py::compute_stage_cost_and_constraints` | 舒适区 $\|p_j-p_i\|\le R_{\text{des}}$ 且 $\bar{c}_{ij}^{\text{LoS}}\ge r_{\text{buf}}$ 内代价与梯度严格为 0 |
| 双准则 LiDAR 选点 + 10 维遮挡边 $e_{ij,k}^{\text{aug}}$ + 失联哨兵（式 34） | `los_dgppo/env/los_lidar_env.py::build_obs_graph` | $K_{\text{ego}}=8$ 最近点 $\cup$ 每条树边 $K_{\text{seg}}=2$ 最近遮挡点；含 $\lambda_{ij,k}^\star$ 与正交遮挡向量 $n_{ij,k}^{\text{occ}}$ |
| 角色区分 $C^1$ 余弦注意力门控 $w_{ij}$（式 35–36, Prop. 3, Thm. 2） | `los_dgppo/nn/gnn.py::RoleGatedTransformerLayer` | 树边 $w_{ij}\equiv 1$，非树邻居平滑衰减至 0，进出 $R_s$ 零拓扑跳变；单车固定 30 节点 $\mathcal{O}(1)$ 推理 |
| 双 Rollout 约束策略优化（Algorithm 1, 式 37–42） | `los_dgppo/algo/los_dgppo.py` | 随机轨迹训练中心化 $V_\phi^l$，确定性轨迹独立训练 4 头 $V_\psi^{h^{(1:4)}}$，解耦伪优势投影 + 余弦学习率衰减 |

---

## 2. 环境安装与 30 秒快速体验（内置预训练模型）

```bash
git clone https://github.com/matubanman/los-dgppo.git
cd los-dgppo

python -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -e .
```

仓库已在 `pretrained/los_dgppo_n4_s0/` 内置了训练好的通用策略权重，无需等待训练即可直接体验：

### A. 启动浏览器可视化交互手动测试器

```bash
python manual_tester.py --port 8765
```
在浏览器访问 `http://127.0.0.1:8765`：
1. **零重编译手绘地图**：鼠标直接画旋转矩形墙体、画圆柱障碍、拖拽移动障碍、滚轮旋转矩形角度、点击删除障碍。
2. **动态拖拽起终点与生成树**：支持在仿真运行途中实时拖动五角星目标点连续导航，或手动点击两车修改指定视线树 $T_\star$。
3. **同图切换控制器对比**：一键回到起点，在同一张地图上切换 `LOS-DGPPO`、`Reactive LoS-CBF-QP` 与 `Nominal PD` 直观对比拐角中继与死锁行为。
4. **键盘接管（WASD / 方向键）**：手动驾驶任意一台机器人，观察队友如何自动走位充当视线中继以维持不断连。
5. **实时 4 头屏障监控与 GIF 导出**：实时显示选中机器人的 32 线激光雷达及 $h^{(1:4)}$、$V_\psi^{h^{(1:4)}}$ 数值条，一键导出 `.gif`。

### B. 预训练模型零样本评测与理论不变量检验

```bash
# 1. 验证论文 4 项理论不变量（初始可行性、内部零偏置、边界连续性、规模泛化）
python verify_theory_and_env.py

# 2. 四大基准场景盲测（均使用同一份 N=4 RandomClutter 预训练权重零样本评测）
python evaluate.py --run pretrained/los_dgppo_n4_s0 --scenario RandomClutter --episodes 256
python evaluate.py --run pretrained/los_dgppo_n4_s0 --scenario NarrowDoorway --episodes 256
python evaluate.py --run pretrained/los_dgppo_n4_s0 --scenario LCorridor --episodes 256

# 3. Zero-Shot Scale-Up：零样本扩展至 N = 16, 32, 64, 128 并统计单车推理耗时
for N in 16 32 64 128; do
  python evaluate.py --run pretrained/los_dgppo_n4_s0 --scenario ScaleUp -n $N --episodes 32 --batch-size 8 --measure-latency
done
```

---

## 3. 从头训练与一键复现论文全部表格

### 单项训练命令

```bash
# 主方法 LOS-DGPPO
python train.py --scenario RandomClutter --variant los_dgppo -n 4 --n-env 128 --updates 3000 --seed 0

# Table I 对比基线：vanilla_dgppo | gnn_ppo_penalty | mappo_lagrangian
python train.py --scenario RandomClutter --variant vanilla_dgppo -n 4 --n-env 128 --updates 3000 --seed 0
python evaluate.py --reactive-cbf-qp --scenario LCorridor -n 4 --episodes 256

# Table II 四项消融：w_o_los_dgcbf | w_o_los_cost | w_o_occlusion_head | w_o_role_cutoff
python train.py --scenario RandomClutter --variant w_o_los_dgcbf -n 4 --n-env 128 --updates 3000 --seed 0
python train.py --scenario RandomClutter --variant w_o_los_cost -n 4 --n-env 128 --updates 3000 --seed 0
python train.py --scenario RandomClutter --variant w_o_occlusion_head -n 4 --n-env 128 --updates 3000 --seed 0
python train.py --scenario RandomClutter --variant w_o_role_cutoff -n 4 --n-env 128 --updates 3000 --seed 0
```

### 一键批量复现并自动导出 IEEE LaTeX 表格

```bash
# 预览实验计划与预计 GPU 耗时
python run_paper_experiments.py --suite all --seeds 0,1,2,3,4 --dry-run

# 一键跑齐 Table I 对比实验（seed 0）
nohup python run_paper_experiments.py --suite table1 --seeds 0 > logs/run_table1_s0.out 2>&1 &

# 一键跑齐 5 随机种子完整 Table I + Table II + ScaleUp 实验
nohup python run_paper_experiments.py --suite all --seeds 0,1,2,3,4 > logs/run_all_5seeds.out 2>&1 &

# 实时查看总进度与导出的 Markdown / LaTeX 表格
tail -f logs/batch/master_progress.log
cat results/paper_tables/paper_tables_summary.md
```

---

## 开源许可

本项目采用 [MIT License](LICENSE) 开源许可。
