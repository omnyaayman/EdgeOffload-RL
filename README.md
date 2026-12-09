<div align="center">

<img src="assets/header.svg" alt="EdgeOffload-RL — Animated Multi-Agent Task Offloading Header" width="100%" />

<br />

<img src="https://readme-typing-svg.demolab.com?font=JetBrains+Mono&weight=600&size=20&duration=2600&pause=900&color=22D3EE&center=true&vCenter=true&width=820&lines=Intelligent+Task+Offloading;Multi-Agent+Reinforcement+Learning;Deep+Q-Network+(DQN)+vs.+Tabular+Q-Learning;Edge+Computing+Optimization" alt="Animated Typing Subtitle" />

<h3>Intelligent Task Offloading in Edge Computing Using Multi-Agent Reinforcement Learning</h3>
<p><em>A Multi-Agent Reinforcement Learning Approach for Intelligent Edge Computing</em></p>

[![Python](https://img.shields.io/badge/Python-3.10%2B-0F172A?style=for-the-badge&logo=python&logoColor=38BDF8)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-1E293B?style=for-the-badge&logo=pytorch&logoColor=A855F7)](https://pytorch.org/)
[![NumPy](https://img.shields.io/badge/NumPy-1.24%2B-0F172A?style=for-the-badge&logo=numpy&logoColor=22D3EE)](https://numpy.org/)
[![Reinforcement Learning](https://img.shields.io/badge/RL-Q--Learning%20%7C%20DQN-2563EB?style=for-the-badge)](https://github.com/omnyaayman/EdgeOffload-RL)
[![Machine Learning](https://img.shields.io/badge/MARL-5%20Independent%20Agents-7C3AED?style=for-the-badge)](https://github.com/omnyaayman/EdgeOffload-RL)
[![GitHub](https://img.shields.io/badge/GitHub-EdgeOffload--RL-06B6D4?style=for-the-badge&logo=github&logoColor=white)](https://github.com/omnyaayman/EdgeOffload-RL)

<p>
  <a href="#project-overview">Overview</a> •
  <a href="#problem--objectives">Objectives</a> •
  <a href="#system-architecture">Architecture</a> •
  <a href="#algorithms">Algorithms</a> •
  <a href="#evaluation-results">Results</a> •
  <a href="#project-structure">Structure</a> •
  <a href="#installation--usage">Usage</a> •
  <a href="#team-members--responsibilities">Team</a>
</p>

</div>

---

## Project Overview

**EdgeOffload-RL** simulates a multi-device Edge Computing ecosystem where **five task-generating IoT/mobile devices** independently decide where to execute each incoming computational task:

| Action ID | Target | Execution Path | Trade-Off |
|:---:|---|---|---|
| `0` | **Local Device** | On-device CPU | Zero transmission delay, drains device battery, limited CPU |
| `1` | **Edge Server** | Shared nearby Edge node | Fast CPU & low WAN latency, subject to multi-device contention |
| `2` | **Cloud Server** | Remote Cloud data center | High compute capacity, incurs uplink + extra Cloud WAN latency |

Each decision is driven by a **9-dimensional continuous observation** (task size, CPU cycles, deadline, battery level, local CPU frequency, Edge server load, Edge network latency, uplink bandwidth, and Cloud extra latency). The project implements a **Multi-Agent Reinforcement Learning (MARL)** architecture—one independent agent per device sharing one environment—and systematically compares **Tabular Q-Learning** with **Deep Q-Network (DQN)**.

---

## Problem & Objectives

### Problem Statement
Edge devices operate under tight energy budgets, limited local processing speeds, and strict task deadlines. Executing every task locally risks deadline violations and battery depletion, while uncoordinated offloading to a shared Edge server causes CPU contention and latency spikes.

### Why Intelligent Task Offloading Matters
Fixed heuristics cannot adapt simultaneously to varying task sizes, deadlines, and shared Edge congestion. Reinforcement Learning enables devices to learn latency-, energy-, and deadline-aware offloading policies directly from environmental feedback.

### Role of Multi-Agent Reinforcement Learning
Each device is modeled as an independent `Agent` paired with a `Policy` inside `MultiAgentSystem`. Agents observe only their local state and act decentralized, while `EdgeComputingEnvironment` models shared Edge CPU contention and computes per-device rewards.

### Core Objectives
- Build a reproducible 5-device Edge/Cloud simulation (`environment/`).
- Coordinate independent agents around a shared environment (`agents/`).
- Implement and train a discretized Tabular Q-Learning baseline (`Q_learning/`).
- Implement, train, and test a PyTorch DQN operating on continuous 9D states (`dqn.py`, `dqn_training.py`, `dqn_tests.py`).
- Benchmark Q-Learning and DQN under identical greedy evaluation episodes (`evaluation.py`).
- Provide a clean model interface for Explainable AI (SHAP & LIME).

---

## System Architecture

```mermaid
flowchart LR
    D["5 Devices (9D Continuous State)"] --> MAS["MultiAgentSystem"]
    MAS --> QL["Q-Learning Policies (Tabular)"]
    MAS --> DQN["DQN Policies (PyTorch MLP)"]
    QL --> ENV["EdgeComputingEnvironment"]
    DQN --> ENV
    ENV -->|"Action 0"| L["Local CPU"]
    ENV -->|"Action 1"| E["Shared Edge Server"]
    ENV -->|"Action 2"| C["Cloud Server"]
    L --> FB["Rewards, Latency, Energy, Deadlines, Edge Load"]
    E --> FB
    C --> FB
    FB --> EVAL["Common Evaluation (evaluation.py)"]
```

<details>
<summary><strong>Click to view the Shared 9D Observation Features & Reward Contract</strong></summary>

1. `task_size_mb` — Task input data size (MB)
2. `cpu_cycles_giga` — Required CPU workload (Giga-cycles)
3. `deadline_ms` — Maximum tolerable completion latency (ms)
4. `battery_fraction` — Remaining battery fraction `[0, 1]`
5. `local_cpu_ghz` — Local device CPU frequency (GHz)
6. `edge_load_fraction` — Current shared Edge server utilization `[0, 1]`
7. `edge_network_latency_ms` — Network latency to Edge server (ms)
8. `uplink_bandwidth_mbps` — Wireless uplink bandwidth (Mbps)
9. `cloud_extra_latency_ms` — Additional WAN latency to Cloud server (ms)

- **Episode Length:** `100` steps per episode across `5` devices.
- **Reward:** Weighted penalty over normalized latency (`0.40`), normalized energy (`0.20`), deadline violation (`1.00`), and Edge load (`0.10`), computed exclusively by `EdgeComputingEnvironment`.

</details>

---

## Algorithms

| Aspect | Tabular Q-Learning | Deep Q-Network (DQN) |
|---|---|---|
| **State Handling** | Domain-informed `StateDiscretizer` (`300` reachable states under `DEFAULT_CONFIG`) | Direct continuous 9D input with `feature_scales` normalization |
| **Value Estimator** | Sparse `dict[DiscreteState, np.ndarray]` | PyTorch MLP: `9 -> 128 (ReLU) -> 128 (ReLU) -> 3` |
| **Update Mechanism** | Per-step tabular Bellman update (`250,000` updates/agent) | `ReplayBuffer` (`10,000`), `batch_size=64`, Target Network (`sync=100`), Smooth L1 (`49,988` updates/agent) |
| **Exploration** | $\varepsilon$-greedy (`1.0 -> 0.05`, decay `0.998`) | $\varepsilon$-greedy (`1.0 -> 0.05`, decay `0.998`) |
| **Multi-Agent Design** | 5 independent `QLearningAgent` instances | 5 independent `DQNPolicy` instances via `Agent` & `MultiAgentSystem` |

### Q-Learning
Implemented in `Q_learning/algorithms/q_learning.py`, Tabular Q-Learning maps continuous observations into discrete bin tuples. Under `DEFAULT_CONFIG`, five static or single-bin features collapse cleanly, reducing `109,350` theoretical states to `300` reachable states visited across `2,500` episodes (`lr=0.05`, `gamma=0.95`).

### Deep Q-Network (DQN)
Implemented in `dqn.py` and trained via `dqn_training.py`:
- **Neural Network (`DQNNetwork`):** Scales 9D features element-wise inside `forward()`, passes through two `128`-unit `ReLU` hidden layers (Kaiming initialization), and outputs `[Q(Local), Q(Edge), Q(Cloud)]` (Xavier initialization).
- **Experience Replay (`ReplayBuffer`):** Ring-buffer storage of `(state, action, reward, next_state, done)` transitions for decorrelated mini-batch sampling.
- **Target Network:** Separate target network updated every `100` training steps; terminal transitions (`done=True`) use `Target = Reward` without bootstrapping.
- **Optimization:** Adam (`lr=0.001`), Smooth L1 loss, gradient clipping (`max_norm=10.0`), `gamma=0.95`, `train_every_n_steps=5`.

---

## Evaluation Results

Both trained models (`Q_learning/models/q_tables.pkl` and `models/dqn_agents.pt`) were evaluated using `evaluation.py` over **100 identical greedy episodes** (`explore=False`, seeds `10000`–`10099`) under `DEFAULT_CONFIG`:

| Metric | Q-Learning | DQN |
|---|---:|---:|
| **Average Reward (5 devices)** | `47.3581` | `43.9716` |
| **Average Latency** | `559.95 ms` | `620.42 ms` |
| **Average Energy** | `1.3920 J` | `1.3928 J` |
| **Deadline Violation Rate** | `45.91%` | `45.95%` |
| **Edge Utilization** | `21.44%` | `24.41%` |

*Baseline reference (`Q_learning/results/evaluation_summary.json`, same 100 seeds): Uniform Random policy achieved `-169.47` reward, `969.79 ms` latency, and `72.74%` deadline violation rate.*

### Performance Visualizations

<p align="center">
  <img src="performance_comparison.png" alt="Q-Learning vs. DQN Performance Comparison" width="92%" />
</p>

<p align="center">
  <img src="results/dqn_learning_curve.png" alt="Multi-Agent DQN Training Progression" width="92%" />
</p>

### Objective Findings
- Both algorithms vastly outperform random offloading and achieve nearly identical energy (`1.3920 J` vs. `1.3928 J`) and deadline violation rates (`45.91%` vs. `45.95%`).
- Under `DEFAULT_CONFIG`, **Q-Learning achieved higher reward (`47.3581` vs. `43.9716`) and lower latency (`559.95 ms` vs. `620.42 ms`)**, aided by its compact 300-state discretization and `250,000` direct tabular updates per agent (vs. `49,988` mini-batch updates per DQN agent).
- **DQN achieved higher Edge utilization (`24.41%` vs. `21.44%`)**, offloading `25.16%` of tasks to the Edge server (vs. `8.47%` for Q-Learning) while operating directly on continuous 9D states.

---

## Project Structure

```text
EdgeOffload-RL/
├── assets/                       # Custom animated SVG header for repository documentation
├── environment/                  # Shared Edge Computing simulator, config, and unit tests
├── agents/                       # Policy, Agent, Transition, and MultiAgentSystem
├── Q_learning/                   # Tabular Q-Learning implementation, training, tests, and results
├── models/                       # Trained DQN checkpoint (dqn_agents.pt) & training config
├── results/                      # DQN training CSV, learning curve, and comparison summary JSON
├── documentation/                # Technical documentation for environment, agents, and DQN
├── Person4_DQN_Evaluation/       # Organized Person 4 deliverables, artifacts, and Person 5 guide
├── dqn.py                        # DQN architecture, ReplayBuffer, DQNPolicy, checkpoint I/O
├── dqn_training.py               # Reproducible 5-agent DQN training pipeline
├── dqn_tests.py                  # 11 unit and integration tests for DQN
├── evaluation.py                 # Common greedy evaluation (Q-Learning vs. DQN)
├── comparison_results.csv        # Episode-level comparison metrics (100 episodes x 2 algorithms)
├── performance_comparison.png    # Side-by-side Q-Learning vs. DQN bar charts
├── evaluation_report.md          # Detailed academic evaluation report
├── requirements.txt              # Python dependencies
└── README.md                     # Project overview and documentation
```

---

## Installation & Usage

### 1. Clone & Install
```bash
git clone https://github.com/omnyaayman/EdgeOffload-RL.git
cd EdgeOffload-RL
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 2. Run Tests
```bash
# Environment, Multi-Agent, and DQN tests (51 tests)
python -m unittest dqn_tests environment/environment_tests.py agents/agent_tests.py -v
```

```powershell
# Q-Learning tests (13 tests - Windows PowerShell)
$env:PYTHONPATH=".;Q_learning"; python Q_learning/tests/q_learning_tests.py
```
*(Linux/macOS: `PYTHONPATH=.:Q_learning python Q_learning/tests/q_learning_tests.py`)*

### 3. Train & Evaluate
```powershell
# Train Q-Learning (Windows PowerShell)
$env:PYTHONPATH=".;Q_learning"; python Q_learning/training/q_learning_training.py
```
```bash
# Train DQN (2,500 episodes)
python -u dqn_training.py --episodes 2500 --log-interval 250

# Evaluate Q-Learning vs. DQN (100 greedy episodes)
python evaluation.py
```

---

## Team Members & Responsibilities

| # | Team Member | Responsibility |
|---:|---|---|
| 1 | **Mazen Araby Abdullah Fahim** | Environment & Simulation |
| 2 | **Mohamed Medhat Saer** | Multi-Agent System |
| 3 | **Ahmed Essam Rashed Abdel-Aal** | Q-Learning & Training |
| 4 | **Omnya Ayman Roshdy Mohamed** | DQN & Performance Evaluation |
| 5 | **Yasmin Ramadan Abdelwahed** | Explainable AI (XAI) — SHAP & LIME |

---

## Final Notes

- **Project Scope:** Academic simulation-based Multi-Agent Reinforcement Learning framework for intelligent task offloading across Local, Edge, and Cloud resources.
- **Technologies Used:** Python, PyTorch, NumPy, Pandas, Matplotlib, and `unittest`.
- **Acknowledgments:** Thank you to every member of the **EdgeOffload-RL** team for their collaborative contributions across simulation, multi-agent coordination, tabular Q-Learning, deep reinforcement learning, and explainable AI.
