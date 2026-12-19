# EdgeOffload-RL
### Intelligent Task Offloading in Edge Computing Using Multi-Agent Reinforcement Learning

Five device agents decide, for every task they generate, whether to run it **Locally**, on a shared **Edge** server or in the **Cloud**. The project implements and compares multi-agent **Q-Learning** and multi-agent **DQN** in a shared simulation, evaluates them with three methods, and explains the DQN decisions with **SHAP** and **LIME**.

| Action | Meaning |
|---:|---|
| 0 | LOCAL - execute on the device |
| 1 | EDGE - offload to the shared nearby Edge server |
| 2 | CLOUD - offload to the remote Cloud server |

Each agent observes 9 features: task size, CPU demand, deadline, battery, local CPU speed, Edge load, network latency, uplink bandwidth, Cloud extra latency.

## 1. Quick start

Requires Python 3.10+ (tested with 3.12).

```bash
python -m venv .venv
# Windows:      .venv\Scripts\activate
# Linux/macOS:  source .venv/bin/activate
pip install -r requirements.txt<div align="center">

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

![Q-Learning vs. DQN Performance Comparison](Person4_DQN_Evaluation/performance_comparison.png)

![Multi-Agent DQN Training Progression](Person4_DQN_Evaluation/results/dqn_learning_curve.png)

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
| 1 | **Yasmin Ramadan Abdelwahed** | Environment & Simulation |
| 2 | **Mohamed Medhat Saer** | Multi-Agent System |
| 3 | **Ahmed Essam Rashed Abdel-Aal** | Q-Learning & Training |
| 4 | **Omnya Ayman Roshdy Mohamed** | DQN & Performance Evaluation |
| 5 | **Mazen Araby Abdullah Fahim** | Explainable AI (XAI) — SHAP & LIME |

---

## Final Notes

- **Project Scope:** Academic simulation-based Multi-Agent Reinforcement Learning framework for intelligent task offloading across Local, Edge, and Cloud resources.
- **Technologies Used:** Python, PyTorch, NumPy, Pandas, Matplotlib, and `unittest`.
- **Acknowledgments:** Thank you to every member of the **EdgeOffload-RL** team for their collaborative contributions across simulation, multi-agent coordination, tabular Q-Learning, deep reinforcement learning, and explainable AI.


py main.py                 # full validation, evaluation, integration, demo and XAI pipeline
py main.py --quick         # quicker check: skips DQN unit tests and uses at most 10 eval episodes
py main.py --train         # retrains Q-Learning and DQN first (time-consuming)
py demo.py                 # short task -> decision -> outcome demo
```

`main.py` sets the `PYTHONPATH` itself and runs, in order: unit tests, evaluation (Q-Learning vs DQN vs baselines with significance tests), agent-interaction scenarios, the hybrid 3xQ-Learning + 2xDQN integration test, the end-to-end demo, and the XAI pipeline (decision collection, SHAP, LIME, report). It stops at the first failure. Add `--quick` to skip the DQN unit-test module and cap evaluation at 10 episodes; this is a smoke test, not the full final evaluation.

If you want to run a single stage manually, set the path first (PowerShell: `$env:PYTHONPATH = ".;Person4_DQN_Evaluation;Q_learning"`, bash: `export PYTHONPATH=".:Person4_DQN_Evaluation:Q_learning"`).

## 2. Project structure

```text
main.py                      one-command pipeline
demo.py                      end-to-end demo (writes results/end_to_end_demo.md)
environment/                 simulation (config.py, environment.py, environment_tests.py)
agents/                      Agent, MultiAgentSystem, interaction scenarios, hybrid integration test
Q_learning/                  tabular Q-Learning (algorithms/, training/, tests/, models/, results/)
Person4_DQN_Evaluation/      DQN (dqn.py, dqn_training.py), evaluation.py, evaluation_report.md, models/, results/
XAI/                         SHAP and LIME on DQN decisions (+ xai_results.md, figures)
documentation/               environment and multi-agent documentation
results/                     interaction results, hybrid CSV, end-to-end demo
VALIDATION_REPORT.md         validation of the environment and of the integrated system
```

## 3. System overview

- **Environment** (`environment/`): `reset(seed)` returns one observation per device; `step({device: action})` returns `(observations, rewards, terminated, truncated, info)`, where `info["per_device"]` holds latency, energy, deadline outcome and reward per device and `info["metrics"]` holds average latency, total/average energy, deadline-violation rate and Edge utilization. Edge and Cloud capacity are shared by all devices choosing them in the same step, so the agents interact through contention. Details and formulas: `documentation/environment_documentation.md`.
- **Multi-agent system** (`agents/`): one independent agent per device, each with its own policy; `MultiAgentSystem` collects one action per agent, steps the environment once and hands each agent its own reward and next observation. The hybrid test runs three Q-Learning agents and two DQN agents in the same environment.
- **Q-Learning** (`Q_learning/`): tabular, discretized state, epsilon-greedy, one table per agent.
- **DQN** (`Person4_DQN_Evaluation/`): two hidden layers of 128 units, replay buffer, target network, one network per agent.
- **XAI** (`XAI/`): SHAP (KernelExplainer, global feature importance per Q-value) and LIME (local explanation of one real decision, including the outcome that decision produced).

## 4. Environment calibration (Phase 3)

The Phase 2 environment was recalibrated because it was almost unlearnable: only about 55% of tasks could meet their deadline under any action, Edge/Cloud were nearly never the best choice, and the battery lost about 1% per episode. Final changes: uplink 20 -> 80 Mbps, deadlines 100-1000 -> 150-1200 ms, battery 15000 -> 200 J, energy budget 500 -> 3 J, and the energy penalty is scaled up when the battery is low. Now about 86% of tasks are feasible and each of Local, Edge and Cloud is the fastest feasible choice for 20-35% of tasks (enforced by a unit test). See `documentation/environment_documentation.md`, section 11.

## 5. Results

100 evaluation episodes, 100 steps, 5 devices, seeds 10000-10099 (disjoint from the training seeds 42-2541), greedy policies. Full report: `Person4_DQN_Evaluation/evaluation_report.md`.

| Policy | Avg reward (5 devices) | Latency (ms) | Energy (J) | Deadline violations |
|---|---:|---:|---:|---:|
| Random | 168.90 | 415.8 | 0.821 | 25.5% |
| All-Local | 9.06 | 549.0 | 1.647 | 38.2% |
| All-Edge | 176.81 | 422.6 | 0.413 | 26.2% |
| All-Cloud | 218.54 | 380.2 | 0.413 | 22.0% |
| Greedy-Latency (rule) | 260.04 | 322.8 | 0.461 | 16.6% |
| **Q-Learning** | 263.52 | 330.9 | 0.467 | 16.1% |
| **DQN** | 260.49 | 335.3 | 0.441 | 16.0% |

| Q-Learning vs DQN | Q-Learning | DQN |
|---|---:|---:|
| Edge utilization | 22.60% | 28.76% |
| Share Local / Edge / Cloud | 17.9% / 22.3% / 59.8% | 16.9% / 60.0% / 23.1% |

**Interpretation.**
- Both learned systems clearly beat Random and every fixed policy and match the rule-based Greedy-Latency heuristic. The violation rate (about 16%) is close to the environment's floor (about 14% of tasks cannot meet their deadline with any action).
- Q-Learning obtains a slightly higher reward than DQN: difference -3.03 for DQN (about 1.2%), paired t-test p = 1.0e-12, Wilcoxon p = 1.3e-10, Cohen's d = -0.82. The difference is statistically reliable but small in practice. DQN uses less device energy; deadline violations do not differ significantly.
- The algorithms learned different strategies: Q-Learning prefers the Cloud (no contention), DQN prefers the Edge (lower latency while uncongested).
- Caveats: one training run per algorithm, a simplified simulator, and independent learners without communication.

## 6. Explainable AI

`XAI/xai_results.md` (generated from the actual outputs) contains the decision statistics, the SHAP ranking of features for Q(Local), Q(Edge), Q(Cloud) and a LIME explanation of one real decision together with its measured outcome. Figures: `XAI/shap_explanation.png`, `XAI/lime_explanation.png`. All explanations are computed on decisions that the trained DQN agent 0 actually took in 10 simulated episodes (`XAI/xai_decisions.csv`). SHAP values give magnitudes, not directions; LIME explains one decision locally and does not describe the whole policy. `battery_fraction` ranks high in the SHAP results although it varies little within an episode, so it may act partly as a proxy for the progress of the episode.

## 7. Requirement-to-evidence map

| Requirement | Where |
|---|---|
| Local / Edge / Cloud decisions in the environment | `environment/`, `results/end_to_end_demo.md` |
| Multi-agent system with demonstrated interaction | `agents/`, `results/agent_interaction_results.md`, `results/hybrid_multi_agent_results.csv` |
| Working Q-Learning and DQN | `Q_learning/`, `Person4_DQN_Evaluation/`, trained checkpoints in `models/` |
| Fair comparison | `Person4_DQN_Evaluation/evaluation_report.md`, `comparison_results.csv`, `results/comparison_summary.json` |
| At least two evaluation methods | metrics, baselines and paired significance tests (`evaluation.py`) |
| Two XAI methods on real decisions | `XAI/` (SHAP and LIME) |
| End-to-end evidence | `demo.py`, `results/end_to_end_demo.md`, `VALIDATION_REPORT.md` |
| Tests | `python -m unittest environment.environment_tests agents.agent_tests Q_learning.tests.q_learning_tests Person4_DQN_Evaluation.dqn_tests` |
