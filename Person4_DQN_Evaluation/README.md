# Person 4 — DQN & Performance Evaluation

**Project:** Intelligent Task Offloading in Edge Computing Using Multi-Agent Reinforcement Learning  
**Role:** Person 4 — Deep Q-Network (DQN), Training, Testing & Q-Learning vs. DQN Evaluation  

---

## 1. Overview of Contribution

This folder contains the complete Person 4 deliverables:
- A PyTorch **Deep Q-Network (DQN)** implementation (`dqn.py`) integrated with the shared `Agent` and `MultiAgentSystem` interfaces.
- A reproducible **5-agent training pipeline** (`dqn_training.py`) and **11-test validation suite** (`dqn_tests.py`).
- A **common performance evaluation** (`evaluation.py`) comparing the trained Multi-Agent DQN against the existing Multi-Agent Tabular Q-Learning model over 100 identical greedy episodes.
- Saved checkpoints, training history, comparison tables, Matplotlib visualizations, technical documentation, and an academic evaluation report.

---

## 2. Folder Structure & File Descriptions

```text
Person4_DQN_Evaluation/
├── README.md
├── dqn.py                        # DQNConfig, DQNNetwork, ReplayBuffer, DQNPolicy, checkpoint I/O
├── dqn_training.py               # Reproducible 5-agent DQN training pipeline
├── dqn_tests.py                  # 11 unit and integration tests for DQN
├── evaluation.py                 # Common evaluation comparing Q-Learning vs. DQN
├── comparison_results.csv        # Episode-level evaluation metrics (100 episodes x 2 algorithms)
├── evaluation_report.md          # Full academic evaluation report & discussion
├── performance_comparison.png    # Side-by-side Q-Learning vs. DQN comparison charts
├── dqn_documentation.md          # Technical documentation of DQN design & math
├── models/
│   ├── dqn_agents.pt             # Trained 5-agent DQN PyTorch checkpoint
│   └── dqn_training_config.json  # Saved training hyperparameters & simulation config
└── results/
    ├── dqn_training_results.csv  # Per-episode DQN training rewards, losses, and metrics
    ├── dqn_learning_curve.png    # DQN episode reward, 50-ep MA, and loss curve
    └── comparison_summary.json   # Aggregated mean/std/min/max comparison statistics
```

---

## 3. Shared Project Dependencies (Not Duplicated)

Person 4 code integrates directly with the team's shared modules at the main repository root:
- `environment/config.py` & `environment/environment.py` (`EdgeComputingEnvironment`, `DEFAULT_CONFIG`, `OBSERVATION_FEATURES`, `OffloadAction`)
- `agents/agent.py` & `agents/multi_agent_system.py` (`Policy`, `Agent`, `Transition`, `MultiAgentSystem`)
- `Q_learning/algorithms/q_learning.py` & `Q_learning/models/q_tables.pkl` (used read-only by `evaluation.py`)

**Python dependencies** (listed in the root `requirements.txt`): `numpy>=1.24`, `torch>=2.0`, `matplotlib>=3.7`, `pandas>=2.0`.

---

## 4. State Features & Action Mapping

### Input State (9 Continuous Features in Exact Order)
1. `task_size_mb` — Task input data size (MB)
2. `cpu_cycles_giga` — Required CPU workload (Giga-cycles)
3. `deadline_ms` — Maximum tolerable completion latency (ms)
4. `battery_fraction` — Remaining device battery fraction `[0, 1]`
5. `local_cpu_ghz` — Local device CPU frequency (GHz)
6. `edge_load_fraction` — Current shared Edge server utilization `[0, 1]`
7. `edge_network_latency_ms` — Network latency to Edge server (ms)
8. `uplink_bandwidth_mbps` — Wireless uplink bandwidth (Mbps)
9. `cloud_extra_latency_ms` — Additional WAN latency to Cloud server (ms)

### Action Encoding (3 Discrete Actions)
| Action ID | Name | Destination |
|---|---|---|
| `0` | `LOCAL` | Execute on local device CPU |
| `1` | `EDGE` | Offload to shared Edge server |
| `2` | `CLOUD` | Offload to remote Cloud server |

---

## 5. DQN Architecture & Training Configuration

- **Network (`DQNNetwork`):** `Input (9)` → element-wise feature scaling buffer → `Linear(9, 128) + ReLU` → `Linear(128, 128) + ReLU` → `Linear(128, 3)` predicting `[Q(Local), Q(Edge), Q(Cloud)]`.
- **Target Network & Replay:** Each of the 5 independent agents has its own online network, target network (synced every `100` training updates), `ReplayBuffer` (`capacity=10000`, `batch_size=64`), Adam optimizer (`lr=0.001`), Smooth L1 loss, and gradient clipping (`max_norm=10.0`).
- **Training Schedule:** `2,500` episodes (`100` steps/episode), `gamma=0.95`, `train_every_n_steps=5` (`49,988` gradient updates per agent), `epsilon` decaying from `1.0` to `0.05` (`decay=0.998` per episode), `seed=42`.

---

## 6. How to Run (from the Main Project Root)

Run all commands from the main repository root (`EdgeOffload-RL-main/`), where `environment/`, `agents/`, and `Q_learning/` reside.

### Run DQN Unit & Integration Tests
```bash
# If running from the project root with Person4_DQN_Evaluation on PYTHONPATH:
PYTHONPATH=.;Person4_DQN_Evaluation python -m unittest Person4_DQN_Evaluation/dqn_tests.py -v
```
*(In PowerShell: `$env:PYTHONPATH=".;Person4_DQN_Evaluation"; python -m unittest Person4_DQN_Evaluation/dqn_tests.py -v`)*

### Train Multi-Agent DQN
```bash
PYTHONPATH=.;Person4_DQN_Evaluation python Person4_DQN_Evaluation/dqn_training.py --episodes 2500 --log-interval 250
```

### Run Q-Learning vs. DQN Evaluation
```bash
PYTHONPATH=.;Person4_DQN_Evaluation python Person4_DQN_Evaluation/evaluation.py \
  --q-checkpoint Q_learning/models/q_tables.pkl \
  --dqn-checkpoint Person4_DQN_Evaluation/models/dqn_agents.pt
```

### Where Results Are Saved
When executed from the project root, `dqn_training.py` writes checkpoints and curves to `models/` and `results/`, and `evaluation.py` writes `comparison_results.csv`, `performance_comparison.png`, and `results/comparison_summary.json`. Pre-generated copies of all artifacts are preserved inside `Person4_DQN_Evaluation/`.

---

## 7. Guide for Person 5 (SHAP / LIME Explainability)

Person 5 can load the trained 5-agent DQN checkpoint directly and query Q-values or greedy actions for any 9-feature observation vector (or batch of vectors) without retraining:

```python
import numpy as np
import torch
from dqn import load_dqn_checkpoint

# 1. Load all 5 trained DQN policies (agent IDs 0..4)
policies = load_dqn_checkpoint("Person4_DQN_Evaluation/models/dqn_agents.pt", device="cpu")
policy = policies[0]  # Select device 0 (or loop over 0..4)
policy.online_network.eval()

# 2. Single-sample Q-values for a 9-feature vector (in OBSERVATION_FEATURES order)
state = np.array([1.5, 0.8, 500.0, 0.95, 2.0, 0.25, 10.0, 20.0, 40.0], dtype=np.float32)
q_values = policy.get_q_values(state)           # shape: (3,) -> [Q(LOCAL), Q(EDGE), Q(CLOUD)]
action = policy.select_action(state, explore=False)  # int in {0, 1, 2}

# 3. Batch prediction wrapper compatible with SHAP (KernelExplainer / DeepExplainer) & LIME
def predict_q_values(X: np.ndarray) -> np.ndarray:
    """Map (N, 9) NumPy array -> (N, 3) Q-values [Q(LOCAL), Q(EDGE), Q(CLOUD)]."""
    with torch.no_grad():
        tensor = torch.as_tensor(X, dtype=torch.float32, device=policy.device)
        return policy.online_network(tensor).cpu().numpy()
```

Note that `DQNNetwork.forward()` applies the saved `feature_scales` buffer automatically, so `predict_q_values(X)` accepts raw unscaled environment features in `OBSERVATION_FEATURES` order.
