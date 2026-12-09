# Performance Evaluation Report: Multi-Agent Q-Learning vs. Deep Q-Network (DQN)

**Project:** Intelligent Task Offloading in Edge Computing Using Multi-Agent Reinforcement Learning  
**Component:** Person 4 — DQN & Performance Evaluation  
**Author:** Omnya Ayman  

---

## 1. Introduction

Edge Computing enables resource-constrained IoT and mobile devices to offload compute-intensive tasks to a nearby Edge server or a remote Cloud server. Each offloading decision involves a trade-off among execution latency, device energy consumption, task deadline satisfaction, and shared Edge server congestion.

This report documents the implementation, training, and empirical evaluation of a **Multi-Agent Deep Q-Network (DQN)** (`dqn.py`, `dqn_training.py`, `evaluation.py`) and compares it against the existing **Multi-Agent Tabular Q-Learning** baseline (`Q_learning/algorithms/q_learning.py`) inside the shared `EdgeComputingEnvironment`.

---

## 2. DQN Architecture

Implemented in `dqn.py` (`DQNNetwork`), each of the five device agents uses a feed-forward neural network mapping the 9-dimensional continuous observation vector to 3 action Q-values:

- **Input Layer (9 features):** `task_size_mb`, `cpu_cycles_giga`, `deadline_ms`, `battery_fraction`, `local_cpu_ghz`, `edge_load_fraction`, `edge_network_latency_ms`, `uplink_bandwidth_mbps`, `cloud_extra_latency_ms`.
- **Feature Scaling:** Element-wise division by domain-informed scale factors (`(5.0, 2.0, 1000.0, 1.0, 4.0, 1.0, 50.0, 50.0, 100.0)`) via a registered PyTorch buffer so features spanning different orders of magnitude (e.g., `deadline_ms` up to `1000.0` vs. `battery_fraction` in `[0, 1]`) contribute balanced gradients.
- **Hidden Layers:** Two fully connected layers of `128` neurons each with `ReLU` activations (`kaiming_uniform_` weight initialization, zero biases).
- **Output Layer (3 Q-values):** Linear layer (`xavier_uniform_` initialization) predicting `[Q(Local), Q(Edge), Q(Cloud)]`.
- **Device Support:** Automatic selection of CUDA GPU when available, with CPU execution fallback.

---

## 3. Experience Replay Explanation

Sequential transitions $(s_t, a_t, r_t, s_{t+1}, \text{done}_t)$ generated during an episode are temporally correlated. To break this correlation and improve sample efficiency, `ReplayBuffer` (`dqn.py`) stores up to `10,000` transitions in a fixed-capacity ring buffer and samples uniform random mini-batches of size `64` as PyTorch tensors. Sampling is blocked until at least `64` experiences have been collected.

---

## 4. Target Network Explanation

Computing Bellman targets from the same network being updated creates a moving-target instability. Each `DQNPolicy` maintains:
- An **Online Network** ($\theta$) updated by Adam gradient descent.
- A **Target Network** ($\theta^-$) initialized with identical weights, kept in evaluation mode, and synchronized to $\theta$ every `100` training updates.

For each mini-batch sample, the Bellman target is:
$$y = \begin{cases} r & \text{if } \text{done} = \text{True} \\ r + \gamma \max_{a'} Q_{\text{target}}(s', a'; \theta^-) & \text{if } \text{done} = \text{False} \end{cases}$$
with discount factor $\gamma = 0.95$, Smooth L1 (Huber) loss, and gradient norm clipping (`max_norm = 10.0`).

---

## 5. Epsilon-Greedy Strategy

During training, each independent agent selects a random valid action in $\{0, 1, 2\}$ with probability $\varepsilon$, and the greedy action $\arg\max_a Q_{\text{online}}(s, a; \theta)$ with probability $1 - \varepsilon$. Epsilon starts at `1.0`, decays multiplicatively by `0.998` after each episode, and floors at `0.05` (reaching `0.05` around episode 1497). During evaluation (`explore=False`), $\varepsilon$-exploration is disabled.

---

## 6. Training Configuration

From `models/dqn_training_config.json`:

| Parameter | Value |
|---|---|
| Number of Agents | 5 independent DQN agents (`0..4`) |
| Training Episodes | 2,500 (100 steps/episode) |
| Hidden Layers | `(128, 128)` with `ReLU` |
| Learning Rate | `0.001` (Adam) |
| Discount Factor ($\gamma$) | `0.95` |
| Loss Function | Smooth L1 (`smooth_l1`) |
| Gradient Clipping | `10.0` |
| Replay Buffer Capacity | `10,000` |
| Mini-Batch Size | `64` |
| Training Update Cadence | Every `5` steps (`train_every_n_steps = 5`) |
| Target Network Sync | Every `100` training updates |
| Epsilon Schedule | `1.0 -> 0.05` (decay `0.998` per episode) |
| Random Seed | `42` (agent seeds `42..46`) |

---

## 7. Evaluation Methodology

Both algorithms were evaluated using `evaluation.py` under strictly identical conditions:
- **Environment:** `EdgeComputingEnvironment(DEFAULT_CONFIG)` (5 devices, 100 steps/episode).
- **Checkpoints:** Existing `Q_learning/models/q_tables.pkl` (unmodified) and trained `models/dqn_agents.pt`.
- **Evaluation Episodes:** `100` episodes with fixed seeds `10000..10099`.
- **Exploration:** Disabled (`explore=False`, pure greedy policy).
- **Metrics:** Computed directly from `info["metrics"]`: Average Cumulative Reward (5 devices), Average Latency (ms), Average Energy (J), Deadline Violation Rate (%), and Edge Resource Utilization (%).

---

## 8. Q-Learning vs. DQN Results

Across 100 greedy evaluation episodes (`comparison_results.csv` and `results/comparison_summary.json`):

- **Average Cumulative Reward (5 devices):** Q-Learning achieved `47.3581` (std `17.27`), while DQN achieved `43.9716` (std `17.54`). Both substantially outperform the uniform random baseline (`-169.47` from `Q_learning/results/evaluation_summary.json`).
- **Average Latency:** Q-Learning averaged `559.95 ms` (std `17.67 ms`) compared to `620.42 ms` (std `20.59 ms`) for DQN.
- **Average Energy Consumption:** Virtually identical at `1.3920 J` (Q-Learning) vs. `1.3928 J` (DQN).
- **Deadline Violation Rate:** Virtually identical at `45.91%` (Q-Learning) vs. `45.95%` (DQN).
- **Edge Resource Utilization:** DQN utilized the Edge server more actively at `24.41%` vs. `21.44%` for Q-Learning.

---

## 9. Comparison Tables

### 9.1 Primary Evaluation Metrics (100 Episodes, Seeds 10000–10099)

| Metric | Q-Learning | DQN |
|---|---|---|
| Average Reward (5 devices) | 47.3581 | 43.9716 |
| Average Latency | 559.95 ms | 620.42 ms |
| Average Energy | 1.3920 J | 1.3928 J |
| Deadline Violation Rate | 45.91% | 45.95% |
| Edge Utilization | 21.44% | 24.41% |

### 9.2 Action Selection Distribution

| Action | Q-Learning | DQN |
|---|---|---|
| `LOCAL` (0) | 76.90% | 69.53% |
| `EDGE` (1) | 8.47% | 25.16% |
| `CLOUD` (2) | 14.63% | 5.31% |

---

## 10. Performance Graph Interpretation

- **DQN Training Curve (`results/dqn_learning_curve.png`):** Total episode reward rises from `-170.83` (raw Episode 1) to `-4.16` (50-episode moving average at Episode 750), turns positive (`+19.96` 50-episode MA) by Episode 1000, and stabilizes around `+37` to `+39.23` (50-episode MA at Episode 2500, with a raw Episode 2500 total reward of `+38.90`) from Episode 1500 through Episode 2500 as $\varepsilon$ reaches `0.05`. Smooth L1 loss remains bounded around `0.2401` (50-episode MA at Episode 2500; raw Episode 2500 mean loss `0.2459`) throughout training without divergence.
- **Performance Comparison (`performance_comparison.png`):** The bar charts confirm that Q-Learning and DQN achieve nearly identical energy consumption (`1.3920 J` vs. `1.3928 J`) and deadline violation rates (`45.91%` vs. `45.95%`), while Q-Learning achieves better average latency (`559.95 ms` vs. `620.42 ms`) and higher average cumulative reward (`47.3581` vs. `43.9716`). Conversely, DQN achieves higher Edge resource utilization (`24.41%` vs. `21.44%`), driven by offloading `25.16%` of tasks to the Edge server compared to `8.47%` for Q-Learning.

---

## 11. Discussion of Results

Under the tested `DEFAULT_CONFIG` setup, Tabular Q-Learning achieved higher average cumulative reward (`47.3581` vs. `43.9716`) and lower average latency (`559.95 ms` vs. `620.42 ms`), whereas DQN achieved higher Edge server utilization (`24.41%` vs. `21.44%`) and nearly identical energy consumption (`1.3928 J` vs. `1.3920 J`) and deadline violation rate (`45.95%` vs. `45.91%`). This outcome is **specific to `DEFAULT_CONFIG` and the tested training budget**, rather than a general conclusion about DQN versus Tabular Q-Learning:

1. **Compact Reachable State Space under `DEFAULT_CONFIG`:** Five of the nine observation features (`local_cpu_ghz`, `edge_network_latency_ms`, `uplink_bandwidth_mbps`, `cloud_extra_latency_ms`, and `battery_fraction` remaining above `0.60`) stay constant or within a single bin under `DEFAULT_CONFIG`. As a result, Q-Learning's domain-tuned `StateDiscretizer` collapses the reachable state space to only **300 discrete states** (out of `109,350` theoretical bins), all of which are visited repeatedly across 2,500 episodes.
2. **Unequal Update Budget & Function Approximation:** Because `train_every_n_steps = 5` and training begins only after `batch_size = 64` transitions are buffered, each DQN agent performed **`49,988`** mini-batch gradient updates (`total_training_steps` in `models/dqn_training_config.json`), compared to `250,000` direct per-step tabular updates per Q-Learning agent. On a small 300-state problem, exact tabular updates can converge with less estimation bias than a neural network trained with fewer updates.
3. **Multi-Agent Non-Stationarity & Edge Contention:** Because all five agents learn independently while sharing the Edge server, concurrent `EDGE` selections split Edge CPU capacity (`40.0 / edge_tasks_count`) and incur the `edge_load` reward penalty (`0.10`). DQN selected `EDGE` nearly 3x more often (`25.16%` vs. `8.47%`), explaining both its higher Edge utilization (`24.41%` vs. `21.44%`) and its higher average latency (`620.42 ms` vs. `559.95 ms`) when multiple devices contended for the Edge server.

---

## 12. Advantages and Limitations

### DQN Advantages (Architectural)
- Operates directly on continuous 9-dimensional states without manual bin-edge discretization.
- Avoids tabular state-space explosion when hardware, bandwidth, or battery parameters vary dynamically across episodes.

### DQN & Experiment Limitations
- **Static Environment Configuration:** Both algorithms were trained and evaluated only under `DEFAULT_CONFIG`; continuous-state generalization under varying device speeds, bandwidths, or low-battery regimes was not experimentally tested here.
- **Single Training Seed:** DQN was trained with a single seed (`seed = 42`), so variance across different training initializations was not measured.
- **Reduced Gradient Update Budget:** Using `train_every_n_steps = 5` (`49,988` updates per agent) reduced CPU training time but gave DQN roughly one-fifth as many parameter updates as Q-Learning's `250,000` step-level updates.
- **No Hyperparameter Sweep:** Default/initial hyperparameters (`lr = 0.001`, `hidden_dims = (128, 128)`, `target_update_freq = 100`) were used without an exhaustive grid search.
- **Independent-Agent Non-Stationarity:** Each agent treats other devices as part of the environment without centralized training or inter-agent communication, which can amplify contention on the shared Edge server.
- **Higher Per-Step Compute:** Neural forward/backward passes are more computationally expensive than $O(1)$ Q-table lookups.

---

## 13. Conclusion

Multi-Agent DQN was successfully implemented, unit-tested, trained for 2,500 episodes (`49,988` gradient updates per agent), and evaluated against Tabular Q-Learning under identical conditions (`100` episodes, seeds `10000`–`10099`, `explore=False`). During training, DQN improved total episode reward from `-170.83` (raw Episode 1) to `+38.90` (raw Episode 2500; `+39.23` 50-episode moving average), and achieved `+43.9716` in greedy evaluation—far above the `-169.47` random baseline—while matching Q-Learning on energy (`1.3928 J` vs. `1.3920 J`) and deadline violation rate (`45.95%` vs. `45.91%`). Under the tested `DEFAULT_CONFIG` setup, Q-Learning achieved better reward (`47.3581`) and lower latency (`559.95 ms` vs. `620.42 ms`), while DQN achieved higher Edge utilization (`24.41%` vs. `21.44%`).
