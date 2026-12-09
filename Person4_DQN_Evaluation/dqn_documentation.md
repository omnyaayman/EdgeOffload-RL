# Deep Q-Network (DQN) Technical Documentation

**Project:** Intelligent Task Offloading in Edge Computing Using Multi-Agent Reinforcement Learning  
**Component:** Person 4 — DQN & Performance Evaluation  
**Author:** Omnya Ayman  

---

## 1. Overview & Motivation

In `EdgeComputingEnvironment`, five independent devices observe a **9-dimensional continuous state** at every decision step and choose one of three execution targets:

- `0` — `LOCAL` (device CPU)
- `1` — `EDGE` (shared Edge server)
- `2` — `CLOUD` (remote Cloud server)

While Tabular Q-Learning (`Q_learning/algorithms/q_learning.py`) must discretize continuous features into finite bins—discarding fine-grained numerical differences within each bin—a **Deep Q-Network (DQN)** approximates the optimal action-value function $Q^*(s, a; \theta)$ directly from the continuous 9D observation vector using a neural network.

---

## 2. DQN Neural Network Architecture (`DQNNetwork`)

Implemented in `dqn.py` (`DQNNetwork`), the Q-network is a configurable multi-layer perceptron (MLP):

### 2.1 Network Input (9 Features)

The input layer accepts a 9-element `float32` tensor matching `environment.config.OBSERVATION_FEATURES` in exact order:

1. `task_size_mb` (scaled by `5.0`)
2. `cpu_cycles_giga` (scaled by `2.0`)
3. `deadline_ms` (scaled by `1000.0`)
4. `battery_fraction` (scaled by `1.0`)
5. `local_cpu_ghz` (scaled by `4.0`)
6. `edge_load_fraction` (scaled by `1.0`)
7. `edge_network_latency_ms` (scaled by `50.0`)
8. `uplink_bandwidth_mbps` (scaled by `50.0`)
9. `cloud_extra_latency_ms` (scaled by `100.0`)

**Design Decision — Input Feature Scaling:**  
Raw environment features span three orders of magnitude (`deadline_ms` $\in [100, 1000]$ vs. `cpu_cycles_giga` $\in [0.2, 2.0]$ and `battery_fraction` $\in [0, 1]$). Feeding unscaled inputs into a linear layer causes large-magnitude features to dominate initial gradients. `DQNNetwork` registers a non-trainable `feature_scales` buffer so inputs are normalized element-wise inside `forward()` while preserving the external 9D contract and checkpoint portability.

### 2.2 Hidden & Output Layers

- **Hidden Layer 1:** `Linear(9, 128)` + `ReLU` (Kaiming uniform initialization, zero bias)
- **Hidden Layer 2:** `Linear(128, 128)` + `ReLU` (Kaiming uniform initialization, zero bias)
- **Output Layer:** `Linear(128, 3)` (Xavier uniform initialization, zero bias)

The output vector represents predicted Q-values:
$$[Q(s, \text{LOCAL}),\; Q(s, \text{EDGE}),\; Q(s, \text{CLOUD})]$$

### 2.3 Device Support (CPU / GPU)

`resolve_torch_device("auto")` selects CUDA when available and falls back cleanly to CPU execution.

---

## 3. Experience Replay Buffer (`ReplayBuffer`)

Consecutive environment transitions $(s_t, a_t, r_t, s_{t+1}, \text{done}_t)$ are temporally correlated. Training directly on sequential samples violates the i.i.d. assumption of stochastic gradient descent and destabilizes Q-value estimates.

`ReplayBuffer` (`dqn.py`) addresses this by:
- Storing `agents.agent.Transition` tuples in a fixed-capacity FIFO `collections.deque(maxlen=10000)`.
- Preventing sampling (`can_sample(batch_size)` / raising `ValueError`) until at least `batch_size = 64` transitions are available.
- Uniformly sampling random mini-batches without replacement using a seeded `np.random.Generator` and converting them into PyTorch tensors `(states, actions, rewards, next_states, dones)` on the target device.

---

## 4. Target Network

Bootstrapping Q-targets from the same network being updated creates a moving-target feedback loop. Each `DQNPolicy` maintains two networks:

- **Online Network ($\theta$):** Updated via gradient descent at each training step.
- **Target Network ($\theta^-$):** Initialized with identical weights (`target_network.load_state_dict(online_network.state_dict())`), kept in `.eval()` mode, and synchronized periodically every `target_update_freq = 100` training updates.

---

## 5. Bellman Equation, Loss Function & Optimizer

### 5.1 Bellman Target

For each sampled transition $(s, a, r, s', \text{done})$:

$$y = \begin{cases} r & \text{if } \text{done} = \text{True} \\ r + \gamma \max_{a' \in \{0,1,2\}} Q_{\text{target}}(s', a'; \theta^-) & \text{if } \text{done} = \text{False} \end{cases}$$

Implemented in `DQNPolicy.compute_bellman_targets()` with `torch.no_grad()` and $\gamma = 0.95$.

### 5.2 Loss Function & Gradient Clipping

- **Loss:** Smooth L1 (Huber) Loss (`nn.SmoothL1Loss()`) between predicted $Q_{\text{online}}(s, a; \theta)$ and Bellman target $y$, configurable to MSE (`"mse"`). Smooth L1 provides quadratic behavior near zero error and linear robustness against occasional large TD errors.
- **Optimizer:** `torch.optim.Adam` with learning rate $\alpha = 0.001$.
- **Gradient Clipping:** `torch.nn.utils.clip_grad_norm_(online_network.parameters(), max_norm=10.0)` prevents exploding gradients during early exploration.

---

## 6. Epsilon-Greedy Exploration Strategy

In `DQNPolicy.select_action(state, explore=True)`:
- With probability $\varepsilon$, select a uniform random action in $\{0, 1, 2\}$.
- With probability $1 - \varepsilon$, select $\arg\max_a Q_{\text{online}}(s, a; \theta)$.
- During evaluation (`explore=False`), $\varepsilon$-randomness is disabled so decisions are purely greedy.

Epsilon decays multiplicatively after each episode:
$$\varepsilon_{k+1} = \max(\varepsilon_{\min},\; \varepsilon_k \cdot \text{decay})$$
with $\varepsilon_{\text{start}} = 1.0$, $\varepsilon_{\min} = 0.05$, and $\text{decay} = 0.998$.

---

## 7. Multi-Agent Integration

`DQNPolicy` subclasses `agents.agent.Policy` directly:
- Five independent `DQNPolicy` instances (IDs `0..4`, seeds `seed + device_id`) are wrapped in `agents.agent.Agent` and coordinated by `agents.multi_agent_system.MultiAgentSystem`.
- Each agent owns its own online network, target network, replay buffer, optimizer, and $\varepsilon$ schedule.
- Shared Edge server contention and utilization (`edge_load_fraction`) are computed exclusively by `EdgeComputingEnvironment.step(actions)`, preserving the single source of truth.

---

## 8. Training Loop (`dqn_training.py`)

For each episode $1 \dots 2500$:
1. `system.run_episode(env, seed=seed + episode - 1)` resets the environment and runs up to 100 steps.
2. On each step, `MultiAgentSystem` collects 5 actions, calls `env.step(actions)`, and delivers each agent's `Transition` to `DQNPolicy.update(transition)`.
3. Every `train_every_n_steps = 5` environment steps (once `len(replay_buffer) >= 64`), `train_step()` samples a batch of 64, computes Smooth L1 loss, updates the online network, and syncs the target network every 100 updates.
4. At episode end, each agent decays $\varepsilon$, and episode reward/loss/latency/energy/violation/utilization metrics are recorded.

---

## 9. Model Saving & Loading

`save_dqn_checkpoint()` and `load_dqn_checkpoint()` in `dqn.py` serialize all 5 agents' `online_state_dict`, `target_state_dict`, `optimizer_state_dict`, `DQNConfig`, `epsilon`, `env_steps`, and `training_steps` into `models/dqn_agents.pt` via `torch.save` / `torch.load`.

---

## 10. Evaluation Methodology (`evaluation.py`)

Both `MultiAgentQLearningCoordinator` (`Q_learning/models/q_tables.pkl`) and the trained `DQNPolicy` agents (`models/dqn_agents.pt`) are evaluated on:
- Identical `EdgeComputingEnvironment(DEFAULT_CONFIG)` (5 devices, 100 steps/episode).
- 100 evaluation episodes with fixed seeds `10000..10099`.
- Greedy action selection (`explore=False`) with no learning updates.
- Identical metric definitions from `info["metrics"]`: Average Cumulative Reward, Average Latency (ms), Average Energy (J), Deadline Violation Rate, and Edge Utilization.
