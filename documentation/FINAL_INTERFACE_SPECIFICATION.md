# Final Interface Specification (Phase 3)

This document records the shared interfaces used by the validated Phase 3 integration. It is based on the implemented code and fresh execution evidence (2026-12-19).

## 1. Environment interface

**Source:** `environment/environment.py`, `environment/config.py`

### Reset

```python
observations, info = env.reset(seed: int | None = None)
```

- Returns `observations: dict[int, dict[str, float]]` keyed by device id `0..num_devices-1`.
- Each observation contains the 9 features in `OBSERVATION_FEATURES` order:
  1. `task_size_mb`
  2. `cpu_cycles_giga`
  3. `deadline_ms`
  4. `battery_fraction`
  5. `local_cpu_ghz`
  6. `edge_load_fraction`
  7. `edge_network_latency_ms`
  8. `uplink_bandwidth_mbps`
  9. `cloud_extra_latency_ms`
- `info` contains reset metadata (including seed/config context).

### Step

```python
observations, rewards, terminated, truncated, info = env.step(actions: dict[int, int])
```

- `actions` must contain one valid action per device.
- Action encoding (`OffloadAction`): `0=LOCAL`, `1=EDGE`, `2=CLOUD`.
- Returns per-device `observations` (next state) and per-device `rewards`.
- `terminated` is `False` in the current episodic fixed-horizon setup; `truncated` becomes `True` at `max_steps_per_episode`.
- `info["per_device"][device_id]` includes measured outcome fields used by evaluation/XAI: `action`, `latency_ms`, `energy_j`, `deadline_met`, `deadline_violation`, `reward`, and `edge_load_fraction` (post-step actual utilization).
- `info["metrics"]` includes episode/step aggregates: `average_latency_ms`, `total_energy_j`, `average_energy_j`, `deadline_violation_rate`, `edge_utilization`, `edge_tasks_count`.

### Shared-resource semantics

- Edge and Cloud CPU capacity are shared across devices selecting the same target in the same step (contention modeled).
- `edge_load_fraction` exposed in observations is the load state available at decision time (pre-step). The realized post-step utilization is reported in step `info`/next observation; this is a one-step lag relative to current-step contention.
- Default config (`SimulationConfig`): 5 devices, 100 steps/episode, seed 42.

## 2. Agent / policy interface

**Source:** `agents/agent.py`, `agents/multi_agent_system.py`

### Policy protocol

Policies implement:

```python
select_action(state, explore: bool = True) -> int
update(transition: Transition) -> Any
```

- `state` is a NumPy-compatible 9D vector / observation representation (DQN validates shape `(9,)`).
- `Transition` fields: `state`, `action`, `reward`, `next_state`, `done`.

### Agent

```python
action = agent.act(observation)
transition = agent.receive_feedback(reward, next_observation, done)
```

- `Agent.act` stores last state/action for learning.
- `Agent.receive_feedback` builds a `Transition` and calls `policy.update(...)` when exploring/learning.

### MultiAgentSystem

```python
actions = system.select_actions(observations)
system.distribute_feedback(rewards, next_observations, done)
log = system.run_episode(env, seed=...)
```

- Collects one action per agent, steps env once per tick, distributes per-agent rewards/next observations.
- Validated with heterogeneous policies (Q-Learning + DQN) in the same episode.

## 3. Q-Learning interface

**Source:** `Q_learning/algorithms/q_learning.py`, `Q_learning/algorithms/env_compat.py`

- `QLearningAgent.select_action(observation, explore=True)` discretizes observation via `ObservationDiscretizer` and applies epsilon-greedy Q-table policy.
- `QLearningAgent.update(state, action, reward, next_state, done)` performs tabular Q update.
- Checkpoint load: `load_agents(path)` returns per-device Q-learning agents (pickle).
- Integration adapter used by hybrid/demo: `agents.hybrid_multi_agent_test.QLearningAdapter` maps vector/state to observation dict using `OBSERVATION_FEATURES` and delegates to `QLearningAgent`.

## 4. DQN interface

**Source:** `Person4_DQN_Evaluation/dqn.py`

- `DQNPolicy.select_action(state, explore=True)` returns action in `{0,1,2}`.
- `DQNPolicy.update(transition)` stores transition in replay buffer and performs training step when configured.
- `get_q_values(state)` returns `[Q(Local), Q(Edge), Q(Cloud)]` (used by XAI).
- Checkpoint save/load: `save_dqn_checkpoint(...)`, `load_dqn_checkpoint(...)`.
- Validated checkpoint: `Person4_DQN_Evaluation/models/dqn_agents.pt` (5 agents).

## 5. XAI interface / data contract

**Source:** `XAI/xai_examples.py`, `XAI/xai_shap.py`, `XAI/xai_lime.py`

- Decision dataset (`XAI/xai_decisions.csv`) contains per-decision observation features, selected action, Q-values, and measured outcome (`latency_ms`, `energy_j`, `deadline_met`, `deadline_violation`, `actual_edge_load`, `reward`).
- SHAP explains DQN agent 0 Q-values over real collected decisions; outputs `shap_importance.csv` and `shap_explanation.png`.
- LIME explains one selected real decision (largest margin among agent 0 decisions); outputs `lime_contributions.csv`, `lime_selected_decision.json`, and `lime_explanation.png`.

## 6. Integration contracts validated

- Hybrid execution: 3 Q-Learning + 2 DQN agents in one `MultiAgentSystem` over one `EdgeComputingEnvironment` episode (100 steps, 500 device-step rows).
- Evaluation: same environment/config, same seeds (`10000..10099`), same metrics, greedy policies.
- Demo/XAI: consume real checkpoints and real environment outcomes.
