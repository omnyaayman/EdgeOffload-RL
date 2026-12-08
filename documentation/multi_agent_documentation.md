# Multi-Agent System Documentation

Owner: Person 2 (Mohamed Medhat Sakir)
Files: `agents/agent.py`, `agents/multi_agent_system.py`, `agents/agent_tests.py`, `agents/run_interaction_scenarios.py`
Results: `results/agent_interaction_results.md`

## 1. Purpose and scope

This component turns the shared environment into a multi-agent decision problem. Each of the five simulated devices is represented by one independent agent. Every step, each agent looks at its own task and chooses where to run it: LOCAL, EDGE, or CLOUD.

This component does **not** implement Q-Learning or DQN. Those belong to Person 3 and Person 4. The agent is built so their algorithms plug in without changing the agent or the coordinator.

## 2. Architecture

```text
                +------------------------------+
                |   EdgeComputingEnvironment   |  (Person 1)
                |  tasks, latency, energy,     |
                |  shared Edge CPU and load    |
                +---------------+--------------+
                    observations | ^ actions {device_id: action_id}
                    rewards      | |
                                 v |
                +---------------+--+-----------+
                |       MultiAgentSystem       |  (Person 2)
                |  collects actions, calls     |
                |  env.step(), hands feedback  |
                +--+-----+-----+-----+-----+---+
                   |     |     |     |     |
                Agent0 Agent1 Agent2 Agent3 Agent4
                   |     |     |     |     |
                Policy Policy Policy Policy Policy   (Person 3 / Person 4 / baselines)
```

Responsibilities are split in three layers:

| Layer | Owns | Does not do |
|---|---|---|
| Environment | Tasks, latency, energy, reward, shared Edge capacity and load | Decide actions |
| MultiAgentSystem | Gathering all actions, calling `env.step()`, distributing feedback | Compute Edge load or rewards |
| Agent + Policy | One device's observation handling and decision | Know about other agents or the Edge server internals |

## 3. Agent roles and responsibilities

There are five agents with IDs 0 to 4. Agent `i` represents device `i` of the environment. All agents have the same role, but each is independent:

- It receives only its own observation (its own task and the system state visible to its device).
- It chooses one action for its own task.
- It receives only its own reward and next observation.
- It does not read other agents' observations, actions, or rewards.

Agents interact indirectly through the shared Edge server. When several agents choose EDGE in the same step, the environment divides Edge CPU among them and raises Edge load, which affects every agent's latency and reward.

The system requires at least two agents (Phase 2 minimum). The default design target is five, matching the environment's default number of devices.

## 4. Shared contract used by the agents

The agents use the shared contract without redefining it.

**Observation (9 features, fixed order):** `task_size_mb`, `cpu_cycles_giga`, `deadline_ms`, `battery_fraction`, `local_cpu_ghz`, `edge_load_fraction`, `edge_network_latency_ms`, `uplink_bandwidth_mbps`, `cloud_extra_latency_ms`. The order is read from `OBSERVATION_FEATURES` in `environment/config.py`. `Agent.vectorize()` converts the environment's dictionary into a NumPy vector in exactly this order and raises `ValueError` if a feature is missing.

**Actions:** 0 = LOCAL, 1 = EDGE, 2 = CLOUD (`OffloadAction` in `environment/config.py`). The agent validates every action with `OffloadAction(...)` and raises `ValueError` for anything else.

**Reward:** computed only by the environment with the shared formula. Agents never compute rewards.

**Environment API:**

```python
observations, info = env.reset(seed=42)
observations, rewards, terminated, truncated, info = env.step(actions)   # actions = {device_id: action_id}
```

## 5. Components

### `Transition` (agent.py)
A record of one learning sample: `state`, `action`, `reward`, `next_state`, `done`. `state` and `next_state` are NumPy vectors in the shared feature order.

### `Policy` (agent.py)
The interface that every decision algorithm implements.

| Method | Meaning |
|---|---|
| `select_action(state, explore=True) -> int` | Return 0, 1, or 2 for the given state vector. Required. |
| `update(transition) -> None` | Learn from one transition. Optional; the default does nothing. |

Two simple policies are included for testing and as baselines:
- `RandomPolicy(seed)` picks a uniformly random action and is reproducible with a seed.
- `FixedActionPolicy(action)` always returns the same action.

### `Agent` (agent.py)
Represents one device.

| Method | Responsibility |
|---|---|
| `vectorize(observation)` | Convert the observation dictionary into a vector in the shared order. |
| `act(observation)` | Ask the policy for an action, validate it, and remember the state and action. |
| `receive_feedback(reward, next_observation, done)` | Pair the reward with the remembered state and action, build a `Transition`, pass it to `policy.update()`, and update counters. |
| `reset_episode()` | Clear per-episode bookkeeping. The policy keeps what it learned. |

### `MultiAgentSystem` (multi_agent_system.py)
Coordinates all agents around one environment.

| Method | Responsibility |
|---|---|
| `select_actions(observations)` | Ask each agent for its action using only its own observation. Returns `{agent_id: action}`. |
| `distribute_feedback(rewards, next_observations, done)` | Give each agent its own reward and next observation. |
| `step(env, observations)` | One full cycle: decide, call `env.step()`, give feedback. Returns a `StepResult`. |
| `run_episode(env, seed, max_steps)` | Play an episode until `terminated`, `truncated`, or `max_steps`. Returns an `EpisodeLog`. |

`StepResult` holds the actions, rewards, next observations, transitions, termination flags, the environment's `info`, and `edge_requests` (how many agents chose EDGE, for logging only). `EpisodeLog` keeps all steps and offers `cumulative_rewards()` and `summary()`, which averages the environment's own metrics.

## 6. Interaction flow and timing

One step works like this:

1. The system has one observation per agent (from `reset()` or the previous `step()`).
2. Each agent calls `act()` with its own observation and returns an action.
3. The system builds `{0: a0, 1: a1, 2: a2, 3: a3, 4: a4}` and calls `env.step(actions)`.
4. The environment executes all tasks simultaneously and returns rewards and the observation of the **next** task.
5. Each agent receives its reward and next observation through `receive_feedback()`.

**Timing rule.** The environment returns the reward for the task that was just executed, together with the observation of the next task. Each agent therefore remembers the state and action from `act()` and uses them when the reward arrives, so the transition is `(state_t, action_t, reward_t, state_t+1)`. This is tested in `agent_tests.py` and shown in Scenario 5 of the results file.

## 7. Shared Edge resource handling

There is one Edge server for all devices. The environment is the only component that computes Edge capacity sharing, Edge load, and the effect on latency. The multi-agent system and the agents never recompute them. The system only counts how many agents chose EDGE (`edge_requests`) so that interaction logs can show contention. The Edge load an agent sees in its next observation (`edge_load_fraction`) comes from the environment and is the same value for all agents.

## 8. Integration guide for Q-Learning and DQN

To connect an algorithm, implement `Policy` and pass it to an `Agent`. No change to `Agent` or `MultiAgentSystem` is needed.

What the policy receives:
- `state`: a NumPy float vector of length 9 in the shared feature order. Raw values are passed through. Discretization (Q-Learning) or normalization (DQN) belongs to the algorithm owner.
- `explore`: `True` during training, which an algorithm can set to `False` for evaluation.
- `update(transition)`: called once per agent per step with the full transition, including `done`.

Template (a minimal example that was run with the multi-agent system for one full episode; replace the body with the real algorithm):

```python
import numpy as np
from agents.agent import Agent, Policy, Transition
from agents.multi_agent_system import MultiAgentSystem
from environment.environment import EdgeComputingEnvironment


class ExamplePolicy(Policy):
    def __init__(self, seed=0, epsilon=0.1):
        self.rng = np.random.default_rng(seed)
        self.epsilon = epsilon
        self.values = np.zeros(3)
        self.counts = np.zeros(3)

    def select_action(self, state, explore=True):
        if explore and self.rng.random() < self.epsilon:
            return int(self.rng.integers(0, 3))
        return int(np.argmax(self.values))

    def update(self, transition: Transition):
        self.counts[transition.action] += 1
        self.values[transition.action] += (
            transition.reward - self.values[transition.action]
        ) / self.counts[transition.action]


system = MultiAgentSystem([Agent(i, ExamplePolicy(seed=i)) for i in range(5)])
log = system.run_episode(EdgeComputingEnvironment(), seed=42)
print(log.summary())
```

Open design choice for the algorithm owners: the five agents may each own a separate policy object (independent learners) or share one policy object (parameter sharing). Both work with this interface. This choice has not been agreed yet and should be decided with Person 3 and Person 4.

## 9. Testing

`agents/agent_tests.py` contains 25 unit tests:

| Area | What is checked |
|---|---|
| Agent | Feature order, missing features, valid and invalid actions, action-before-feedback errors, reward paired with the previous state, cumulative reward and reset, seeded reproducibility |
| System setup | At least two agents, contiguous unique IDs |
| Independent decisions | Each agent receives only its own observation, actions are combined correctly, missing observations raise errors |
| Shared Edge | More agents on EDGE raise Edge utilization and latency, and all agents see the same Edge load next step |
| Environment timing | Transitions match the environment's rewards and observations |
| Episodes | Episode length, `max_steps`, reproducibility with the same seed, different results with a different seed, summary metrics, cumulative rewards |

Run from the project root:

```powershell
python -m unittest agents.agent_tests -v
python -m agents.run_interaction_scenarios
```

The second command regenerates `results/agent_interaction_results.md` from real runs with seed 42.

## 10. Design decisions and reasons

| Decision | Reason |
|---|---|
| Agent separated from the learning algorithm through `Policy` | Q-Learning and DQN can be developed and tested independently and merged without touching the agent |
| The environment owns Edge sharing and reward | One shared definition for everyone, as required by the team contract |
| Actions are collected into one dictionary per step | Matches `env.step(actions)` exactly and keeps decisions simultaneous |
| The agent stores state and action until feedback arrives | Handles the reward-for-previous-task timing correctly |
| Errors raised on invalid input | Problems surface early instead of silently corrupting training |
| Seeds passed through `run_episode` and policies | Experiments are reproducible, as required |
| Scenario results generated by a script | Results come from real runs and cannot be mistyped |

## 11. Assumptions and limitations

- The agents rely on the shared contract (9 features, actions 0/1/2, shared reward and API) as defined in `environment/config.py` and the team README.
- Until Q-Learning and DQN are integrated, the agents use non-learning policies (fixed or seeded random). The baselines in the results file are for comparison, not learned behavior.
- Baseline results are single 100-step episodes with seed 42, not averages over many episodes.
- With the default environment configuration, the all-LOCAL baseline had the highest cumulative reward in the baseline runs, because transmission delay at the default uplink bandwidth is large. This depends on the environment's assumptions and should be considered by the team when tuning scenarios.
- Energy is device-side only, and Edge utilization is a model-based estimate. These come from the environment.
- `terminated` is always `False` in the environment, so episodes end by `truncated`.
- The system does not implement communication between agents. Coordination happens only through the shared Edge resource.
