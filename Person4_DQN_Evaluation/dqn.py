"""Deep Q-Network (DQN) implementation for Multi-Agent Edge Task Offloading.

This module implements:
- ``DQNConfig``: Validated hyperparameter configuration.
- ``DQNNetwork``: Configurable PyTorch MLP predicting Q-values for (Local, Edge, Cloud).
- ``ReplayBuffer``: Fixed-capacity experience replay buffer with reproducible sampling.
- ``DQNPolicy``: ``agents.agent.Policy``-compatible DQN learner with target network,
  Bellman target computation, gradient clipping, epsilon-greedy exploration, and
  checkpoint serialization.
- Multi-agent helpers to build, save, and load 5 independent DQN agents integrated
  with ``agents.agent.Agent`` and ``agents.multi_agent_system.MultiAgentSystem``.
"""
from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn as nn

from agents.agent import Agent, Policy, Transition
from agents.multi_agent_system import MultiAgentSystem
from environment.config import (
    DEFAULT_NUM_DEVICES,
    NUM_ACTIONS,
    OBSERVATION_DIM,
    OffloadAction,
    RANDOM_SEED,
)

# Domain-informed scale factors matching the 9 features in OBSERVATION_FEATURES:
# (task_size_mb, cpu_cycles_giga, deadline_ms, battery_fraction, local_cpu_ghz,
#  edge_load_fraction, edge_network_latency_ms, uplink_bandwidth_mbps, cloud_extra_latency_ms)
DEFAULT_FEATURE_SCALES: tuple[float, ...] = (
    5.0,
    2.0,
    1000.0,
    1.0,
    4.0,
    1.0,
    50.0,
    50.0,
    100.0,
)


def resolve_torch_device(device: str = "auto") -> torch.device:
    """Resolve 'auto', 'cpu', or 'cuda' into a ``torch.device``."""
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def set_global_seeds(seed: int) -> None:
    """Set reproducible random seeds for NumPy and PyTorch."""
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@dataclass(frozen=True)
class DQNConfig:
    """Hyperparameters and architecture settings for a DQN agent."""

    state_dim: int = OBSERVATION_DIM
    action_dim: int = NUM_ACTIONS
    hidden_dims: tuple[int, ...] = (128, 128)
    learning_rate: float = 0.001
    gamma: float = 0.95
    epsilon_start: float = 1.0
    epsilon_min: float = 0.05
    epsilon_decay: float = 0.998
    buffer_capacity: int = 10000
    batch_size: int = 64
    target_update_freq: int = 100
    train_every_n_steps: int = 1
    max_grad_norm: float = 10.0
    loss_type: str = "smooth_l1"
    normalize_inputs: bool = True
    feature_scales: tuple[float, ...] = DEFAULT_FEATURE_SCALES
    device: str = "auto"

    def __post_init__(self) -> None:
        if self.state_dim < 1:
            raise ValueError(f"state_dim must be >= 1, got {self.state_dim}.")
        if self.action_dim < 1:
            raise ValueError(f"action_dim must be >= 1, got {self.action_dim}.")
        if len(self.hidden_dims) < 1 or any(h < 1 for h in self.hidden_dims):
            raise ValueError(f"hidden_dims must contain positive integers, got {self.hidden_dims}.")
        if not (0.0 < self.learning_rate <= 1.0):
            raise ValueError(f"learning_rate must be in (0, 1], got {self.learning_rate}.")
        if not (0.0 <= self.gamma <= 1.0):
            raise ValueError(f"gamma must be in [0, 1], got {self.gamma}.")
        if not (0.0 <= self.epsilon_min <= self.epsilon_start <= 1.0):
            raise ValueError(
                "Must satisfy 0 <= epsilon_min <= epsilon_start <= 1, "
                f"got min={self.epsilon_min}, start={self.epsilon_start}."
            )
        if not (0.0 < self.epsilon_decay <= 1.0):
            raise ValueError(f"epsilon_decay must be in (0, 1], got {self.epsilon_decay}.")
        if self.buffer_capacity < 1:
            raise ValueError(f"buffer_capacity must be >= 1, got {self.buffer_capacity}.")
        if self.batch_size < 1 or self.batch_size > self.buffer_capacity:
            raise ValueError(
                f"batch_size must be in [1, buffer_capacity], got {self.batch_size}."
            )
        if self.target_update_freq < 1:
            raise ValueError(f"target_update_freq must be >= 1, got {self.target_update_freq}.")
        if self.train_every_n_steps < 1:
            raise ValueError(f"train_every_n_steps must be >= 1, got {self.train_every_n_steps}.")
        if self.max_grad_norm <= 0.0:
            raise ValueError(f"max_grad_norm must be > 0, got {self.max_grad_norm}.")
        if self.loss_type not in {"mse", "smooth_l1"}:
            raise ValueError(f"loss_type must be 'mse' or 'smooth_l1', got {self.loss_type!r}.")
        if self.normalize_inputs:
            if len(self.feature_scales) != self.state_dim:
                raise ValueError(
                    f"feature_scales length ({len(self.feature_scales)}) must match "
                    f"state_dim ({self.state_dim})."
                )
            if any(s <= 0.0 or not math.isfinite(s) for s in self.feature_scales):
                raise ValueError("All feature_scales must be positive and finite.")

    def to_dict(self) -> dict[str, Any]:
        """Serialize configuration to a JSON-compatible dictionary."""
        data = asdict(self)
        data["hidden_dims"] = list(self.hidden_dims)
        data["feature_scales"] = list(self.feature_scales)
        return data

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> DQNConfig:
        """Reconstruct ``DQNConfig`` from a dictionary."""
        payload = dict(data)
        if "hidden_dims" in payload:
            payload["hidden_dims"] = tuple(int(x) for x in payload["hidden_dims"])
        if "feature_scales" in payload:
            payload["feature_scales"] = tuple(float(x) for x in payload["feature_scales"])
        return cls(**payload)


class DQNNetwork(nn.Module):
    """Feed-forward Q-network mapping 9D state vectors to 3 action Q-values.

    Architecture:
        Input (state_dim=9) -> [Optional scaling] ->
        [Linear -> ReLU] * len(hidden_dims) -> Linear (action_dim=3)
    """

    def __init__(
        self,
        state_dim: int = OBSERVATION_DIM,
        action_dim: int = NUM_ACTIONS,
        hidden_dims: Sequence[int] = (128, 128),
        normalize_inputs: bool = True,
        feature_scales: Sequence[float] = DEFAULT_FEATURE_SCALES,
    ) -> None:
        super().__init__()
        self.state_dim = int(state_dim)
        self.action_dim = int(action_dim)
        self.hidden_dims = tuple(int(h) for h in hidden_dims)
        self.normalize_inputs = bool(normalize_inputs)

        if self.normalize_inputs:
            scales = torch.tensor(feature_scales, dtype=torch.float32)
        else:
            scales = torch.ones(self.state_dim, dtype=torch.float32)
        self.register_buffer("feature_scales", scales)

        layers: list[nn.Module] = []
        in_features = self.state_dim
        for hidden_dim in self.hidden_dims:
            linear = nn.Linear(in_features, hidden_dim)
            nn.init.kaiming_uniform_(linear.weight, nonlinearity="relu")
            nn.init.zeros_(linear.bias)
            layers.append(linear)
            layers.append(nn.ReLU())
            in_features = hidden_dim

        output_layer = nn.Linear(in_features, self.action_dim)
        nn.init.xavier_uniform_(output_layer.weight)
        nn.init.zeros_(output_layer.bias)
        layers.append(output_layer)

        self.network = nn.Sequential(*layers)

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        """Compute Q-values [Q(Local), Q(Edge), Q(Cloud)] for a batch or single state."""
        if state.dim() == 1:
            state = state.unsqueeze(0)
        x = state / self.feature_scales
        return self.network(x)


class ReplayBuffer:
    """Fixed-capacity FIFO experience replay buffer for off-policy DQN learning."""

    def __init__(
        self,
        capacity: int = 10000,
        seed: int | None = RANDOM_SEED,
        state_dim: int = OBSERVATION_DIM,
    ) -> None:
        if capacity < 1:
            raise ValueError(f"ReplayBuffer capacity must be >= 1, got {capacity}.")
        if state_dim < 1:
            raise ValueError(f"state_dim must be >= 1, got {state_dim}.")
        self.capacity = int(capacity)
        self.state_dim = int(state_dim)
        self._states = np.empty((self.capacity, self.state_dim), dtype=np.float32)
        self._actions = np.empty(self.capacity, dtype=np.int64)
        self._rewards = np.empty(self.capacity, dtype=np.float32)
        self._next_states = np.empty((self.capacity, self.state_dim), dtype=np.float32)
        self._dones = np.empty(self.capacity, dtype=np.float32)
        self._ptr = 0
        self._size = 0
        self._rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return self._size

    def can_sample(self, batch_size: int) -> bool:
        """Return True when at least ``batch_size`` transitions are stored."""
        return batch_size >= 1 and self._size >= batch_size

    def push(self, transition: Transition) -> None:
        """Store a ``Transition`` in the replay buffer."""
        self.add(
            state=transition.state,
            action=transition.action,
            reward=transition.reward,
            next_state=transition.next_state,
            done=transition.done,
        )

    def add(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        next_state: np.ndarray,
        done: bool,
    ) -> None:
        """Convenience wrapper to construct and store a ``Transition``."""
        self._states[self._ptr] = np.asarray(state, dtype=np.float32)
        self._actions[self._ptr] = int(action)
        self._rewards[self._ptr] = float(reward)
        self._next_states[self._ptr] = np.asarray(next_state, dtype=np.float32)
        self._dones[self._ptr] = 1.0 if done else 0.0
        self._ptr = (self._ptr + 1) % self.capacity
        if self._size < self.capacity:
            self._size += 1

    def sample(
        self,
        batch_size: int,
        device: torch.device | str = "cpu",
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Randomly sample a mini-batch and convert it into PyTorch tensors."""
        if batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size}.")
        if self._size < batch_size:
            raise ValueError(
                f"Insufficient experiences in replay buffer: have {self._size}, "
                f"need {batch_size}."
            )
        indices = self._rng.integers(0, self._size, size=batch_size)
        target_device = resolve_torch_device(str(device)) if isinstance(device, str) else device
        states = torch.as_tensor(self._states[indices], dtype=torch.float32, device=target_device)
        actions = torch.as_tensor(self._actions[indices], dtype=torch.int64, device=target_device)
        rewards = torch.as_tensor(self._rewards[indices], dtype=torch.float32, device=target_device)
        next_states = torch.as_tensor(self._next_states[indices], dtype=torch.float32, device=target_device)
        dones = torch.as_tensor(self._dones[indices], dtype=torch.float32, device=target_device)
        return states, actions, rewards, next_states, dones


class DQNPolicy(Policy):
    """Independent Deep Q-Network policy implementing ``agents.agent.Policy``."""

    def __init__(
        self,
        agent_id: int = 0,
        config: DQNConfig | None = None,
        seed: int | None = RANDOM_SEED,
    ) -> None:
        self.agent_id = int(agent_id)
        self.config = config if config is not None else DQNConfig()
        self.seed = seed
        self.device = resolve_torch_device(self.config.device)
        self.rng = np.random.default_rng(seed)

        if seed is not None:
            torch.manual_seed(int(seed))

        self.online_network = DQNNetwork(
            state_dim=self.config.state_dim,
            action_dim=self.config.action_dim,
            hidden_dims=self.config.hidden_dims,
            normalize_inputs=self.config.normalize_inputs,
            feature_scales=self.config.feature_scales,
        ).to(self.device)

        self.target_network = DQNNetwork(
            state_dim=self.config.state_dim,
            action_dim=self.config.action_dim,
            hidden_dims=self.config.hidden_dims,
            normalize_inputs=self.config.normalize_inputs,
            feature_scales=self.config.feature_scales,
        ).to(self.device)
        self.target_network.load_state_dict(self.online_network.state_dict())
        self.target_network.eval()

        self.optimizer = torch.optim.Adam(
            self.online_network.parameters(),
            lr=self.config.learning_rate,
        )
        self.loss_fn: nn.Module = (
            nn.MSELoss() if self.config.loss_type == "mse" else nn.SmoothL1Loss()
        )
        self.replay_buffer = ReplayBuffer(
            capacity=self.config.buffer_capacity,
            seed=seed,
            state_dim=self.config.state_dim,
        )

        self.epsilon = float(self.config.epsilon_start)
        self.env_steps = 0
        self.training_steps = 0
        self.last_loss: float | None = None
        self.episode_losses: list[float] = []

    def _validate_state(self, state: np.ndarray) -> np.ndarray:
        arr = np.asarray(state, dtype=np.float32)
        if arr.shape != (self.config.state_dim,):
            raise ValueError(
                f"Expected state shape ({self.config.state_dim},), got {arr.shape}."
            )
        if not np.all(np.isfinite(arr)):
            raise ValueError("State contains NaN or infinite values.")
        return arr

    def get_q_values(self, state: np.ndarray) -> np.ndarray:
        """Return predicted Q-values [Q(Local), Q(Edge), Q(Cloud)] for ``state``."""
        arr = self._validate_state(state)
        self.online_network.eval()
        with torch.no_grad():
            tensor = torch.as_tensor(arr, dtype=torch.float32, device=self.device).unsqueeze(0)
            q_vals = self.online_network(tensor).squeeze(0).cpu().numpy()
        self.online_network.train()
        return q_vals

    def select_action(self, state: np.ndarray, explore: bool = True) -> int:
        """Select an action in {0, 1, 2} using epsilon-greedy exploration."""
        arr = self._validate_state(state)
        if explore and float(self.rng.random()) < self.epsilon:
            action = int(self.rng.integers(0, self.config.action_dim))
        else:
            q_values = self.get_q_values(arr)
            action = int(np.argmax(q_values))
        return int(OffloadAction(action))

    def compute_bellman_targets(
        self,
        rewards: torch.Tensor,
        next_states: torch.Tensor,
        dones: torch.Tensor,
    ) -> torch.Tensor:
        """Compute DQN Bellman targets: r + gamma * max_a' Q_target(s', a') * (1 - done)."""
        with torch.no_grad():
            next_q_values = self.target_network(next_states).max(dim=1).values
            targets = rewards + self.config.gamma * next_q_values * (1.0 - dones)
        return targets

    def train_step(self) -> float | None:
        """Sample a mini-batch from replay buffer and update the online network."""
        if not self.replay_buffer.can_sample(self.config.batch_size):
            return None

        states, actions, rewards, next_states, dones = self.replay_buffer.sample(
            self.config.batch_size,
            device=self.device,
        )

        self.online_network.train()
        predicted_q = self.online_network(states).gather(1, actions.unsqueeze(1)).squeeze(1)
        targets = self.compute_bellman_targets(rewards, next_states, dones)
        loss = self.loss_fn(predicted_q, targets)

        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            self.online_network.parameters(),
            max_norm=self.config.max_grad_norm,
        )
        self.optimizer.step()

        self.training_steps += 1
        if self.training_steps % self.config.target_update_freq == 0:
            self.update_target_network()

        loss_val = float(loss.item())
        self.last_loss = loss_val
        self.episode_losses.append(loss_val)
        return loss_val

    def update(self, transition: Transition) -> float | None:
        """Store transition in replay buffer and perform a DQN training step when ready."""
        action_int = int(OffloadAction(int(transition.action)))
        reward_val = float(transition.reward)
        if not math.isfinite(reward_val):
            raise ValueError(f"Reward must be finite, got {transition.reward}.")

        state_arr = self._validate_state(transition.state)
        next_state_arr = self._validate_state(transition.next_state)

        self.replay_buffer.add(
            state=state_arr,
            action=action_int,
            reward=reward_val,
            next_state=next_state_arr,
            done=bool(transition.done),
        )
        self.env_steps += 1

        if self.env_steps % self.config.train_every_n_steps == 0:
            return self.train_step()
        return None

    def update_target_network(self) -> None:
        """Copy online network weights to target network."""
        self.target_network.load_state_dict(self.online_network.state_dict())
        self.target_network.eval()

    def decay_epsilon(self) -> float:
        """Multiplicatively decay epsilon down to ``epsilon_min``."""
        self.epsilon = max(
            self.config.epsilon_min,
            self.epsilon * self.config.epsilon_decay,
        )
        return float(self.epsilon)

    def pop_episode_mean_loss(self) -> float:
        """Return mean training loss recorded since the previous call and clear buffer."""
        if not self.episode_losses:
            return 0.0
        mean_loss = float(np.mean(self.episode_losses))
        self.episode_losses.clear()
        return mean_loss

    def to_state_dict(self) -> dict[str, Any]:
        """Export full policy state for checkpointing."""
        return {
            "agent_id": self.agent_id,
            "config": self.config.to_dict(),
            "seed": self.seed,
            "epsilon": float(self.epsilon),
            "env_steps": int(self.env_steps),
            "training_steps": int(self.training_steps),
            "online_state_dict": {
                k: v.detach().cpu() for k, v in self.online_network.state_dict().items()
            },
            "target_state_dict": {
                k: v.detach().cpu() for k, v in self.target_network.state_dict().items()
            },
            "optimizer_state_dict": self.optimizer.state_dict(),
        }

    @classmethod
    def from_state_dict(
        cls,
        payload: Mapping[str, Any],
        device: str = "auto",
    ) -> DQNPolicy:
        """Restore a ``DQNPolicy`` from a checkpoint dictionary."""
        cfg_dict = dict(payload["config"])
        cfg_dict["device"] = device
        config = DQNConfig.from_dict(cfg_dict)
        policy = cls(
            agent_id=int(payload["agent_id"]),
            config=config,
            seed=payload.get("seed"),
        )
        policy.online_network.load_state_dict(payload["online_state_dict"])
        policy.target_network.load_state_dict(payload["target_state_dict"])
        policy.target_network.eval()
        if "optimizer_state_dict" in payload:
            policy.optimizer.load_state_dict(payload["optimizer_state_dict"])
        policy.epsilon = float(payload["epsilon"])
        policy.env_steps = int(payload.get("env_steps", 0))
        policy.training_steps = int(payload.get("training_steps", 0))
        return policy


def create_dqn_system(
    num_agents: int = DEFAULT_NUM_DEVICES,
    config: DQNConfig | None = None,
    seed: int = RANDOM_SEED,
    explore: bool = True,
) -> tuple[MultiAgentSystem, dict[int, DQNPolicy]]:
    """Create ``num_agents`` independent DQN policies wrapped in ``MultiAgentSystem``."""
    cfg = config if config is not None else DQNConfig()
    policies: dict[int, DQNPolicy] = {
        device_id: DQNPolicy(agent_id=device_id, config=cfg, seed=seed + device_id)
        for device_id in range(num_agents)
    }
    agents = [
        Agent(agent_id=device_id, policy=policies[device_id], explore=explore)
        for device_id in range(num_agents)
    ]
    return MultiAgentSystem(agents), policies


def save_dqn_checkpoint(
    policies: Mapping[int, DQNPolicy],
    filepath: str | Path,
    metadata: Mapping[str, Any] | None = None,
) -> Path:
    """Persist all independent DQN policies to a PyTorch checkpoint file."""
    target = Path(filepath)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "format_version": 1,
        "num_agents": len(policies),
        "agents": {
            int(agent_id): policy.to_state_dict()
            for agent_id, policy in sorted(policies.items())
        },
        "metadata": dict(metadata) if metadata is not None else {},
    }
    torch.save(payload, target)
    return target


def load_dqn_checkpoint(
    filepath: str | Path,
    device: str = "auto",
) -> dict[int, DQNPolicy]:
    """Load saved DQN policies from a PyTorch checkpoint file."""
    source = Path(filepath)
    if not source.is_file():
        raise FileNotFoundError(f"DQN checkpoint file not found: {source}")
    payload = torch.load(source, map_location=resolve_torch_device(device), weights_only=False)
    if not isinstance(payload, Mapping) or "agents" not in payload:
        raise ValueError(f"Invalid DQN checkpoint format in {source}.")
    return {
        int(agent_id): DQNPolicy.from_state_dict(agent_data, device=device)
        for agent_id, agent_data in payload["agents"].items()
    }
