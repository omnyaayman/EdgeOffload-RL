"""Individual agent for the multi-agent task-offloading system.

An ``Agent`` represents ONE device. It does three things:

1. Converts the environment's observation dictionary into a fixed-order
   NumPy vector (the order comes from ``OBSERVATION_FEATURES``).
2. Asks its ``Policy`` which action to take (LOCAL / EDGE / CLOUD).
3. Pairs the reward and next observation that arrive after ``env.step()``
   with the state and action it chose, producing a ``Transition``.

The agent does not know whether its policy is Q-Learning, DQN, random, or
a fixed rule. Teammates plug their algorithm in by implementing ``Policy``.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Mapping, Optional

import numpy as np

from environment.config import (
    NUM_ACTIONS,
    OBSERVATION_FEATURES,
    OffloadAction,
)


@dataclass(frozen=True, eq=False)
class Transition:
    """One learning sample: (state, action, reward, next_state, done).

    ``reward`` belongs to the task that was observed in ``state``.
    ``next_state`` is the observation of the NEXT task, as returned by
    ``env.step()``.
    """

    state: np.ndarray
    action: int
    reward: float
    next_state: np.ndarray
    done: bool


class Policy(ABC):
    """Interface that every decision algorithm implements."""

    @abstractmethod
    def select_action(self, state: np.ndarray, explore: bool = True) -> int:
        """Return an action ID (0=LOCAL, 1=EDGE, 2=CLOUD) for ``state``."""

    def update(self, transition: Transition) -> None:
        """Learn from one transition. Non-learning policies can ignore it."""
        return None


class RandomPolicy(Policy):
    """Picks a uniformly random action. Seeded so runs are reproducible."""

    def __init__(self, seed: Optional[int] = None) -> None:
        self._rng = np.random.default_rng(seed)

    def select_action(self, state: np.ndarray, explore: bool = True) -> int:
        return int(self._rng.integers(0, NUM_ACTIONS))


class FixedActionPolicy(Policy):
    """Always returns the same action. Useful for controlled test scenarios."""

    def __init__(self, action: int) -> None:
        self._action = int(OffloadAction(action))

    def select_action(self, state: np.ndarray, explore: bool = True) -> int:
        return self._action


class Agent:
    """One device's decision-maker."""

    def __init__(self, agent_id: int, policy: Policy, explore: bool = True) -> None:
        self.agent_id = agent_id
        self.policy = policy
        self.explore = explore
        self._pending_state: Optional[np.ndarray] = None
        self._pending_action: Optional[int] = None
        self.cumulative_reward = 0.0
        self.steps = 0

    @staticmethod
    def vectorize(observation: Mapping[str, float]) -> np.ndarray:
        """Turn an observation dict into a vector in the shared feature order."""
        missing = [name for name in OBSERVATION_FEATURES if name not in observation]
        if missing:
            raise ValueError(f"Observation is missing features: {missing}")
        return np.array([observation[name] for name in OBSERVATION_FEATURES], dtype=float)

    def act(self, observation: Mapping[str, float]) -> int:
        """Choose an action for the current task and remember what was chosen."""
        state = self.vectorize(observation)
        action = int(OffloadAction(int(self.policy.select_action(state, self.explore))))
        self._pending_state = state
        self._pending_action = action
        return action

    def receive_feedback(
        self,
        reward: float,
        next_observation: Mapping[str, float],
        done: bool = False,
    ) -> Transition:
        """Combine the reward with the state/action it belongs to.

        Call this after ``env.step()``. The reward is for the task we acted
        on in ``act()``; ``next_observation`` is for the following task.
        """
        if self._pending_state is None or self._pending_action is None:
            raise RuntimeError("receive_feedback() called before act().")
        transition = Transition(
            state=self._pending_state,
            action=self._pending_action,
            reward=float(reward),
            next_state=self.vectorize(next_observation),
            done=bool(done),
        )
        self.policy.update(transition)
        self.cumulative_reward += transition.reward
        self.steps += 1
        self._pending_state = None
        self._pending_action = None
        return transition

    def reset_episode(self) -> None:
        """Clear per-episode bookkeeping (the policy keeps what it learned)."""
        self._pending_state = None
        self._pending_action = None
        self.cumulative_reward = 0.0
        self.steps = 0
        