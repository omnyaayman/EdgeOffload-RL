"""Coordination of several agents around one shared environment.

``MultiAgentSystem`` owns the agents (one per device) and does the
bookkeeping around ``env.step()``:

1. Collect one action from every agent -> ``{device_id: action_id}``.
2. Send that dictionary to the environment.
3. Hand each agent its own reward and next observation.

Shared Edge resources are handled by the environment, not here. This module
never computes Edge capacity or Edge load; it only passes along what the
environment reports.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence

from agents.agent import Agent, Transition
from environment.config import OffloadAction

Observations = Mapping[int, Mapping[str, float]]


@dataclass
class StepResult:
    """Everything that happened in one environment step."""

    actions: Dict[int, int]
    rewards: Dict[int, float]
    next_observations: Dict[int, Mapping[str, float]]
    transitions: Dict[int, Transition]
    terminated: bool
    truncated: bool
    info: Dict[str, Any]
    edge_requests: int  # how many agents chose EDGE (for logging only)


@dataclass
class EpisodeLog:
    """All steps of one episode plus simple summaries."""

    seed: Optional[int]
    steps: List[StepResult] = field(default_factory=list)

    def cumulative_rewards(self) -> Dict[int, float]:
        """Total reward per agent over the episode."""
        totals: Dict[int, float] = {}
        for step in self.steps:
            for agent_id, reward in step.rewards.items():
                totals[agent_id] = totals.get(agent_id, 0.0) + reward
        return totals

    def summary(self) -> Dict[str, float]:
        """Episode metrics, taken from the environment's own ``metrics``."""
        if not self.steps:
            raise ValueError("Episode log is empty.")
        n = len(self.steps)
        metrics = [step.info["metrics"] for step in self.steps]
        return {
            "steps": float(n),
            "average_latency_ms": sum(m["average_latency_ms"] for m in metrics) / n,
            "total_energy_j": sum(m["total_energy_j"] for m in metrics),
            "average_energy_j": sum(m["average_energy_j"] for m in metrics) / n,
            "deadline_violation_rate": sum(m["deadline_violation_rate"] for m in metrics) / n,
            "average_edge_utilization": sum(m["edge_utilization"] for m in metrics) / n,
            "cumulative_reward": sum(self.cumulative_rewards().values()),
        }


class MultiAgentSystem:
    """Runs several independent agents against one shared environment."""

    def __init__(self, agents: Sequence[Agent]) -> None:
        if len(agents) < 2:
            raise ValueError("A multi-agent system needs at least two agents.")
        ids = [agent.agent_id for agent in agents]
        if sorted(ids) != list(range(len(ids))):
            raise ValueError("Agent IDs must be unique and equal to 0..N-1.")
        self.agents: Dict[int, Agent] = {agent.agent_id: agent for agent in agents}

    @property
    def num_agents(self) -> int:
        return len(self.agents)

    def _check_ids(self, data: Mapping[int, Any], name: str) -> None:
        if set(data) != set(self.agents):
            raise ValueError(
                f"{name} must contain exactly agent IDs {sorted(self.agents)}, "
                f"got {sorted(data)}."
            )

    def select_actions(self, observations: Observations) -> Dict[int, int]:
        """Ask every agent for its action. Each sees only its own observation."""
        self._check_ids(observations, "observations")
        return {
            agent_id: agent.act(observations[agent_id])
            for agent_id, agent in self.agents.items()
        }

    def distribute_feedback(
        self,
        rewards: Mapping[int, float],
        next_observations: Observations,
        done: bool,
    ) -> Dict[int, Transition]:
        """Give each agent its own reward and next observation."""
        self._check_ids(rewards, "rewards")
        self._check_ids(next_observations, "next_observations")
        return {
            agent_id: agent.receive_feedback(
                rewards[agent_id], next_observations[agent_id], done
            )
            for agent_id, agent in self.agents.items()
        }

    def step(self, env: Any, observations: Observations) -> StepResult:
        """Run one full cycle: decide, execute in the environment, give feedback."""
        actions = self.select_actions(observations)
        next_obs, rewards, terminated, truncated, info = env.step(actions)
        transitions = self.distribute_feedback(
            rewards, next_obs, done=bool(terminated or truncated)
        )
        return StepResult(
            actions=actions,
            rewards=dict(rewards),
            next_observations=dict(next_obs),
            transitions=transitions,
            terminated=bool(terminated),
            truncated=bool(truncated),
            info=info,
            edge_requests=sum(1 for a in actions.values() if a == OffloadAction.EDGE),
        )

    def reset_episode(self) -> None:
        """Reset every agent's per-episode bookkeeping."""
        for agent in self.agents.values():
            agent.reset_episode()

    def run_episode(
        self, env: Any, seed: Optional[int] = None, max_steps: Optional[int] = None
    ) -> EpisodeLog:
        """Play one episode and return the full log.

        The episode ends when the environment reports ``terminated`` or
        ``truncated``, or after ``max_steps`` steps if given.
        """
        self.reset_episode()
        observations, _ = env.reset(seed=seed)
        self._check_ids(observations, "observations")
        log = EpisodeLog(seed=seed)
        while True:
            result = self.step(env, observations)
            log.steps.append(result)
            observations = result.next_observations
            if result.terminated or result.truncated:
                break
            if max_steps is not None and len(log.steps) >= max_steps:
                break
        return log