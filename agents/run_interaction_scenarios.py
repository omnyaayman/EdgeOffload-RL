"""Run reproducible multi-agent interaction scenarios and write the real
results to ``results/agent_interaction_results.md``.

Run from the project root:
    python -m agents.run_interaction_scenarios

Every number in the output file comes from actually running the code below
with a fixed seed. Nothing is typed in by hand.
"""
from __future__ import annotations

import platform
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np

from agents.agent import Agent, FixedActionPolicy, RandomPolicy
from agents.multi_agent_system import MultiAgentSystem, StepResult
from environment.config import ACTION_NAMES
from environment.environment import EdgeComputingEnvironment

SEED = 42
OUTPUT_PATH = Path(__file__).resolve().parents[1] / "results" / "agent_interaction_results.md"


def fixed_system(actions: Sequence[int]) -> MultiAgentSystem:
    """One agent per entry, each always choosing the given action."""
    return MultiAgentSystem(
        [Agent(i, FixedActionPolicy(a)) for i, a in enumerate(actions)]
    )


def random_system(seed: int = SEED, num_agents: int = 5) -> MultiAgentSystem:
    """Agents with independent, seeded random policies."""
    return MultiAgentSystem(
        [Agent(i, RandomPolicy(seed=seed + i)) for i in range(num_agents)]
    )


def one_step(system: MultiAgentSystem) -> Tuple[StepResult, dict]:
    """Run exactly one step on the first task batch for ``SEED``."""
    env = EdgeComputingEnvironment()
    observations, _ = env.reset(seed=SEED)
    return system.step(env, observations), observations


def markdown_table(headers: List[str], rows: List[List[str]]) -> str:
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    lines += ["| " + " | ".join(row) + " |" for row in rows]
    return "\n".join(lines)


def scenario_independent_decisions() -> str:
    actions = [1, 0, 2, 1, 0]
    result, _ = one_step(fixed_system(actions))
    rows = []
    for i in range(len(actions)):
        d = result.info["per_device"][i]
        rows.append([
            str(i), d["action_name"], f"{d['latency_ms']:.1f}", f"{d['energy_j']:.2f}",
            "yes" if d["deadline_met"] else "no", f"{d['reward']:.3f}",
        ])
    metrics = result.info["metrics"]
    return "\n".join([
        "## Scenario 1: Independent decisions in one step",
        "",
        f"Each agent has its own fixed choice: `{dict(enumerate(actions))}` "
        "(0=LOCAL, 1=EDGE, 2=CLOUD). One step, seed 42.",
        "",
        markdown_table(["Agent", "Action", "Latency (ms)", "Energy (J)", "Deadline met", "Reward"], rows),
        "",
        f"- Agents that chose EDGE: {result.edge_requests}",
        f"- Edge utilization after the step: {metrics['edge_utilization']:.3f}",
        f"- Average latency: {metrics['average_latency_ms']:.1f} ms",
        f"- Deadline violation rate: {metrics['deadline_violation_rate']:.2f}",
    ])


def scenario_edge_competition() -> str:
    rows = []
    for k in (1, 2, 3, 5):
        actions = [1] * k + [0] * (5 - k)
        result, _ = one_step(fixed_system(actions))
        d0 = result.info["per_device"][0]
        m = result.info["metrics"]
        rows.append([
            str(k), f"{m['edge_utilization']:.3f}", f"{d0['latency_ms']:.1f}",
            f"{m['average_latency_ms']:.1f}", f"{m['deadline_violation_rate']:.2f}",
        ])
    return "\n".join([
        "## Scenario 2: Competition for the shared Edge server",
        "",
        "Agents 0..k-1 choose EDGE and the remaining agents choose LOCAL. "
        "Every row uses the same seed, so the tasks are identical. "
        "The environment (not the agents) shares Edge CPU capacity.",
        "",
        markdown_table(
            ["Agents on EDGE", "Edge utilization", "Agent 0 latency (ms)",
             "Average latency (ms)", "Deadline violation rate"],
            rows,
        ),
    ])


def episode_row(name: str, system: MultiAgentSystem) -> List[str]:
    s = system.run_episode(EdgeComputingEnvironment(), seed=SEED).summary()
    return [
        name, f"{s['average_latency_ms']:.1f}", f"{s['total_energy_j']:.1f}",
        f"{s['average_energy_j']:.2f}", f"{s['deadline_violation_rate']:.3f}",
        f"{s['average_edge_utilization']:.3f}", f"{s['cumulative_reward']:.1f}",
    ]


def scenario_episode_baselines() -> str:
    rows = [
        episode_row("All LOCAL", fixed_system([0] * 5)),
        episode_row("All EDGE", fixed_system([1] * 5)),
        episode_row("All CLOUD", fixed_system([2] * 5)),
        episode_row("Mixed fixed (1,0,2,1,0)", fixed_system([1, 0, 2, 1, 0])),
        episode_row("Random (seeded)", random_system()),
    ]
    best = max(rows, key=lambda row: float(row[-1]))
    return "\n".join([
        "## Scenario 3: Full-episode baselines (100 steps, seed 42)",
        "",
        "These are non-learning baselines, one episode each (not multi-episode averages). "
        "They give Q-Learning and DQN something to be compared against.",
        "",
        markdown_table(
            ["Policy", "Avg latency (ms)", "Total energy (J)", "Avg energy (J)",
             "Deadline violation rate", "Avg Edge utilization", "Cumulative reward (all agents)"],
            rows,
        ),
        "",
        f"Highest cumulative reward among these baselines: **{best[0]}**.",
    ])


def scenario_reproducibility() -> str:
    first = random_system().run_episode(EdgeComputingEnvironment(), seed=SEED)
    second = random_system().run_episode(EdgeComputingEnvironment(), seed=SEED)
    other = random_system().run_episode(EdgeComputingEnvironment(), seed=SEED + 1)
    same_actions = [s.actions for s in first.steps] == [s.actions for s in second.steps]
    return "\n".join([
        "## Scenario 4: Reproducibility",
        "",
        f"- Same seed, run twice: identical summaries = {first.summary() == second.summary()}, "
        f"identical action sequences = {same_actions}",
        f"- Different seed: summaries differ = {first.summary() != other.summary()}",
    ])


def scenario_observation_timing() -> str:
    result, first_obs = one_step(random_system())
    state_ok = next_ok = True
    for i, transition in result.transitions.items():
        state_ok &= bool(np.array_equal(transition.state, Agent.vectorize(first_obs[i])))
        next_ok &= bool(np.array_equal(
            transition.next_state, Agent.vectorize(result.next_observations[i])))
    reward_ok = all(
        abs(result.transitions[i].reward - result.rewards[i]) < 1e-12 for i in result.rewards
    )
    before = first_obs[0]["edge_load_fraction"]
    after = result.next_observations[0]["edge_load_fraction"]
    return "\n".join([
        "## Scenario 5: Observation and reward timing",
        "",
        "The environment returns the reward for the task just executed together with the "
        "observation of the NEXT task. Each agent must pair the reward with the state it acted on.",
        "",
        f"- Transition state equals the observation the agent acted on (all agents): {state_ok}",
        f"- Transition next_state equals the observation returned by `step()` (all agents): {next_ok}",
        f"- Transition reward equals the reward returned by `step()` (all agents): {reward_ok}",
        f"- Agent 0 saw edge_load_fraction {before:.3f} before the step and {after:.3f} after it "
        f"(random policies, {result.edge_requests} agent(s) chose EDGE)",
    ])


def build_report() -> str:
    header = "\n".join([
        "# Multi-Agent Interaction Results",
        "",
        "Generated by `agents/run_interaction_scenarios.py`. All values come from actual runs.",
        "",
        f"- Seed: {SEED}",
        f"- Python {platform.python_version()}, NumPy {np.__version__}",
        "- Environment: `environment/environment.py` with the default configuration",
        "- Agents: 5, one per device, using non-learning policies "
        "(fixed or seeded random) until Q-Learning and DQN policies are plugged in",
        "- One-step scenarios use the first task batch for seed 42. Episode scenarios are a "
        "single 100-step episode, not statistical averages.",
        "- Latency, energy and Edge utilization depend on the environment's modeling assumptions "
        "(device-side energy only, model-based Edge utilization).",
    ])
    sections = [
        scenario_independent_decisions(),
        scenario_edge_competition(),
        scenario_episode_baselines(),
        scenario_reproducibility(),
        scenario_observation_timing(),
    ]
    return header + "\n\n" + "\n\n".join(sections) + "\n"


def main() -> None:
    report = build_report()
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(report, encoding="utf-8")
    print(report)
    print(f"Saved to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()