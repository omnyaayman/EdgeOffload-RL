"""Common performance evaluation for Multi-Agent Q-Learning vs Multi-Agent DQN.

Evaluates both trained algorithms on identical environment configurations,
episode counts, and random seeds with exploration disabled (greedy policy).

Run from the project root:
    python evaluation.py
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys
from typing import Any, Callable

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from agents.agent import Agent
from agents.multi_agent_system import MultiAgentSystem
from dqn import load_dqn_checkpoint
from environment.config import (
    DEFAULT_CONFIG,
    NUM_ACTIONS,
    OffloadAction,
    SimulationConfig,
)
from environment.environment import EdgeComputingEnvironment

PROJECT_ROOT = Path(__file__).resolve().parent
Q_LEARNING_ROOT = PROJECT_ROOT / "Q_learning"
if str(Q_LEARNING_ROOT) not in sys.path:
    sys.path.insert(0, str(Q_LEARNING_ROOT))

from algorithms.q_learning import MultiAgentQLearningCoordinator  # noqa: E402


def evaluate_policy(
    algorithm_name: str,
    action_fn: Callable[[dict[int, dict[str, float]]], dict[int, int]],
    sim_config: SimulationConfig = DEFAULT_CONFIG,
    num_episodes: int = 100,
    eval_seed_base: int = 10000,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Run greedy evaluation episodes over fixed seeds without learning updates."""
    env = EdgeComputingEnvironment(sim_config)
    episode_rows: list[dict[str, Any]] = []
    total_action_counts = np.zeros(NUM_ACTIONS, dtype=np.int64)

    for idx in range(num_episodes):
        ep_seed = eval_seed_base + idx
        observations, _ = env.reset(seed=ep_seed)

        device_returns = np.zeros(env.num_devices, dtype=np.float64)
        step_latencies: list[float] = []
        step_energies: list[float] = []
        step_violations: list[float] = []
        step_edge_utils: list[float] = []
        ep_action_counts = np.zeros(NUM_ACTIONS, dtype=np.int64)

        done = False
        while not done:
            actions = action_fn(observations)
            for action in actions.values():
                ep_action_counts[int(action)] += 1
                total_action_counts[int(action)] += 1

            observations, rewards, terminated, truncated, info = env.step(actions)
            for device_id, reward in rewards.items():
                device_returns[device_id] += float(reward)

            metrics = info["metrics"]
            step_latencies.append(float(metrics["average_latency_ms"]))
            step_energies.append(float(metrics["average_energy_j"]))
            step_violations.append(float(metrics["deadline_violation_rate"]))
            step_edge_utils.append(float(metrics["edge_utilization"]))
            done = bool(terminated or truncated)

        ep_actions_total = max(1, int(np.sum(ep_action_counts)))
        episode_rows.append(
            {
                "algorithm": algorithm_name,
                "episode": idx + 1,
                "seed": ep_seed,
                "average_cumulative_reward": float(np.sum(device_returns)),
                "mean_device_reward": float(np.mean(device_returns)),
                "average_latency_ms": float(np.mean(step_latencies)),
                "average_energy_j": float(np.mean(step_energies)),
                "deadline_violation_rate": float(np.mean(step_violations)),
                "edge_utilization": float(np.mean(step_edge_utils)),
                "local_action_rate": float(ep_action_counts[OffloadAction.LOCAL] / ep_actions_total),
                "edge_action_rate": float(ep_action_counts[OffloadAction.EDGE] / ep_actions_total),
                "cloud_action_rate": float(ep_action_counts[OffloadAction.CLOUD] / ep_actions_total),
            }
        )

    def _stats(field_name: str) -> dict[str, float]:
        vals = np.array([row[field_name] for row in episode_rows], dtype=np.float64)
        return {
            "mean": float(np.mean(vals)),
            "std": float(np.std(vals)),
            "min": float(np.min(vals)),
            "max": float(np.max(vals)),
        }

    grand_actions = max(1, int(np.sum(total_action_counts)))
    summary = {
        "algorithm": algorithm_name,
        "num_episodes": num_episodes,
        "eval_seed_base": eval_seed_base,
        "average_cumulative_reward": _stats("average_cumulative_reward"),
        "mean_device_reward": _stats("mean_device_reward"),
        "average_latency_ms": _stats("average_latency_ms"),
        "average_energy_j": _stats("average_energy_j"),
        "deadline_violation_rate": _stats("deadline_violation_rate"),
        "edge_utilization": _stats("edge_utilization"),
        "action_distribution": {
            "LOCAL": float(total_action_counts[OffloadAction.LOCAL] / grand_actions),
            "EDGE": float(total_action_counts[OffloadAction.EDGE] / grand_actions),
            "CLOUD": float(total_action_counts[OffloadAction.CLOUD] / grand_actions),
        },
    }
    return episode_rows, summary


def build_dqn_action_fn(dqn_checkpoint: Path) -> Callable[[dict[int, dict[str, float]]], dict[int, int]]:
    """Load trained DQN policies and return a greedy multi-agent action function."""
    policies = load_dqn_checkpoint(dqn_checkpoint, device="cpu")
    agents = [
        Agent(agent_id=agent_id, policy=policies[agent_id], explore=False)
        for agent_id in sorted(policies)
    ]
    system = MultiAgentSystem(agents)
    return lambda obs: system.select_actions(obs)


def save_comparison_csv(rows: list[dict[str, Any]], output_path: Path) -> Path:
    """Save episode-level comparison metrics for Q-Learning and DQN to CSV."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys())
    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return output_path


def plot_performance_comparison(
    q_summary: dict[str, Any],
    dqn_summary: dict[str, Any],
    output_path: Path,
) -> Path:
    """Generate side-by-side comparison bar charts for all 5 evaluation metrics."""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    metrics_spec = [
        ("average_cumulative_reward", "Average Cumulative Reward", "Reward (5 devices)", 1.0),
        ("average_latency_ms", "Average Latency", "Latency (ms)", 1.0),
        ("average_energy_j", "Average Energy Consumption", "Energy per Device (J)", 1.0),
        ("deadline_violation_rate", "Deadline Violation Rate", "Violation Rate (%)", 100.0),
        ("edge_utilization", "Edge Resource Utilization", "Edge Utilization (%)", 100.0),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(15, 9))
    axes_flat = axes.flatten()
    colors = ["#2563EB", "#059669"]
    labels = ["Q-Learning", "DQN"]

    for idx, (key, title, ylabel, scale) in enumerate(metrics_spec):
        ax = axes_flat[idx]
        means = [
            q_summary[key]["mean"] * scale,
            dqn_summary[key]["mean"] * scale,
        ]
        stds = [
            q_summary[key]["std"] * scale,
            dqn_summary[key]["std"] * scale,
        ]
        bars = ax.bar(labels, means, yerr=stds, capsize=6, color=colors, width=0.52, alpha=0.9)
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_ylabel(ylabel)
        ax.grid(axis="y", linestyle="--", alpha=0.35)

        for bar, mean_val in zip(bars, means):
            y_pos = bar.get_height()
            va = "bottom" if y_pos >= 0 else "top"
            offset = 0.02 * max(1.0, abs(max(means) - min(0.0, min(means))))
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                y_pos + (offset if y_pos >= 0 else -offset),
                f"{mean_val:.2f}",
                ha="center",
                va=va,
                fontsize=9.5,
                fontweight="bold",
            )

    # 6th subplot: Action distribution comparison
    ax_act = axes_flat[5]
    action_names = ["LOCAL", "EDGE", "CLOUD"]
    x = np.arange(len(action_names))
    width = 0.35
    q_acts = [q_summary["action_distribution"][a] * 100.0 for a in action_names]
    dqn_acts = [dqn_summary["action_distribution"][a] * 100.0 for a in action_names]
    ax_act.bar(x - width / 2, q_acts, width, label="Q-Learning", color=colors[0], alpha=0.9)
    ax_act.bar(x + width / 2, dqn_acts, width, label="DQN", color=colors[1], alpha=0.9)
    ax_act.set_title("Offloading Action Distribution", fontsize=11, fontweight="bold")
    ax_act.set_ylabel("Selection Share (%)")
    ax_act.set_xticks(x)
    ax_act.set_xticklabels(action_names)
    ax_act.set_ylim(0, 105)
    ax_act.grid(axis="y", linestyle="--", alpha=0.35)
    ax_act.legend(loc="upper right")

    fig.suptitle(
        f"Q-Learning vs. DQN Performance Comparison ({q_summary['num_episodes']} Evaluation Episodes)",
        fontsize=14,
        fontweight="bold",
    )
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(output_path, dpi=200)
    plt.close(fig)
    return output_path


def print_comparison_table(q_summary: dict[str, Any], dqn_summary: dict[str, Any]) -> None:
    """Print formatted Markdown comparison table to stdout."""
    print("\n| Metric | Q-Learning | DQN |")
    print("|---|---|---|")
    print(
        f"| Average Reward (5 devices) | {q_summary['average_cumulative_reward']['mean']:.4f} | "
        f"{dqn_summary['average_cumulative_reward']['mean']:.4f} |"
    )
    print(
        f"| Average Latency | {q_summary['average_latency_ms']['mean']:.2f} ms | "
        f"{dqn_summary['average_latency_ms']['mean']:.2f} ms |"
    )
    print(
        f"| Average Energy | {q_summary['average_energy_j']['mean']:.4f} J | "
        f"{dqn_summary['average_energy_j']['mean']:.4f} J |"
    )
    print(
        f"| Deadline Violation Rate | {q_summary['deadline_violation_rate']['mean'] * 100:.2f}% | "
        f"{dqn_summary['deadline_violation_rate']['mean'] * 100:.2f}% |"
    )
    print(
        f"| Edge Utilization | {q_summary['edge_utilization']['mean'] * 100:.2f}% | "
        f"{dqn_summary['edge_utilization']['mean'] * 100:.2f}% |\n"
    )


def run_evaluation(
    q_checkpoint: Path,
    dqn_checkpoint: Path,
    csv_output: Path,
    plot_output: Path,
    summary_output: Path,
    num_episodes: int = 100,
    eval_seed_base: int = 10000,
) -> dict[str, Any]:
    """Evaluate both Q-Learning and DQN on identical episodes and save outputs."""
    q_coordinator = MultiAgentQLearningCoordinator.load(q_checkpoint)
    dqn_action_fn = build_dqn_action_fn(dqn_checkpoint)

    q_rows, q_summary = evaluate_policy(
        algorithm_name="Q-Learning",
        action_fn=lambda obs: q_coordinator.select_actions(obs, explore=False),
        sim_config=DEFAULT_CONFIG,
        num_episodes=num_episodes,
        eval_seed_base=eval_seed_base,
    )
    dqn_rows, dqn_summary = evaluate_policy(
        algorithm_name="DQN",
        action_fn=dqn_action_fn,
        sim_config=DEFAULT_CONFIG,
        num_episodes=num_episodes,
        eval_seed_base=eval_seed_base,
    )

    save_comparison_csv(q_rows + dqn_rows, csv_output)
    plot_performance_comparison(q_summary, dqn_summary, plot_output)

    combined_summary = {
        "q_learning": q_summary,
        "dqn": dqn_summary,
    }
    summary_output.parent.mkdir(parents=True, exist_ok=True)
    summary_output.write_text(json.dumps(combined_summary, indent=2), encoding="utf-8")

    print_comparison_table(q_summary, dqn_summary)
    return combined_summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate Q-Learning vs DQN on EdgeOffload-RL.")
    parser.add_argument("--episodes", type=int, default=100, help="Number of evaluation episodes.")
    parser.add_argument("--seed-base", type=int, default=10000, help="Base seed for evaluation episodes.")
    parser.add_argument(
        "--q-checkpoint",
        type=Path,
        default=PROJECT_ROOT / "Q_learning" / "models" / "q_tables.pkl",
        help="Path to Q-Learning checkpoint.",
    )
    parser.add_argument(
        "--dqn-checkpoint",
        type=Path,
        default=PROJECT_ROOT / "models" / "dqn_agents.pt",
        help="Path to DQN checkpoint.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_evaluation(
        q_checkpoint=args.q_checkpoint,
        dqn_checkpoint=args.dqn_checkpoint,
        csv_output=PROJECT_ROOT / "comparison_results.csv",
        plot_output=PROJECT_ROOT / "performance_comparison.png",
        summary_output=PROJECT_ROOT / "results" / "comparison_summary.json",
        num_episodes=args.episodes,
        eval_seed_base=args.seed_base,
    )


if __name__ == "__main__":
    main()
