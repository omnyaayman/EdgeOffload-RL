"""Training and evaluation pipeline for Multi-Agent Q-Learning."""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, field
import csv
import json
from pathlib import Path
from typing import Any, Callable

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from algorithms.env_compat import load_environment_modules
from algorithms.q_learning import (
    DiscretizationConfig,
    MultiAgentQLearningCoordinator,
    QLearningConfig,
    StateDiscretizer,
    load_agents,
)

_config_mod, _env_mod = load_environment_modules()
DEFAULT_CONFIG = _config_mod.DEFAULT_CONFIG
NUM_ACTIONS: int = _config_mod.NUM_ACTIONS
OffloadAction = _config_mod.OffloadAction
RANDOM_SEED: int = _config_mod.RANDOM_SEED
SimulationConfig = _config_mod.SimulationConfig
EdgeComputingEnvironment = _env_mod.EdgeComputingEnvironment


@dataclass(frozen=True)
class TrainingConfig:
    """Configuration for training and evaluating independent Q-Learning agents."""

    num_episodes: int = 2500
    eval_episodes: int = 100
    seed: int = RANDOM_SEED
    eval_seed_base: int = 10000
    rolling_window: int = 50
    q_learning: QLearningConfig = field(default_factory=QLearningConfig)
    discretization: DiscretizationConfig = field(default_factory=DiscretizationConfig)

    def __post_init__(self) -> None:
        if self.num_episodes < 1:
            raise ValueError(f"num_episodes must be >= 1, got {self.num_episodes}.")
        if self.eval_episodes < 1:
            raise ValueError(f"eval_episodes must be >= 1, got {self.eval_episodes}.")
        if self.rolling_window < 1:
            raise ValueError(f"rolling_window must be >= 1, got {self.rolling_window}.")

    def to_dict(self) -> dict[str, Any]:
        """Serialize training configuration to a JSON-compatible dictionary."""
        return {
            "num_episodes": self.num_episodes,
            "eval_episodes": self.eval_episodes,
            "seed": self.seed,
            "eval_seed_base": self.eval_seed_base,
            "rolling_window": self.rolling_window,
            "q_learning": self.q_learning.to_dict(),
            "discretization": self.discretization.to_dict(),
        }


def _simulation_config_to_dict(sim_config: SimulationConfig) -> dict[str, Any]:
    """Convert SimulationConfig dataclass tree into JSON-compatible dictionary."""
    return asdict(sim_config)


def _rolling_mean(values: list[float] | np.ndarray, window: int) -> np.ndarray:
    """Compute trailing rolling average with partial-window warm-up."""
    arr = np.asarray(values, dtype=np.float64)
    if len(arr) == 0:
        return arr
    effective_window = max(1, min(window, len(arr)))
    result = np.empty_like(arr)
    cumsum = np.cumsum(np.insert(arr, 0, 0.0))
    for idx in range(len(arr)):
        start = max(0, idx - effective_window + 1)
        result[idx] = (cumsum[idx + 1] - cumsum[start]) / (idx - start + 1)
    return result


def train_q_learning(
    sim_config: SimulationConfig = DEFAULT_CONFIG,
    train_config: TrainingConfig | None = None,
) -> tuple[MultiAgentQLearningCoordinator, list[dict[str, float]]]:
    """Train five independent Q-Learning agents in the shared Edge environment."""
    cfg = train_config if train_config is not None else TrainingConfig()
    env = EdgeComputingEnvironment(sim_config)
    discretizer = StateDiscretizer(cfg.discretization)
    coordinator = MultiAgentQLearningCoordinator(
        num_agents=env.num_devices,
        config=cfg.q_learning,
        discretizer=discretizer,
        seed=cfg.seed,
    )

    history: list[dict[str, float]] = []

    for episode in range(1, cfg.num_episodes + 1):
        observations, _ = env.reset(seed=cfg.seed + episode - 1)
        states = coordinator.discretize_observations(observations)
        device_returns = np.zeros(env.num_devices, dtype=np.float64)
        step_latencies: list[float] = []
        step_energies: list[float] = []
        step_total_energies: list[float] = []
        step_violations: list[float] = []
        step_edge_utils: list[float] = []
        action_counts = np.zeros(NUM_ACTIONS, dtype=np.int64)

        done = False
        while not done:
            actions = coordinator.select_actions(states, explore=True)
            for action in actions.values():
                action_counts[int(action)] += 1

            next_observations, rewards, terminated, truncated, info = env.step(actions)
            next_states = coordinator.discretize_observations(next_observations)
            # Only true terminal states (terminated=True) disable bootstrapping.
            # Time-limit truncation (truncated=True) preserves continuing value.
            coordinator.update_all(
                states,
                actions,
                rewards,
                next_states,
                done=bool(terminated),
            )

            for device_id, reward in rewards.items():
                device_returns[device_id] += float(reward)

            metrics = info["metrics"]
            step_latencies.append(float(metrics["average_latency_ms"]))
            step_energies.append(float(metrics["average_energy_j"]))
            step_total_energies.append(float(metrics["total_energy_j"]))
            step_violations.append(float(metrics["deadline_violation_rate"]))
            step_edge_utils.append(float(metrics["edge_utilization"]))

            states = next_states
            done = bool(terminated or truncated)

        current_epsilon = float(np.mean([a.epsilon for a in coordinator.agents.values()]))
        total_actions = max(1, int(np.sum(action_counts)))
        episode_record = {
            "episode": float(episode),
            "mean_device_reward": float(np.mean(device_returns)),
            "total_episode_reward": float(np.sum(device_returns)),
            "average_latency_ms": float(np.mean(step_latencies)),
            "average_energy_j": float(np.mean(step_energies)),
            "episode_total_energy_j": float(np.sum(step_total_energies)),
            "deadline_violation_rate": float(np.mean(step_violations)),
            "edge_utilization": float(np.mean(step_edge_utils)),
            "epsilon": current_epsilon,
            "local_action_rate": float(action_counts[OffloadAction.LOCAL] / total_actions),
            "edge_action_rate": float(action_counts[OffloadAction.EDGE] / total_actions),
            "cloud_action_rate": float(action_counts[OffloadAction.CLOUD] / total_actions),
            "avg_q_states_visited": coordinator.average_states_visited(),
        }
        history.append(episode_record)
        coordinator.decay_epsilon_all()

    return coordinator, history


def _run_evaluation_episodes(
    policy_name: str,
    action_fn: Callable[[dict[int, dict[str, float]]], dict[int, int]],
    sim_config: SimulationConfig,
    num_episodes: int,
    eval_seed_base: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Run greedy or baseline policy over fixed seeds without learning updates."""
    env = EdgeComputingEnvironment(sim_config)
    episode_rows: list[dict[str, Any]] = []
    per_device_returns_all: list[np.ndarray] = []
    total_action_counts = np.zeros(NUM_ACTIONS, dtype=np.int64)

    for idx in range(num_episodes):
        ep_seed = eval_seed_base + idx
        observations, _ = env.reset(seed=ep_seed)
        device_returns = np.zeros(env.num_devices, dtype=np.float64)
        step_latencies: list[float] = []
        step_energies: list[float] = []
        step_total_energies: list[float] = []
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
            step_total_energies.append(float(metrics["total_energy_j"]))
            step_violations.append(float(metrics["deadline_violation_rate"]))
            step_edge_utils.append(float(metrics["edge_utilization"]))
            done = bool(terminated or truncated)

        per_device_returns_all.append(device_returns)
        ep_actions_total = max(1, int(np.sum(ep_action_counts)))
        episode_rows.append(
            {
                "policy": policy_name,
                "episode": idx + 1,
                "seed": ep_seed,
                "mean_device_reward": float(np.mean(device_returns)),
                "total_episode_reward": float(np.sum(device_returns)),
                "average_latency_ms": float(np.mean(step_latencies)),
                "average_energy_j": float(np.mean(step_energies)),
                "episode_total_energy_j": float(np.sum(step_total_energies)),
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

    per_device_matrix = np.vstack(per_device_returns_all)
    grand_actions = max(1, int(np.sum(total_action_counts)))
    summary = {
        "policy": policy_name,
        "num_episodes": num_episodes,
        "eval_seed_base": eval_seed_base,
        "mean_device_reward": _stats("mean_device_reward"),
        "total_episode_reward": _stats("total_episode_reward"),
        "average_latency_ms": _stats("average_latency_ms"),
        "average_energy_j": _stats("average_energy_j"),
        "episode_total_energy_j": _stats("episode_total_energy_j"),
        "deadline_violation_rate": _stats("deadline_violation_rate"),
        "edge_utilization": _stats("edge_utilization"),
        "per_device_mean_reward": {
            str(d): float(np.mean(per_device_matrix[:, d]))
            for d in range(per_device_matrix.shape[1])
        },
        "action_distribution": {
            "LOCAL": float(total_action_counts[OffloadAction.LOCAL] / grand_actions),
            "EDGE": float(total_action_counts[OffloadAction.EDGE] / grand_actions),
            "CLOUD": float(total_action_counts[OffloadAction.CLOUD] / grand_actions),
        },
    }
    return episode_rows, summary


def evaluate_q_learning(
    coordinator: MultiAgentQLearningCoordinator,
    sim_config: SimulationConfig = DEFAULT_CONFIG,
    num_episodes: int = 100,
    eval_seed_base: int = 10000,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Evaluate trained Q-Learning agents with exploration disabled (explore=False)."""
    return _run_evaluation_episodes(
        policy_name="q_learning",
        action_fn=lambda obs: coordinator.select_actions(obs, explore=False),
        sim_config=sim_config,
        num_episodes=num_episodes,
        eval_seed_base=eval_seed_base,
    )


def evaluate_random_baseline(
    sim_config: SimulationConfig = DEFAULT_CONFIG,
    num_episodes: int = 100,
    eval_seed_base: int = 10000,
    baseline_seed: int = 99999,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Evaluate a uniform random offloading baseline over the same episodes."""
    rng = np.random.default_rng(baseline_seed)

    def _random_actions(observations: dict[int, dict[str, float]]) -> dict[int, int]:
        return {
            device_id: int(rng.integers(NUM_ACTIONS))
            for device_id in observations
        }

    return _run_evaluation_episodes(
        policy_name="random_baseline",
        action_fn=_random_actions,
        sim_config=sim_config,
        num_episodes=num_episodes,
        eval_seed_base=eval_seed_base,
    )


def save_csv(rows: list[dict[str, Any]], filepath: str | Path) -> Path:
    """Write a list of uniform dictionaries to a CSV file."""
    target = Path(filepath)
    target.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        raise ValueError(f"Cannot write empty CSV to {target}.")
    fieldnames = list(rows[0].keys())
    with target.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return target


def plot_training_curves(
    history: list[dict[str, float]],
    filepath: str | Path,
    rolling_window: int = 50,
) -> Path:
    """Generate a 6-panel Matplotlib summary of Q-Learning training progression."""
    if not history:
        raise ValueError("Training history is empty; cannot plot curves.")
    target = Path(filepath)
    target.parent.mkdir(parents=True, exist_ok=True)

    episodes = np.array([row["episode"] for row in history], dtype=np.int64)
    metrics_spec = [
        (
            "mean_device_reward",
            "Episode Reward Learning Curve (Mean per Device)",
            "Cumulative Reward / Device",
            "#1f77b4",
            True,
        ),
        (
            "average_latency_ms",
            "Average Task Latency Across Episodes",
            "Average Latency (ms)",
            "#d62728",
            True,
        ),
        (
            "average_energy_j",
            "Average Energy Consumption Across Episodes",
            "Average Energy / Task (J)",
            "#2ca02c",
            True,
        ),
        (
            "deadline_violation_rate",
            "Deadline Violation Rate Across Episodes",
            "Violation Rate",
            "#9467bd",
            True,
        ),
        (
            "edge_utilization",
            "Edge Server Utilization Across Episodes",
            "Edge Utilization Fraction",
            "#ff7f0e",
            True,
        ),
        (
            "epsilon",
            "Exploration Rate (Epsilon) Decay Curve",
            "Epsilon",
            "#17becf",
            False,
        ),
    ]

    fig, axes = plt.subplots(3, 2, figsize=(15, 13), constrained_layout=True)
    axes_flat = axes.ravel()

    for ax, (key, title, ylabel, color, show_ma) in zip(axes_flat, metrics_spec):
        values = np.array([row[key] for row in history], dtype=np.float64)
        if show_ma:
            ax.plot(episodes, values, color=color, alpha=0.25, linewidth=1.0, label="Per-episode")
            ma = _rolling_mean(values, rolling_window)
            ax.plot(
                episodes,
                ma,
                color=color,
                linewidth=2.2,
                label=f"{rolling_window}-episode moving avg",
            )
        else:
            ax.plot(episodes, values, color=color, linewidth=2.2, label="Epsilon")

        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xlabel("Episode", fontsize=10)
        ax.set_ylabel(ylabel, fontsize=10)
        ax.grid(True, linestyle="--", alpha=0.45)
        ax.legend(loc="best", fontsize=9)

    fig.suptitle(
        "Multi-Agent Independent Q-Learning: Edge Task Offloading Training Metrics",
        fontsize=14,
        fontweight="bold",
    )
    fig.savefig(target, dpi=160)
    plt.close(fig)
    return target


def run_full_pipeline(
    project_root: str | Path = ".",
    sim_config: SimulationConfig = DEFAULT_CONFIG,
    train_config: TrainingConfig | None = None,
) -> dict[str, Any]:
    """Execute training, persistence, visualization, and evaluation end-to-end."""
    root = Path(project_root)
    cfg = train_config if train_config is not None else TrainingConfig()

    models_dir = root / "models"
    results_dir = root / "results"
    models_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    # 1. Train agents
    coordinator, history = train_q_learning(sim_config=sim_config, train_config=cfg)

    # 2. Save training CSV, plots, models, and config
    train_csv_path = save_csv(history, results_dir / "q_learning_results.csv")
    plot_path = plot_training_curves(
        history,
        results_dir / "q_learning_curve.png",
        rolling_window=cfg.rolling_window,
    )
    q_table_path = coordinator.save(models_dir / "q_tables.pkl")

    config_payload = {
        "training": cfg.to_dict(),
        "simulation": _simulation_config_to_dict(sim_config),
        "discretizer_bins_per_feature": coordinator.discretizer.num_bins_per_feature(),
        "theoretical_state_space_size": coordinator.discretizer.theoretical_state_space_size(),
        "agents_states_visited": {
            str(agent_id): agent.num_states_visited()
            for agent_id, agent in coordinator.agents.items()
        },
        "final_epsilon": float(coordinator.agents[0].epsilon),
    }
    config_path = models_dir / "training_config.json"
    with config_path.open("w", encoding="utf-8") as handle:
        json.dump(config_payload, handle, indent=2)

    # 3. Reload saved Q-tables and run separate greedy evaluation + random baseline
    loaded_agents = load_agents(q_table_path)
    eval_coordinator = MultiAgentQLearningCoordinator(
        num_agents=len(loaded_agents),
        config=cfg.q_learning,
        discretizer=StateDiscretizer(cfg.discretization),
        seed=cfg.seed,
    )
    eval_coordinator.agents = loaded_agents

    q_eval_rows, q_eval_summary = evaluate_q_learning(
        eval_coordinator,
        sim_config=sim_config,
        num_episodes=cfg.eval_episodes,
        eval_seed_base=cfg.eval_seed_base,
    )
    rand_eval_rows, rand_eval_summary = evaluate_random_baseline(
        sim_config=sim_config,
        num_episodes=cfg.eval_episodes,
        eval_seed_base=cfg.eval_seed_base,
    )

    eval_csv_path = save_csv(
        q_eval_rows + rand_eval_rows, results_dir / "evaluation_results.csv"
    )

    reward_gain = (
        q_eval_summary["mean_device_reward"]["mean"]
        - rand_eval_summary["mean_device_reward"]["mean"]
    )
    latency_reduction_pct = (
        (
            rand_eval_summary["average_latency_ms"]["mean"]
            - q_eval_summary["average_latency_ms"]["mean"]
        )
        / rand_eval_summary["average_latency_ms"]["mean"]
        * 100.0
    )
    violation_reduction_abs = (
        rand_eval_summary["deadline_violation_rate"]["mean"]
        - q_eval_summary["deadline_violation_rate"]["mean"]
    )

    summary_payload = {
        "q_learning_evaluation": q_eval_summary,
        "random_baseline_evaluation": rand_eval_summary,
        "comparison_vs_random": {
            "mean_device_reward_gain": float(reward_gain),
            "latency_reduction_percent": float(latency_reduction_pct),
            "deadline_violation_rate_reduction_abs": float(violation_reduction_abs),
        },
        "training_final_window": {
            "window": cfg.rolling_window,
            "mean_device_reward": float(
                np.mean([r["mean_device_reward"] for r in history[-cfg.rolling_window:]])
            ),
            "average_latency_ms": float(
                np.mean([r["average_latency_ms"] for r in history[-cfg.rolling_window:]])
            ),
            "average_energy_j": float(
                np.mean([r["average_energy_j"] for r in history[-cfg.rolling_window:]])
            ),
            "deadline_violation_rate": float(
                np.mean([r["deadline_violation_rate"] for r in history[-cfg.rolling_window:]])
            ),
            "edge_utilization": float(
                np.mean([r["edge_utilization"] for r in history[-cfg.rolling_window:]])
            ),
        },
    }
    eval_summary_path = results_dir / "evaluation_summary.json"
    with eval_summary_path.open("w", encoding="utf-8") as handle:
        json.dump(summary_payload, handle, indent=2)

    return {
        "train_csv": str(train_csv_path),
        "plot": str(plot_path),
        "q_tables": str(q_table_path),
        "training_config": str(config_path),
        "evaluation_csv": str(eval_csv_path),
        "evaluation_summary": str(eval_summary_path),
        "summary": summary_payload,
    }


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train and evaluate Multi-Agent Q-Learning for Edge Task Offloading."
    )
    parser.add_argument("--episodes", type=int, default=2500)
    parser.add_argument("--eval-episodes", type=int, default=100)
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    parser.add_argument("--alpha", type=float, default=0.05)
    parser.add_argument("--gamma", type=float, default=0.95)
    parser.add_argument("--epsilon-start", type=float, default=1.0)
    parser.add_argument("--epsilon-min", type=float, default=0.05)
    parser.add_argument("--epsilon-decay", type=float, default=0.998)
    parser.add_argument("--project-root", type=str, default=".")
    return parser


def main() -> None:
    args = _build_arg_parser().parse_args()
    q_cfg = QLearningConfig(
        learning_rate=args.alpha,
        discount_factor=args.gamma,
        epsilon_start=args.epsilon_start,
        epsilon_min=args.epsilon_min,
        epsilon_decay=args.epsilon_decay,
    )
    t_cfg = TrainingConfig(
        num_episodes=args.episodes,
        eval_episodes=args.eval_episodes,
        seed=args.seed,
        q_learning=q_cfg,
    )
    outputs = run_full_pipeline(project_root=args.project_root, train_config=t_cfg)
    q_sum = outputs["summary"]["q_learning_evaluation"]
    r_sum = outputs["summary"]["random_baseline_evaluation"]
    print("Training & Evaluation Complete")
    print(f"  Q-Learning mean device reward : {q_sum['mean_device_reward']['mean']:.4f} +/- {q_sum['mean_device_reward']['std']:.4f}")
    print(f"  Random     mean device reward : {r_sum['mean_device_reward']['mean']:.4f} +/- {r_sum['mean_device_reward']['std']:.4f}")
    print(f"  Q-Learning avg latency (ms)   : {q_sum['average_latency_ms']['mean']:.2f}")
    print(f"  Q-Learning avg energy (J)     : {q_sum['average_energy_j']['mean']:.4f}")
    print(f"  Q-Learning violation rate     : {q_sum['deadline_violation_rate']['mean']:.4f}")
    print(f"  Q-Learning edge utilization   : {q_sum['edge_utilization']['mean']:.4f}")


if __name__ == "__main__":
    main()
