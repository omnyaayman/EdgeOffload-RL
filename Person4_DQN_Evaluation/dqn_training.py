"""Reproducible training pipeline for Multi-Agent DQN in Edge Computing.

Run from the project root:
    python dqn_training.py
"""
from __future__ import annotations

import argparse
import csv
from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
import time
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from agents.multi_agent_system import EpisodeLog, MultiAgentSystem
from dqn import (
    DQNConfig,
    DQNPolicy,
    create_dqn_system,
    save_dqn_checkpoint,
    set_global_seeds,
)
from environment.config import (
    DEFAULT_CONFIG,
    NUM_ACTIONS,
    OffloadAction,
    RANDOM_SEED,
    SimulationConfig,
)
from environment.environment import EdgeComputingEnvironment


@dataclass(frozen=True)
class DQNTrainingConfig:
    """Configuration for Multi-Agent DQN training."""

    num_episodes: int = 2500
    seed: int = RANDOM_SEED
    rolling_window: int = 50
    dqn: DQNConfig = field(
        default_factory=lambda: DQNConfig(
            hidden_dims=(128, 128),
            learning_rate=0.001,
            gamma=0.95,
            epsilon_start=1.0,
            epsilon_min=0.05,
            epsilon_decay=0.998,
            buffer_capacity=10000,
            batch_size=64,
            target_update_freq=100,
            train_every_n_steps=5,
            max_grad_norm=10.0,
            loss_type="smooth_l1",
        )
    )

    def to_dict(self) -> dict[str, Any]:
        return {
            "num_episodes": self.num_episodes,
            "seed": self.seed,
            "rolling_window": self.rolling_window,
            "dqn": self.dqn.to_dict(),
        }


def rolling_mean(values: list[float] | np.ndarray, window: int) -> np.ndarray:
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


def _summarize_episode(
    episode: int,
    log: EpisodeLog,
    policies: dict[int, DQNPolicy],
) -> dict[str, float]:
    """Extract episode metrics and agent statistics from an ``EpisodeLog``."""
    summary = log.summary()
    action_counts = np.zeros(NUM_ACTIONS, dtype=np.int64)
    for step in log.steps:
        for action in step.actions.values():
            action_counts[int(action)] += 1
    total_actions = max(1, int(np.sum(action_counts)))

    mean_loss = float(np.mean([p.pop_episode_mean_loss() for p in policies.values()]))
    current_epsilon = float(np.mean([p.epsilon for p in policies.values()]))
    num_devices = len(policies)

    return {
        "episode": float(episode),
        "mean_device_reward": float(summary["cumulative_reward"] / num_devices),
        "total_episode_reward": float(summary["cumulative_reward"]),
        "mean_loss": mean_loss,
        "average_latency_ms": float(summary["average_latency_ms"]),
        "average_energy_j": float(summary["average_energy_j"]),
        "episode_total_energy_j": float(summary["total_energy_j"]),
        "deadline_violation_rate": float(summary["deadline_violation_rate"]),
        "edge_utilization": float(summary["average_edge_utilization"]),
        "epsilon": current_epsilon,
        "local_action_rate": float(action_counts[OffloadAction.LOCAL] / total_actions),
        "edge_action_rate": float(action_counts[OffloadAction.EDGE] / total_actions),
        "cloud_action_rate": float(action_counts[OffloadAction.CLOUD] / total_actions),
    }


def train_dqn(
    sim_config: SimulationConfig = DEFAULT_CONFIG,
    train_config: DQNTrainingConfig | None = None,
    log_interval: int = 250,
) -> tuple[MultiAgentSystem, dict[int, DQNPolicy], list[dict[str, float]]]:
    """Train five independent DQN agents in the shared Edge Computing environment."""
    cfg = train_config if train_config is not None else DQNTrainingConfig()
    set_global_seeds(cfg.seed)

    env = EdgeComputingEnvironment(sim_config)
    system, policies = create_dqn_system(
        num_agents=env.num_devices,
        config=cfg.dqn,
        seed=cfg.seed,
        explore=True,
    )

    history: list[dict[str, float]] = []
    start_time = time.perf_counter()

    for episode in range(1, cfg.num_episodes + 1):
        log = system.run_episode(env, seed=cfg.seed + episode - 1)
        record = _summarize_episode(episode, log, policies)
        history.append(record)

        for policy in policies.values():
            policy.decay_epsilon()

        if log_interval > 0 and (episode % log_interval == 0 or episode == 1 or episode == cfg.num_episodes):
            elapsed = time.perf_counter() - start_time
            recent = history[-min(50, len(history)):]
            recent_reward = float(np.mean([r["total_episode_reward"] for r in recent]))
            recent_loss = float(np.mean([r["mean_loss"] for r in recent]))
            print(
                f"Episode {episode:4d}/{cfg.num_episodes} | "
                f"TotalReward(avg50)={recent_reward:7.2f} | "
                f"Loss(avg50)={recent_loss:6.4f} | "
                f"Eps={record['epsilon']:.3f} | "
                f"Elapsed={elapsed:6.1f}s"
            )

    return system, policies, history


def save_training_history_csv(history: list[dict[str, float]], filepath: Path) -> Path:
    """Write episode-level DQN training history to CSV."""
    filepath.parent.mkdir(parents=True, exist_ok=True)
    if not history:
        raise ValueError("Cannot write empty training history.")
    fieldnames = list(history[0].keys())
    with filepath.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(history)
    return filepath


def plot_dqn_learning_curve(
    history: list[dict[str, float]],
    output_path: Path,
    rolling_window: int = 50,
) -> Path:
    """Generate and save DQN training reward and loss progression curves."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    episodes = np.array([row["episode"] for row in history], dtype=np.int64)
    rewards = np.array([row["total_episode_reward"] for row in history], dtype=np.float64)
    losses = np.array([row["mean_loss"] for row in history], dtype=np.float64)

    smoothed_rewards = rolling_mean(rewards, rolling_window)
    smoothed_losses = rolling_mean(losses, rolling_window)

    fig, axes = plt.subplots(2, 1, figsize=(11, 8), sharex=True)

    # Top subplot: Episode rewards & smoothed progression
    axes[0].plot(episodes, rewards, color="#93C5FD", alpha=0.45, linewidth=0.9, label="Episode Total Reward")
    axes[0].plot(
        episodes,
        smoothed_rewards,
        color="#1D4ED8",
        linewidth=2.2,
        label=f"Smoothed Reward ({rolling_window}-ep MA)",
    )
    axes[0].set_ylabel("Total Episode Reward")
    axes[0].set_title("Multi-Agent DQN Training Progression (5 Independent Devices)")
    axes[0].grid(True, linestyle="--", alpha=0.35)
    axes[0].legend(loc="lower right")

    # Bottom subplot: Training loss
    axes[1].plot(episodes, losses, color="#FCA5A5", alpha=0.45, linewidth=0.9, label="Episode Mean Loss")
    axes[1].plot(
        episodes,
        smoothed_losses,
        color="#B91C1C",
        linewidth=2.2,
        label=f"Smoothed Loss ({rolling_window}-ep MA)",
    )
    axes[1].set_xlabel("Training Episode")
    axes[1].set_ylabel("Smooth L1 Loss")
    axes[1].grid(True, linestyle="--", alpha=0.35)
    axes[1].legend(loc="upper right")

    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)
    return output_path


def save_training_artifacts(
    policies: dict[int, DQNPolicy],
    history: list[dict[str, float]],
    sim_config: SimulationConfig,
    train_config: DQNTrainingConfig,
    base_dir: Path,
) -> dict[str, Path]:
    """Persist DQN checkpoints, config JSON, training history CSV, and learning curve."""
    models_dir = base_dir / "models"
    results_dir = base_dir / "results"
    models_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    ckpt_path = save_dqn_checkpoint(
        policies,
        models_dir / "dqn_agents.pt",
        metadata={
            "num_episodes": train_config.num_episodes,
            "seed": train_config.seed,
        },
    )

    config_payload = {
        "training": train_config.to_dict(),
        "simulation": asdict(sim_config),
        "final_epsilon": float(np.mean([p.epsilon for p in policies.values()])),
        "total_training_steps": {
            str(agent_id): int(p.training_steps) for agent_id, p in sorted(policies.items())
        },
    }
    config_path = models_dir / "dqn_training_config.json"
    config_path.write_text(json.dumps(config_payload, indent=2), encoding="utf-8")

    csv_path = save_training_history_csv(history, results_dir / "dqn_training_results.csv")
    curve_path = plot_dqn_learning_curve(
        history,
        results_dir / "dqn_learning_curve.png",
        rolling_window=train_config.rolling_window,
    )

    return {
        "checkpoint": ckpt_path,
        "config": config_path,
        "history_csv": csv_path,
        "learning_curve": curve_path,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train Multi-Agent DQN for Edge Task Offloading.")
    parser.add_argument("--episodes", type=int, default=2500, help="Number of training episodes.")
    parser.add_argument("--seed", type=int, default=RANDOM_SEED, help="Random seed.")
    parser.add_argument("--lr", type=float, default=0.001, help="Adam learning rate.")
    parser.add_argument("--gamma", type=float, default=0.95, help="Discount factor.")
    parser.add_argument("--train-every", type=int, default=5, help="Gradient update cadence in steps.")
    parser.add_argument("--target-update", type=int, default=100, help="Target network sync frequency (updates).")
    parser.add_argument("--log-interval", type=int, default=250, help="Progress print interval.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    dqn_cfg = DQNConfig(
        learning_rate=args.lr,
        gamma=args.gamma,
        train_every_n_steps=args.train_every,
        target_update_freq=args.target_update,
    )
    train_cfg = DQNTrainingConfig(
        num_episodes=args.episodes,
        seed=args.seed,
        dqn=dqn_cfg,
    )
    _, policies, history = train_dqn(
        sim_config=DEFAULT_CONFIG,
        train_config=train_cfg,
        log_interval=args.log_interval,
    )
    artifacts = save_training_artifacts(
        policies=policies,
        history=history,
        sim_config=DEFAULT_CONFIG,
        train_config=train_cfg,
        base_dir=Path(__file__).resolve().parent,
    )
    print("Saved DQN training artifacts:")
    for name, path in artifacts.items():
        print(f"  {name}: {path}")


if __name__ == "__main__":
    main()
