"""Comprehensive unit and integration tests for Multi-Agent Q-Learning."""
from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from algorithms.env_compat import load_environment_modules
from algorithms.q_learning import (
    DiscretizationConfig,
    MultiAgentQLearningCoordinator,
    QLearningAgent,
    QLearningConfig,
    StateDiscretizer,
    default_feature_bin_edges,
    load_agents,
    save_agents,
)
from training.q_learning_training import (
    TrainingConfig,
    evaluate_q_learning,
    evaluate_random_baseline,
    run_full_pipeline,
    train_q_learning,
)

_config_mod, _env_mod = load_environment_modules()
DEFAULT_CONFIG = _config_mod.DEFAULT_CONFIG
OBSERVATION_FEATURES = _config_mod.OBSERVATION_FEATURES
OffloadAction = _config_mod.OffloadAction
EdgeComputingEnvironment = _env_mod.EdgeComputingEnvironment


def _make_observation(**overrides: float) -> dict[str, float]:
    obs = {
        "task_size_mb": 1.5,
        "cpu_cycles_giga": 1.0,
        "deadline_ms": 500.0,
        "battery_fraction": 0.95,
        "local_cpu_ghz": 2.0,
        "edge_load_fraction": 0.25,
        "edge_network_latency_ms": 10.0,
        "uplink_bandwidth_mbps": 20.0,
        "cloud_extra_latency_ms": 40.0,
    }
    obs.update(overrides)
    return obs


class TestStateDiscretization(unittest.TestCase):
    def setUp(self) -> None:
        self.discretizer = StateDiscretizer()

    def test_discretization_output_length_and_type(self) -> None:
        obs = _make_observation()
        state = self.discretizer.discretize(obs)
        self.assertIsInstance(state, tuple)
        self.assertEqual(len(state), len(OBSERVATION_FEATURES))
        self.assertTrue(all(isinstance(idx, int) for idx in state))

    def test_boundary_values_and_edges(self) -> None:
        edges = default_feature_bin_edges()
        # task_size_mb edges: (0.9, 1.4, 2.0, 3.0, 4.0) -> 6 bins [0..5]
        self.assertEqual(self.discretizer.discretize_feature("task_size_mb", 0.0), 0)
        self.assertEqual(self.discretizer.discretize_feature("task_size_mb", 0.8999), 0)
        self.assertEqual(self.discretizer.discretize_feature("task_size_mb", 0.9), 1)
        self.assertEqual(self.discretizer.discretize_feature("task_size_mb", 4.0), 5)
        self.assertEqual(self.discretizer.discretize_feature("task_size_mb", 100.0), 5)
        self.assertEqual(
            self.discretizer.discretize_feature("task_size_mb", float("-inf")), 0
        )
        self.assertEqual(
            self.discretizer.discretize_feature("task_size_mb", float("inf")),
            len(edges["task_size_mb"]),
        )

    def test_invalid_inputs_raise_errors(self) -> None:
        with self.assertRaises(ValueError):
            self.discretizer.discretize_feature("task_size_mb", float("nan"))

        incomplete = _make_observation()
        del incomplete["deadline_ms"]
        with self.assertRaises(KeyError):
            self.discretizer.discretize(incomplete)

        bad_edges = default_feature_bin_edges()
        bad_edges["task_size_mb"] = (2.0, 1.0)
        with self.assertRaises(ValueError):
            DiscretizationConfig(bin_edges=bad_edges)

    def test_discretization_is_consistent_across_calls(self) -> None:
        obs = _make_observation(task_size_mb=1.4, cpu_cycles_giga=0.85, deadline_ms=425.0)
        s1 = self.discretizer.discretize(obs)
        s2 = StateDiscretizer(self.discretizer.config).discretize(obs)
        self.assertEqual(s1, s2)


class TestQLearningAgent(unittest.TestCase):
    def test_q_table_initialization_sparse_and_non_mutating_read(self) -> None:
        cfg = QLearningConfig(initial_q_value=0.25)
        agent = QLearningAgent(agent_id=0, config=cfg, seed=7)
        self.assertEqual(agent.num_states_visited(), 0)

        obs = _make_observation()
        q_vals = agent.get_q_values(obs)
        np.testing.assert_allclose(q_vals, np.array([0.25, 0.25, 0.25]))
        # Read-only lookup must not insert unseen states
        self.assertEqual(agent.num_states_visited(), 0)

    def test_action_selection_greedy_and_exploratory(self) -> None:
        cfg = QLearningConfig(epsilon_start=1.0, epsilon_min=0.0, epsilon_decay=0.5)
        agent = QLearningAgent(agent_id=0, config=cfg, seed=42)
        state = agent.discretize_state(_make_observation())

        # Force distinct Q-values
        agent.q_table[state] = np.array([-1.0, 2.5, 0.5], dtype=np.float64)

        # Greedy (explore=False) must always select EDGE (1)
        for _ in range(20):
            self.assertEqual(agent.select_action(state, explore=False), OffloadAction.EDGE)

        # Pure exploration (epsilon=1.0, explore=True) should visit all 3 actions
        sampled = {agent.select_action(state, explore=True) for _ in range(100)}
        self.assertEqual(sampled, {0, 1, 2})

        # Epsilon decay down to floor
        agent.decay_epsilon()
        self.assertAlmostEqual(agent.epsilon, 0.5)
        agent.decay_epsilon()
        self.assertAlmostEqual(agent.epsilon, 0.25)

    def test_epsilon_min_floor_is_respected(self) -> None:
        cfg = QLearningConfig(epsilon_start=0.2, epsilon_min=0.05, epsilon_decay=0.1)
        agent = QLearningAgent(config=cfg, seed=1)
        agent.decay_epsilon()
        self.assertAlmostEqual(agent.epsilon, 0.05)
        agent.decay_epsilon()
        self.assertAlmostEqual(agent.epsilon, 0.05)

    def test_q_value_bellman_update(self) -> None:
        cfg = QLearningConfig(learning_rate=0.2, discount_factor=0.9, initial_q_value=0.0)
        agent = QLearningAgent(config=cfg, seed=1)
        s = (0, 0, 0, 2, 1, 0, 0, 1, 1)
        s_next = (1, 1, 1, 2, 1, 0, 0, 1, 1)
        agent.q_table[s] = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        agent.q_table[s_next] = np.array([0.5, 2.0, -1.0], dtype=np.float64)

        # Target = r + gamma * max(Q(s')) = 1.5 + 0.9 * 2.0 = 3.3
        # New Q(s, 0) = 1.0 + 0.2 * (3.3 - 1.0) = 1.46
        td_error = agent.update(s, action=0, reward=1.5, next_state_or_obs=s_next, done=False)
        self.assertAlmostEqual(td_error, 2.3, places=10)
        self.assertAlmostEqual(agent.get_q_values(s)[0], 1.46, places=10)

    def test_terminal_state_does_not_bootstrap(self) -> None:
        cfg = QLearningConfig(learning_rate=0.5, discount_factor=0.95, initial_q_value=0.0)
        agent = QLearningAgent(config=cfg, seed=1)
        s = (0, 0, 0, 2, 1, 0, 0, 1, 1)
        s_next = (1, 1, 1, 2, 1, 0, 0, 1, 1)
        agent.q_table[s_next] = np.array([100.0, 200.0, 300.0], dtype=np.float64)

        # With done=True, target must be exactly reward (2.0), ignoring 300.0 in s_next
        td_error = agent.update(s, action=2, reward=2.0, next_state_or_obs=s_next, done=True)
        self.assertAlmostEqual(td_error, 2.0, places=10)
        self.assertAlmostEqual(agent.get_q_values(s)[2], 1.0, places=10)

    def test_save_and_load_agents(self) -> None:
        coordinator = MultiAgentQLearningCoordinator(num_agents=5, seed=42)
        obs = _make_observation()
        next_obs = _make_observation(task_size_mb=3.5)
        for i, agent in coordinator.agents.items():
            agent.update(obs, action=i % 3, reward=0.5 + i * 0.1, next_state_or_obs=next_obs, done=False)
            agent.decay_epsilon()

        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "q_tables.pkl"
            save_agents(coordinator.agents, path)
            loaded = load_agents(path)

            self.assertEqual(set(loaded.keys()), {0, 1, 2, 3, 4})
            for i in range(5):
                np.testing.assert_allclose(
                    loaded[i].get_q_values(obs),
                    coordinator.agents[i].get_q_values(obs),
                )
                self.assertAlmostEqual(loaded[i].epsilon, coordinator.agents[i].epsilon)
                self.assertEqual(loaded[i].discretizer.config, coordinator.agents[i].discretizer.config)


class TestMultiDeviceIntegrationAndPipeline(unittest.TestCase):
    def test_five_independent_agents_with_shared_environment(self) -> None:
        env = EdgeComputingEnvironment(DEFAULT_CONFIG)
        coordinator = MultiAgentQLearningCoordinator(num_agents=env.num_devices, seed=42)
        obs, _ = env.reset(seed=42)
        actions = coordinator.select_actions(obs, explore=True)
        self.assertEqual(set(actions.keys()), {0, 1, 2, 3, 4})
        self.assertTrue(all(a in {0, 1, 2} for a in actions.values()))

        next_obs, rewards, terminated, truncated, info = env.step(actions)
        coordinator.update_all(obs, actions, rewards, next_obs, done=bool(terminated))
        self.assertFalse(terminated)
        self.assertFalse(truncated)
        self.assertIn("edge_utilization", info["metrics"])
        for i in range(5):
            self.assertGreaterEqual(coordinator.agents[i].num_states_visited(), 1)

    def test_training_and_evaluation_execution_and_reproducibility(self) -> None:
        t_cfg = TrainingConfig(
            num_episodes=15,
            eval_episodes=5,
            seed=42,
            eval_seed_base=5000,
            rolling_window=5,
        )
        coord1, hist1 = train_q_learning(DEFAULT_CONFIG, t_cfg)
        coord2, hist2 = train_q_learning(DEFAULT_CONFIG, t_cfg)

        self.assertEqual(len(hist1), 15)
        self.assertEqual(hist1, hist2)

        for i in range(5):
            self.assertEqual(coord1.agents[i].q_table.keys(), coord2.agents[i].q_table.keys())

        # Evaluation must not alter epsilon or Q-table state count
        eps_before = [a.epsilon for a in coord1.agents.values()]
        states_before = [a.num_states_visited() for a in coord1.agents.values()]
        eval_rows, eval_summary = evaluate_q_learning(
            coord1, DEFAULT_CONFIG, num_episodes=5, eval_seed_base=5000
        )
        rand_rows, rand_summary = evaluate_random_baseline(
            DEFAULT_CONFIG, num_episodes=5, eval_seed_base=5000
        )
        self.assertEqual(len(eval_rows), 5)
        self.assertEqual(len(rand_rows), 5)
        self.assertEqual([a.epsilon for a in coord1.agents.values()], eps_before)
        self.assertEqual([a.num_states_visited() for a in coord1.agents.values()], states_before)
        self.assertIn("mean_device_reward", eval_summary)
        self.assertIn("mean_device_reward", rand_summary)

    def test_full_pipeline_creates_all_artifacts(self) -> None:
        t_cfg = TrainingConfig(
            num_episodes=10,
            eval_episodes=4,
            seed=42,
            eval_seed_base=7000,
            rolling_window=3,
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            outputs = run_full_pipeline(
                project_root=tmpdir,
                sim_config=DEFAULT_CONFIG,
                train_config=t_cfg,
            )
            for key in (
                "train_csv",
                "plot",
                "q_tables",
                "training_config",
                "evaluation_csv",
                "evaluation_summary",
            ):
                self.assertTrue(Path(outputs[key]).is_file(), f"Missing output {key}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
