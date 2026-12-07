import unittest
from dataclasses import replace
import numpy as np
from environment.config import DEFAULT_CONFIG, OBSERVATION_FEATURES
from environment.environment import EdgeComputingEnvironment

class TestEdgeComputingEnvironment(unittest.TestCase):
    def setUp(self):
        self.env = EdgeComputingEnvironment()
        self.observations, _ = self.env.reset(seed=42)

    def test_reset_creates_five_devices(self):
        self.assertEqual(len(self.observations), 5)

    def test_observation_feature_order(self):
        for obs in self.observations.values():
            self.assertEqual(tuple(obs.keys()), OBSERVATION_FEATURES)

    def test_observations_are_finite(self):
        for obs in self.observations.values():
            for value in obs.values():
                self.assertTrue(np.isfinite(value))

    def test_reset_is_reproducible(self):
        first, _ = self.env.reset(seed=123)
        second, _ = self.env.reset(seed=123)
        self.assertEqual(first, second)

    def test_rewards_for_all_devices(self):
        _, rewards, _, _, _ = self.env.step({i: i % 3 for i in range(5)})
        self.assertEqual(set(rewards), set(range(5)))

    def test_required_metrics(self):
        _, _, _, _, info = self.env.step({i: i % 3 for i in range(5)})
        required = {"average_latency_ms", "total_energy_j", "average_energy_j",
                    "deadline_violation_rate", "edge_utilization", "edge_tasks_count"}
        self.assertTrue(required.issubset(info["metrics"]))
        for value in info["metrics"].values():
            self.assertTrue(np.isfinite(value))

    def test_invalid_action(self):
        with self.assertRaises(ValueError):
            self.env.step({0: 7, 1: 0, 2: 0, 3: 0, 4: 0})

    def test_missing_action(self):
        with self.assertRaises(ValueError):
            self.env.step({0: 0, 1: 1})

    def test_edge_utilization_matches_configured_window_formula(self):
        config = DEFAULT_CONFIG
        env = EdgeComputingEnvironment(config)
        env.reset(seed=42)
        expected_work = sum(task["cpu_cycles_giga"] for task in env.tasks)
        expected = min(
            config.edge.max_load_fraction,
            config.edge.initial_load_fraction
            + expected_work / (
                config.edge.cpu_capacity_gcycles_per_s
                * config.edge.measurement_window_s
            ),
        )
        _, _, _, _, info = env.step({i: 1 for i in range(env.num_devices)})
        self.assertAlmostEqual(info["metrics"]["edge_utilization"], expected, places=12)

    def test_edge_utilization_stays_at_background_when_no_edge_tasks(self):
        _, _, _, _, info = self.env.step({i: 0 for i in range(self.env.num_devices)})
        self.assertAlmostEqual(
            info["metrics"]["edge_utilization"],
            DEFAULT_CONFIG.edge.initial_load_fraction,
            places=12,
        )

    def test_edge_utilization_is_capped_at_capacity(self):
        config = replace(
            DEFAULT_CONFIG,
            edge=replace(
                DEFAULT_CONFIG.edge,
                cpu_capacity_gcycles_per_s=0.1,
                measurement_window_s=0.01,
            ),
        )
        env = EdgeComputingEnvironment(config)
        env.reset(seed=42)
        _, _, _, _, info = env.step({i: 1 for i in range(env.num_devices)})
        self.assertEqual(info["metrics"]["edge_utilization"], config.edge.max_load_fraction)

    def test_invalid_edge_measurement_window(self):
        config = replace(
            DEFAULT_CONFIG,
            edge=replace(DEFAULT_CONFIG.edge, measurement_window_s=0.0),
        )
        with self.assertRaises(ValueError):
            EdgeComputingEnvironment(config)

    def test_edge_competition(self):
        one, many = EdgeComputingEnvironment(), EdgeComputingEnvironment()
        one.reset(seed=42)
        many.reset(seed=42)
        result_one = one.step({0: 1, 1: 0, 2: 0, 3: 0, 4: 0})
        result_many = many.step({i: 1 for i in range(5)})
        self.assertGreaterEqual(
            result_many[4]["metrics"]["edge_utilization"],
            result_one[4]["metrics"]["edge_utilization"])
        self.assertGreater(
            result_many[4]["per_device"][0]["latency_ms"],
            result_one[4]["per_device"][0]["latency_ms"])

    def test_episode_truncation(self):
        config = replace(DEFAULT_CONFIG, max_steps_per_episode=2)
        env = EdgeComputingEnvironment(config)
        env.reset(seed=42)
        actions = {i: 0 for i in range(5)}
        self.assertFalse(env.step(actions)[3])
        self.assertTrue(env.step(actions)[3])

    def test_battery_decreases(self):
        initial = self.env.battery.copy()
        self.env.step({i: 0 for i in range(5)})
        self.assertTrue(np.all(self.env.battery <= initial))

if __name__ == "__main__":
    unittest.main(verbosity=2)
