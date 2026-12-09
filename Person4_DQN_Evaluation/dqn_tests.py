"""Comprehensive unit and integration tests for Multi-Agent DQN.

Run from the project root:
    python -m unittest dqn_tests -v
"""
from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from agents.agent import Agent, Transition
from agents.multi_agent_system import MultiAgentSystem
from dqn import (
    DQNConfig,
    DQNNetwork,
    DQNPolicy,
    ReplayBuffer,
    create_dqn_system,
    load_dqn_checkpoint,
    save_dqn_checkpoint,
)
from environment.config import (
    DEFAULT_CONFIG,
    NUM_ACTIONS,
    OBSERVATION_DIM,
    OBSERVATION_FEATURES,
    OffloadAction,
    SimulationConfig,
)
from environment.environment import EdgeComputingEnvironment


def make_sample_state(offset: float = 0.0) -> np.ndarray:
    """Create a valid 9-dimensional continuous state vector."""
    base = np.array([1.5, 0.8, 500.0, 0.95, 2.0, 0.25, 10.0, 20.0, 40.0], dtype=np.float32)
    return base + np.float32(offset)


def make_sample_observation(offset: float = 0.0) -> dict[str, float]:
    """Create a valid 9-feature observation dictionary."""
    vec = make_sample_state(offset)
    return {name: float(vec[idx]) for idx, name in enumerate(OBSERVATION_FEATURES)}


class TestDQNNetwork(unittest.TestCase):
    def test_input_output_dimensions_and_action_count(self):
        net = DQNNetwork(state_dim=OBSERVATION_DIM, action_dim=NUM_ACTIONS, hidden_dims=(64, 32))
        single = torch.randn(OBSERVATION_DIM)
        out_single = net(single)
        self.assertEqual(out_single.shape, (1, NUM_ACTIONS))

        batch = torch.randn(16, OBSERVATION_DIM)
        out_batch = net(batch)
        self.assertEqual(out_batch.shape, (16, NUM_ACTIONS))
        self.assertEqual(out_batch.shape[1], 3)

    def test_configurable_hidden_layers(self):
        net = DQNNetwork(hidden_dims=(128, 128))
        linear_layers = [m for m in net.network if isinstance(m, torch.nn.Linear)]
        self.assertEqual(len(linear_layers), 3)
        self.assertEqual(linear_layers[0].in_features, OBSERVATION_DIM)
        self.assertEqual(linear_layers[0].out_features, 128)
        self.assertEqual(linear_layers[1].in_features, 128)
        self.assertEqual(linear_layers[1].out_features, 128)
        self.assertEqual(linear_layers[2].in_features, 128)
        self.assertEqual(linear_layers[2].out_features, NUM_ACTIONS)


class TestReplayBuffer(unittest.TestCase):
    def test_storage_and_capacity_eviction(self):
        buf = ReplayBuffer(capacity=3, seed=42)
        for i in range(5):
            buf.push(Transition(make_sample_state(i), i % NUM_ACTIONS, float(i), make_sample_state(i + 1), False))
        self.assertEqual(len(buf), 3)

    def test_sampling_shapes_and_insufficient_buffer(self):
        buf = ReplayBuffer(capacity=10, seed=42)
        self.assertFalse(buf.can_sample(4))
        with self.assertRaises(ValueError):
            buf.sample(4)

        for i in range(6):
            buf.add(make_sample_state(i), i % NUM_ACTIONS, float(i), make_sample_state(i + 1), i == 5)

        self.assertTrue(buf.can_sample(4))
        states, actions, rewards, next_states, dones = buf.sample(4)
        self.assertEqual(states.shape, (4, OBSERVATION_DIM))
        self.assertEqual(actions.shape, (4,))
        self.assertEqual(rewards.shape, (4,))
        self.assertEqual(next_states.shape, (4, OBSERVATION_DIM))
        self.assertEqual(dones.shape, (4,))
        self.assertEqual(actions.dtype, torch.int64)
        self.assertEqual(states.dtype, torch.float32)


class TestDQNPolicy(unittest.TestCase):
    def test_target_network_initializes_identically_to_online(self):
        policy = DQNPolicy(agent_id=0, seed=7)
        for p_online, p_target in zip(
            policy.online_network.parameters(),
            policy.target_network.parameters(),
        ):
            self.assertTrue(torch.equal(p_online, p_target))

    def test_epsilon_greedy_exploration_and_greedy_exploitation(self):
        cfg = DQNConfig(epsilon_start=1.0, epsilon_min=0.05)
        policy = DQNPolicy(agent_id=0, config=cfg, seed=123)
        state = make_sample_state()

        # With epsilon=1.0 and explore=True, all 3 actions should appear over many draws
        actions_explore = {policy.select_action(state, explore=True) for _ in range(100)}
        self.assertEqual(actions_explore, {0, 1, 2})

        # With explore=False, action is deterministic and matches argmax(Q)
        expected_greedy = int(np.argmax(policy.get_q_values(state)))
        actions_greedy = {policy.select_action(state, explore=False) for _ in range(20)}
        self.assertEqual(actions_greedy, {expected_greedy})
        self.assertIn(expected_greedy, {int(OffloadAction.LOCAL), int(OffloadAction.EDGE), int(OffloadAction.CLOUD)})

    def test_bellman_target_and_terminal_transition_handling(self):
        cfg = DQNConfig(gamma=0.9)
        policy = DQNPolicy(agent_id=0, config=cfg, seed=42)
        next_states = torch.tensor(
            np.stack([make_sample_state(0.1), make_sample_state(0.2)]),
            dtype=torch.float32,
            device=policy.device,
        )
        rewards = torch.tensor([2.5, -1.25], dtype=torch.float32, device=policy.device)
        dones = torch.tensor([0.0, 1.0], dtype=torch.float32, device=policy.device)

        targets = policy.compute_bellman_targets(rewards, next_states, dones)
        with torch.no_grad():
            expected_non_terminal = 2.5 + 0.9 * policy.target_network(next_states[0:1]).max(dim=1).values.item()
        self.assertAlmostEqual(targets[0].item(), expected_non_terminal, places=5)
        self.assertAlmostEqual(targets[1].item(), -1.25, places=5)

    def test_gradient_updates_and_periodic_target_sync(self):
        cfg = DQNConfig(
            buffer_capacity=100,
            batch_size=8,
            target_update_freq=3,
            train_every_n_steps=1,
            learning_rate=0.01,
        )
        policy = DQNPolicy(agent_id=0, config=cfg, seed=99)

        initial_online = [p.clone().detach() for p in policy.online_network.parameters()]
        initial_target = [p.clone().detach() for p in policy.target_network.parameters()]

        # Push 7 transitions -> insufficient for batch_size=8, no gradient update yet
        for i in range(7):
            loss = policy.update(
                Transition(make_sample_state(i * 0.1), i % 3, 1.0, make_sample_state((i + 1) * 0.1), False)
            )
            self.assertIsNone(loss)
        self.assertEqual(policy.training_steps, 0)

        # 8th and 9th transitions trigger 2 gradient updates (target still frozen)
        for i in range(7, 9):
            loss = policy.update(
                Transition(make_sample_state(i * 0.1), i % 3, 1.0, make_sample_state((i + 1) * 0.1), False)
            )
            self.assertIsNotNone(loss)
        self.assertEqual(policy.training_steps, 2)

        online_changed = any(
            not torch.equal(p0, p1)
            for p0, p1 in zip(initial_online, policy.online_network.parameters())
        )
        self.assertTrue(online_changed)

        # Target network must still match initial weights before 3rd update
        for p0, pt in zip(initial_target, policy.target_network.parameters()):
            self.assertTrue(torch.equal(p0, pt))

        # 3rd training update triggers target network sync
        policy.update(Transition(make_sample_state(1.0), 1, 0.5, make_sample_state(1.1), True))
        self.assertEqual(policy.training_steps, 3)
        for po, pt in zip(policy.online_network.parameters(), policy.target_network.parameters()):
            self.assertTrue(torch.equal(po, pt))

    def test_checkpoint_save_and_load_preserves_q_values_and_epsilon(self):
        cfg = DQNConfig(batch_size=4, buffer_capacity=20)
        system, policies = create_dqn_system(num_agents=5, config=cfg, seed=42)
        del system
        policies[0].epsilon = 0.25
        sample_state = make_sample_state()
        q_before = policies[0].get_q_values(sample_state)

        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt_path = Path(tmpdir) / "dqn_test.pt"
            save_dqn_checkpoint(policies, ckpt_path, metadata={"test": True})
            loaded = load_dqn_checkpoint(ckpt_path, device="cpu")

        self.assertEqual(len(loaded), 5)
        self.assertAlmostEqual(loaded[0].epsilon, 0.25)
        np.testing.assert_allclose(loaded[0].get_q_values(sample_state), q_before, atol=1e-6)


class TestDQNIntegration(unittest.TestCase):
    def test_single_agent_integration(self):
        cfg = DQNConfig(batch_size=4, buffer_capacity=50)
        policy = DQNPolicy(agent_id=0, config=cfg, seed=11)
        agent = Agent(agent_id=0, policy=policy, explore=True)

        obs = make_sample_observation()
        action = agent.act(obs)
        self.assertIn(action, {0, 1, 2})

        transition = agent.receive_feedback(1.25, make_sample_observation(0.1), done=False)
        self.assertEqual(len(policy.replay_buffer), 1)
        self.assertEqual(transition.action, action)
        self.assertAlmostEqual(agent.cumulative_reward, 1.25)

    def test_multi_agent_system_short_training_episode(self):
        sim_cfg = SimulationConfig(num_devices=5, max_steps_per_episode=20, random_seed=42)
        env = EdgeComputingEnvironment(sim_cfg)
        dqn_cfg = DQNConfig(
            batch_size=8,
            buffer_capacity=200,
            target_update_freq=5,
            train_every_n_steps=1,
        )
        system, policies = create_dqn_system(num_agents=5, config=dqn_cfg, seed=42, explore=True)

        log = system.run_episode(env, seed=42)
        summary = log.summary()
        self.assertEqual(int(summary["steps"]), 20)
        self.assertTrue(np.isfinite(summary["cumulative_reward"]))

        for agent_id, policy in policies.items():
            self.assertEqual(len(policy.replay_buffer), 20)
            self.assertEqual(policy.training_steps, 20 - dqn_cfg.batch_size + 1)
            self.assertEqual(policy.agent_id, agent_id)


if __name__ == "__main__":
    unittest.main()
