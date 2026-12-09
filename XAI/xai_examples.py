
from pathlib import Path
import sys

import numpy as np
import pandas as pd

# Add project root to Python path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from Person4_DQN_Evaluation.dqn import load_dqn_checkpoint
from environment.config import OBSERVATION_FEATURES, ACTION_NAMES
from environment.environment import EdgeComputingEnvironment


# Paths
CHECKPOINT_PATH = (
    PROJECT_ROOT
    / "Person4_DQN_Evaluation"
    / "models"
    / "dqn_agents.pt"
)

OUTPUT_PATH = Path(__file__).resolve().parent / "xai_decisions.csv"

# Reproducible collection settings
NUM_EPISODES = 10
START_SEED = 42


def collect_decisions():
    print("Loading trained DQN agents...")

    policies = load_dqn_checkpoint(
        CHECKPOINT_PATH,
        device="cpu"
    )

    env = EdgeComputingEnvironment()
    records = []

    print("Loaded agents:", list(policies.keys()))
    print("Collecting real environment decisions...")

    for episode in range(NUM_EPISODES):

        observations, _ = env.reset(
            seed=START_SEED + episode
        )

        done = False
        step_number = 0

        while not done:

            actions = {}
            states = {}
            q_values_by_device = {}

            # Get greedy decisions for all devices
            for device_id, policy in policies.items():

                observation = observations[device_id]

                state = np.array(
                    [observation[f] for f in OBSERVATION_FEATURES],
                    dtype=np.float32
                )

                q_values = policy.get_q_values(state)

                action = policy.select_action(
                    state,
                    explore=False
                )

                states[device_id] = state
                q_values_by_device[device_id] = q_values
                actions[device_id] = action

            # Execute all decisions in the environment
            next_observations, rewards, terminated, truncated, info = (
                env.step(actions)
            )

            # Save actual decisions and outcomes
            for device_id, action in actions.items():

                state = states[device_id]
                q_values = q_values_by_device[device_id]
                outcome = info["per_device"][device_id]

                row = {
                    "episode": episode + 1,
                    "step": step_number,
                    "device_id": device_id,
                }

                for index, feature in enumerate(OBSERVATION_FEATURES):
                    row[feature] = float(state[index])

                row.update({
                    "action": int(action),
                    "action_name": ACTION_NAMES[action],
                    "q_local": float(q_values[0]),
                    "q_edge": float(q_values[1]),
                    "q_cloud": float(q_values[2]),
                    "latency_ms": outcome["latency_ms"],
                    "energy_j": outcome["energy_j"],
                    "deadline_met": outcome["deadline_met"],
                    "deadline_violation": outcome["deadline_violation"],
                    "actual_edge_load": outcome["edge_load_fraction"],
                    "reward": outcome["reward"],
                })

                records.append(row)

            observations = next_observations
            step_number += 1
            done = terminated or truncated

        print(f"Episode {episode + 1}/{NUM_EPISODES} completed")

    # Save dataset
    df = pd.DataFrame(records)
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUTPUT_PATH, index=False)

    print("\nCollection completed!")
    print("Total decisions:", len(df))
    print("Saved to:", OUTPUT_PATH)

    print("\nAction distribution:")
    print(df["action_name"].value_counts())

    print("\nDataset preview:")
    print(df.head())


if __name__ == "__main__":
    collect_decisions()
