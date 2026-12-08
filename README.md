<div align="center">

![Animated project title](https://readme-typing-svg.demolab.com?font=Orbitron&weight=700&size=30&duration=2800&pause=900&color=35C8FF&center=true&vCenter=true&width=900&lines=EDGE+COMPUTING+%7C+REINFORCEMENT+LEARNING;INTELLIGENT+TASK+OFFLOADING;LOCAL+%E2%80%A2+EDGE+%E2%80%A2+CLOUD)

# Intelligent Task Offloading in Edge Computing Using Multi-Agent Reinforcement Learning

![Academic project](https://img.shields.io/badge/Project-Academic%20Research-111827?style=for-the-badge&logo=readthedocs&logoColor=35C8FF)
![Python](https://img.shields.io/badge/Python-3.13-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Reinforcement learning](https://img.shields.io/badge/Reinforcement%20Learning-Q--Learning%20%7C%20DQN-7C3AED?style=for-the-badge)
![Multi-agent](https://img.shields.io/badge/Architecture-Multi--Agent-06B6D4?style=for-the-badge)
![Explainable AI](https://img.shields.io/badge/Explainable%20AI-SHAP%20%7C%20LIME-EC4899?style=for-the-badge)
![In development](https://img.shields.io/badge/Status-In%20Development-F59E0B?style=for-the-badge)

**A simulation-driven framework for intelligent task placement across Local, Edge, and Cloud computing resources.**

</div>

---

## ✨ Project Overview

Edge devices often operate with limited processing power, battery
capacity, and network resources. Sending every task to the Cloud can
increase communication delay, while executing every task locally may
overload the device and consume its battery.

This project investigates an intelligent **task-offloading system** in
which task-generating devices choose where each task should execute:

-   **Local Device** --- execute on the originating device.
-   **Edge Server** --- offload to a nearby shared Edge resource.
-   **Cloud Server** --- offload to remote Cloud infrastructure.

The decision process considers task requirements and the current system
conditions. Reinforcement Learning methods are used to learn offloading
policies, while a Multi-Agent design models decisions made by multiple
devices sharing computing resources.

> **Project scope:** Phase 2 practical implementation of the approved
> Edge Computing Reinforcement Learning project. The integrated
> prototype is expected to connect simulation, agents, learning
> algorithms, evaluation, and explainability.

## 🎯 Project Objectives

-   Build a Python simulation of Local, Edge, and Cloud execution.
-   Model task size, CPU demand, battery level, Edge load, network
    latency, and deadlines.
-   Implement multiple agents that make offloading decisions.
-   Develop and train Q-Learning and Deep Q-Network (DQN) approaches.
-   Compare both approaches under comparable scenarios.
-   Evaluate reward, latency, energy consumption, deadline violations,
    and Edge resource utilization.
-   Use SHAP and LIME, where appropriate, to explain actual model
    decisions.
-   Demonstrate the complete workflow with reproducible examples and
    evidence.

## 🧠 System Architecture

```mermaid
flowchart LR
    A["Task-Generating Devices"] --> B["Shared Environment"]
    B --> C{"Offloading Decision"}
    C -->|0 · LOCAL| D["Local Device"]
    C -->|1 · EDGE| E["Shared Edge Server"]
    C -->|2 · CLOUD| F["Cloud Server"]
    D --> G["Execution Feedback"]
    E --> G
    F --> G
    G --> H["State / Reward / Metrics"]
    H --> I["Q-Learning"]
    H --> J["DQN"]
    I --> K["Policy Evaluation"]
    J --> K
    K --> L["SHAP / LIME Explanations"]
    L --> M["Results & Demonstration"]
```

### End-to-End Workflow

1.  Devices generate tasks with different computational and deadline
    requirements.
2.  The environment provides observations describing task and system
    conditions.
3.  Agents select Local, Edge, or Cloud execution.
4.  The environment simulates execution and shared-resource effects.
5.  Rewards and performance metrics are calculated.
6.  Q-Learning and DQN are trained and evaluated using agreed scenarios.
7.  XAI methods explain selected decisions using actual model inputs and
    predictions.

## 🔗 Shared Environment Contract

All team components must use one consistent definition of observations,
actions, rewards, and environment interaction. The shared contract is
maintained with the Person 1 environment/configuration files and the
team's integration guidelines.

### Observation Features

The current shared implementation contract defines the following feature
names and order:

    \# Feature                     Meaning
  ---- --------------------------- ------------------------------------
     1 `task_size_mb`              Task input size in MB
     2 `cpu_cycles_giga`           Required CPU cycles in giga-cycles
     3 `deadline_ms`               Task deadline in milliseconds
     4 `battery_fraction`          Remaining battery fraction
     5 `local_cpu_ghz`             Local device CPU frequency
     6 `edge_load_fraction`        Current Edge load fraction
     7 `edge_network_latency_ms`   Network latency to the Edge
     8 `uplink_bandwidth_mbps`     Uplink bandwidth in Mbps
     9 `cloud_extra_latency_ms`    Additional Cloud latency

**Important:** Keep the feature names and order synchronized with
`environment/config.py`. If the implementation changes, update this
table and notify every team member before merging.

### Action Encoding

    Action ID Execution destination
  ----------- -----------------------
          `0` `LOCAL`
          `1` `EDGE`
          `2` `CLOUD`

Do not change these IDs independently in an agent or algorithm.

### Reward and Environment API

The reward definition and its parameters must be read from the shared
configuration and environment implementation. Do not create a separate
reward formula inside individual agents.

The current environment interaction used by the Person 1 implementation
is:

```python
observations, info = env.reset(seed=42)

observations, rewards, terminated, truncated, info = env.step(actions)
```

The `actions` object must follow the device/action format implemented by
the shared environment. Check the actual method signatures in
`environment/environment.py` before integrating a new component.

## 📊 Evaluation Metrics

The team evaluation uses common test scenarios and reports:

  -----------------------------------------------------------------------
  Metric                              What it measures
  ----------------------------------- -----------------------------------
  Average Cumulative Reward           Overall quality of the learned
                                      decisions

  Average Latency (ms)                Time required to complete tasks

  Energy Consumption (J)              Device-side energy consumed under
                                      the environment model

  Deadline Violation Rate             Fraction of tasks that miss their
                                      deadlines

  Edge Resource Utilization           Estimated use of shared Edge
                                      computing capacity
  -----------------------------------------------------------------------

Comparisons between Q-Learning and DQN should use comparable scenarios,
test conditions, and recorded random seeds wherever possible. Results
and plots must come from actual experiment runs; do not manually
fabricate values.

## 🧩 Project Modules & Responsibilities

  --------------------------------------------------------------------------
  Member                  Responsibility          Main deliverables
  ----------------------- ----------------------- --------------------------
  **Person 1 --- Mazen    Environment &           `environment.py`,
  Araby Abdullah Fahim**  Simulation              `config.py`, tests, sample
                                                  results, environment
                                                  documentation

  **Person 2 --- Mohamed  Multi-Agent System      `agent.py`,
  Medhat Saer**                                   `multi_agent_system.py`,
                                                  tests, interaction results
                                                  and documentation

  **Person 3 --- Ahmed    Q-Learning & Training   Q-Learning implementation,
  Essam Rashed                                    training loop, tests, CSV
  Abdel-Aal**                                     results, learning curve
                                                  and documentation

  **Person 4 --- Omnya    DQN & Performance       DQN model/training, tests,
  Ayman Roshdy Mohamed**  Evaluation              common evaluation,
                                                  comparison CSV/plots and
                                                  report

  **Person 5 --- Yasmin   Explainable AI (XAI)    SHAP/LIME modules,
  Ramadan Abdelwahed**                            reproducible examples,
                                                  explanation visuals,
                                                  results and documentation
  --------------------------------------------------------------------------

Each member owns their component, but a component is considered
integrated only after it works with the shared environment and the other
project modules.

## 🛠️ Technology Stack

-   **Python** --- implementation language.
-   **NumPy** --- numerical operations and simulation support.
-   **Pandas** --- experiment results and tabular analysis.
-   **Matplotlib** --- result visualization and learning curves.
-   **Pytest / unittest** --- testing.
-   **Q-Learning** --- tabular reinforcement-learning baseline/approach.
-   **DQN** --- neural-network-based reinforcement learning.
-   **SHAP & LIME** --- explainability methods for supported model
    interfaces.

The exact installed versions should be recorded in the repository's
dependency file so that all team members can reproduce the environment.

## 📁 Suggested Repository Structure

The following structure follows the Phase 2 project brief. File names
can be adjusted by team agreement, but keep responsibilities and import
paths clear.

```text
Edge-Computing-RL/
│
├── environment/
│   ├── config.py
│   ├── environment.py
│   └── environment_tests.py
│
├── agents/
│   ├── agent.py
│   └── multi_agent_system.py
│
├── algorithms/
│   ├── q_learning.py
│   └── dqn.py
│
├── training/
│   ├── q_learning_training.py
│   └── dqn_training.py
│
├── evaluation/
│   ├── evaluation.py
│   └── comparison_results.csv
│
├── explainability/
│   ├── xai_shap.py
│   ├── xai_lime.py
│   └── xai_examples.py
│
├── tests/
├── results/
│   ├── graphs/
│   ├── logs/
│   └── tables/
│
├── documentation/
├── demo/
├── requirements.txt
└── README.md
```

## 🚀 Getting Started

### 1. Clone the repository

```bash
git clone <YOUR_GITHUB_REPOSITORY_URL>
cd Edge-Computing-RL
```

### 2. Create and activate a virtual environment

**Windows PowerShell**

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

**macOS / Linux**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Run the environment tests

Use the test command that matches the test framework and package layout
in the checked-out repository. For a `unittest`-based environment test
module, the expected command is:

```bash
python -m unittest environment.environment_tests -v
```

### 5. Run experiments

Training and demo entry-point commands should be added here once the
team finalizes the actual script names and command-line arguments. Each
experiment should record its configuration, random seed, scenario, and
output location.

## 🧪 Testing & Reproducibility

Before merging a contribution, each member should verify:

-   The module imports and runs in the shared virtual environment.
-   Tests cover the component's expected behavior.
-   State features, action IDs, reward definitions, and units match the
    shared contract.
-   Random seeds and experiment settings are recorded.
-   Generated CSV files, logs, and plots correspond to real runs.
-   The component works with the shared environment API.

## 📈 Results & Evidence

This section is intended for outputs generated by the integrated
implementation.

  -----------------------------------------------------------------------
  Evidence                            Expected artifact
  ----------------------------------- -----------------------------------
  Environment behavior                Test output and sample simulation
                                      logs

  Multi-Agent interaction             Agent interaction logs/scenarios

  Q-Learning training                 `q_learning_results.csv`,
                                      `q_learning_curve.png`

  DQN training                        DQN checkpoints and training
                                      results

  Algorithm comparison                `comparison_results.csv`,
                                      `performance_comparison.png`

  Explainability                      `shap_explanation.png`,
                                      `lime_explanation.png`, example
                                      decisions

  Integrated demonstration            Screenshots or recording of the
                                      end-to-end workflow
  -----------------------------------------------------------------------

> Do not add placeholder numbers as if they were experimental findings.
> Replace this section with measured results when the corresponding runs
> are complete.

## 🗺️ Development Status

  -----------------------------------------------------------------------
  Workstream              Phase 2 target          Status
  ----------------------- ----------------------- -----------------------
  Environment &           Shared Local/Edge/Cloud Person 1 implementation
  Simulation              simulator, metrics,     prepared; team
                          tests and documentation integration pending

  Multi-Agent System      At least two agents and Pending team
                          shared Edge-resource    deliverable
                          interaction             

  Q-Learning              Training, tests,        Pending team
                          results and learning    deliverable
                          curve                   

  DQN & Evaluation        DQN training and fair   Pending team
                          comparison with         deliverable
                          Q-Learning              

  Explainable AI          SHAP/LIME explanations  Pending team
                          for actual decisions    deliverable

  End-to-End Demo         Task generation through Pending integration
                          offloading, metrics and 
                          at least one            
                          explanation             
  -----------------------------------------------------------------------

Update this table only when the corresponding code has been committed
and tested.

## 🤝 Team Collaboration

-   Use one shared GitHub repository.
-   Work on separate branches or clearly separated member folders.
-   Keep commits focused and descriptive.
-   Open Pull Requests for shared or cross-member changes.
-   Do not overwrite another member's work.
-   Coordinate any change to the shared environment contract before
    merging.
-   Review the integrated project regularly rather than waiting until
    the final submission.
-------------------------------------------------------------------------
# Team Task Distribution

| No. | Team Member | Assigned Task |
|:---:|---|---|
| 1 | Yasmin Ramadan Abdelwahed | Environment & Simulation |
| 2 | Mohamed Medhat Saer | Multi-Agent System |
| 3 | Ahmed Essam Rashed Abdel-Aal | Q-Learning & Training |
| 4 | Omnya Ayman Roshdy Mohamed | DQN & Performance Evaluation |
| 5 | Mazen Araby Abdullah Fahim | Explainable AI (XAI) |

-------------------------------------------------------------------------

## 📦 Phase 2 Deliverables

The integrated team submission should contain:

1.  **Source Code** --- environment, agents, algorithms, training,
    evaluation and XAI.
2.  **Implementation Report** --- architecture, design decisions,
    state/action/reward definitions and implementation details.
3.  **Experimental Results** --- genuine CSV results, comparison tables,
    plots, learning curves and XAI visualizations.
4.  **Testing Evidence** --- test results, logs, reproducible
    configurations and screenshots where useful.
5.  **Demonstration** --- a working end-to-end prototype showing task
    generation, agent decisions, Local/Edge/Cloud offloading, metrics
    and at least one XAI explanation.

## ⚠️ Current Scope & Limitations

-   This repository describes a simulation-based academic prototype; it
    should not be presented as a deployment on physical Edge or Cloud
    infrastructure unless such deployment is actually completed.
-   Energy, latency, and utilization values depend on the assumptions
    and formulas implemented in the environment.
-   SHAP and LIME explanations must be connected to actual model inputs
    and predictions, and method-specific limitations must be documented.
-   The final project status depends on successful integration and
    testing of all member components.

## 📚 Project Reference

The project scope and individual deliverables are based on the team's
**Reinforcement Learning Project --- Phase 2: Detailed Team Tasks &
Deliverables** document.

------------------------------------------------------------------------

::: {align="center"}
### Built collaboratively by the Edge Computing RL Team

**From task generation to explainable intelligent offloading.**

`<img src="https://img.shields.io/badge/Think-Optimize-22D3EE?style=for-the-badge" alt="Think and optimize"/>`{=html}
`<img src="https://img.shields.io/badge/Learn-Adapt-8B5CF6?style=for-the-badge" alt="Learn and adapt"/>`{=html}
`<img src="https://img.shields.io/badge/Explain-Trust-EC4899?style=for-the-badge" alt="Explain and trust"/>`{=html}
:::
