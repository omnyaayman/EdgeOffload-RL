<p align="center">
  <img src="assets/header.svg" alt="EdgeOffload-RL — Intelligent Task Offloading in Edge Computing Using Multi-Agent Reinforcement Learning" width="100%" />
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10%2B-blue?style=flat-square" alt="Python 3.10+" />
  <img src="https://img.shields.io/badge/PyTorch-2.12-ee4c2c?style=flat-square" alt="PyTorch" />
  <img src="https://img.shields.io/badge/Unit%20Tests-75%2F75%20Passing-brightgreen?style=flat-square" alt="75/75 Tests Passing" />
  <img src="https://img.shields.io/badge/XAI-SHAP%20%2B%20LIME-purple?style=flat-square" alt="SHAP + LIME" />
  <img src="https://img.shields.io/badge/Phase%203-Ready%20for%20Submission-success?style=flat-square" alt="Phase 3 Ready" />
</p>

Five device agents decide, for every task they generate, whether to execute it **Locally**, on a shared **Edge** server, or in the **Cloud**. The project implements and compares multi-agent **Q-Learning** and multi-agent **DQN** in a shared simulation, evaluates them against baselines with paired statistical tests, and explains actual DQN decisions with **SHAP** and **LIME**.

| Action | Meaning |
|---:|---|
| `0` | **LOCAL** — execute on the device |
| `1` | **EDGE** — offload to the shared nearby Edge server |
| `2` | **CLOUD** — offload to the remote Cloud server |

Each agent observes **9 features**: `task_size_mb`, `cpu_cycles_giga`, `deadline_ms`, `battery_fraction`, `local_cpu_ghz`, `edge_load_fraction`, `edge_network_latency_ms`, `uplink_bandwidth_mbps`, and `cloud_extra_latency_ms`.

---

## 1. Quick Start

Requires Python 3.10+ (validated on Python 3.10.2).

```bash
python -m venv .venv
# Windows:      .venv\Scripts\activate
# Linux/macOS:  source .venv/bin/activate
pip install -r requirements.txt

python main.py                 # full validation, evaluation (100 ep), hybrid test, demo, and XAI pipeline
python main.py --quick         # smoke test: skips DQN unit tests and caps evaluation at 10 episodes
python main.py --train         # retrains Q-Learning and DQN first (time-consuming)
python demo.py                 # short task -> decision -> outcome demo
```

`main.py` sets `PYTHONPATH` automatically and runs, in order: unit tests (75/75), evaluation (Q-Learning vs. DQN vs. 5 baselines + paired significance tests), agent-interaction scenarios, the hybrid 3×Q-Learning + 2×DQN integration test, the end-to-end demo, and the XAI pipeline (decision collection, SHAP, LIME, report).

---

## 2. Project Structure

```text
main.py                      one-command end-to-end pipeline
demo.py                      end-to-end demo (writes results/end_to_end_demo.md)
environment/                 simulation (config.py, environment.py, environment_tests.py)
agents/                      Agent, MultiAgentSystem, interaction scenarios, hybrid integration test
Q_learning/                  tabular Q-Learning (algorithms/, training/, tests/, models/, results/)
Person4_DQN_Evaluation/      DQN (dqn.py, dqn_training.py), evaluation.py, models/, results/
XAI/                         SHAP and LIME on real DQN decisions (+ xai_results.md, figures)
documentation/               environment, multi-agent, interface spec, execution guide
evidence/                    fresh execution logs (incl. e2e_full_run.log) + historical archive
results/                     interaction results, hybrid CSV (500 rows), end-to-end demo
FINAL_PHASE3_REPORT.md       complete Phase 3 technical report
PHASE3_FINAL_TEST_REPORT.md  complete Phase 3 test & validation report
FINAL_PHASE3_AUDIT.md        independent 11-criterion rubric audit
VALIDATION_REPORT.md         environment and integrated system validation
```

---

## 3. System Overview

- **Environment** (`environment/`): `reset(seed)` returns one 9D observation per device; `step({device: action})` returns `(observations, rewards, terminated, truncated, info)`. Edge and Cloud CPU capacities are shared across devices choosing them in the same step, creating real multi-agent contention.
- **Multi-Agent System** (`agents/`): 5 independent device agents coordinated by `MultiAgentSystem`. The hybrid integration test (`agents/hybrid_multi_agent_test.py`) runs **3 Q-Learning agents + 2 DQN agents** together in the same environment for 100 steps (500 agent-step records).
- **Q-Learning** (`Q_learning/`): Tabular Q-Learning with discretized state space and epsilon-greedy exploration (`Q_learning/models/q_tables.pkl`).
- **DQN** (`Person4_DQN_Evaluation/`): 9D normalized input → 128×128 MLP → 3 Q-values, experience replay (10,000), target network, Smooth L1 loss, trained for 2,500 episodes (`Person4_DQN_Evaluation/models/dqn_agents.pt`).
- **XAI** (`XAI/`): **SHAP** (`KernelExplainer`, global feature importance per Q-value) and **LIME** (local explanation of an actual agent decision with its measured outcome).

---

## 4. Results & Visual Comparisons

Evaluated over **100 episodes** (100 steps, 5 devices, seeds `10000–10099`, disjoint from training seeds), using greedy policies.

| Policy | Avg Reward (5 devices) | Latency (ms) | Energy (J) | Deadline Violations |
|---|---:|---:|---:|---:|
| Random | 168.90 | 415.8 | 0.821 | 25.5% |
| All-Local | 9.06 | 549.0 | 1.647 | 38.2% |
| All-Edge | 176.81 | 422.6 | 0.413 | 26.2% |
| All-Cloud | 218.54 | 380.2 | 0.413 | 22.0% |
| Greedy-Latency (rule) | 260.04 | 322.8 | 0.461 | 16.6% |
| **Q-Learning** | 263.52 | 330.9 | 0.467 | 16.1% |
| **DQN (historical pre-retrain)** | 260.49 | 335.3 | 0.441 | 16.0% |
| **DQN (fresh Phase 3 retrain)** | **268.30** | **321.2** | **0.448** | **15.5%** |

**Statistical Comparison (Fresh DQN vs. Q-Learning, 100 paired episodes):**
- **Reward:** `+4.78` (`t-test p = 6.43e-31`, `Wilcoxon p = 1.41e-17`, `Cohen's d = 1.689`, significant)
- **Latency:** `-9.68 ms` (`p = 2.78e-54`), **Energy:** `-0.0192 J` (`p = 7.96e-35`), **Deadline Violations:** `-0.57 pp` (`p = 1.94e-19`)
- *Note on run-to-run variability:* The historical pre-retrain DQN checkpoint scored `260.49` vs. `268.30` on the fresh retrain, showing that single-seed training runs exhibit variance.

<p align="center">
  <img src="Person4_DQN_Evaluation/performance_comparison.png" alt="Q-Learning vs DQN Performance Comparison" width="100%" />
</p>
<p align="center">
  <img src="Person4_DQN_Evaluation/results/baseline_comparison.png" alt="Baseline Comparison" width="100%" />
</p>
<p align="center">
  <img src="Person4_DQN_Evaluation/results/dqn_learning_curve.png" alt="DQN Learning Curve (2500 Episodes)" width="100%" />
</p>

---

## 5. Explainable AI (SHAP & LIME on Real Decisions)

All XAI explanations are computed on **5,000 real decisions** collected from the freshly trained DQN Agent 0 (`XAI/xai_decisions.csv`).

- **SHAP (`XAI/shap_explanation.png`):** `cpu_cycles_giga`, `deadline_ms`, `battery_fraction`, and `task_size_mb` drive Q-value predictions; constant environment config features (`local_cpu_ghz`, `edge_network_latency_ms`, `uplink_bandwidth_mbps`, `cloud_extra_latency_ms`) have `0.0` attribution.
- **LIME (`XAI/lime_explanation.png`):** Explains a real decision (Agent 0, Episode 1, Step 61 → **Local**, Q-margin `1.3299`, measured latency `164.64 ms`, deadline met `True`, reward `0.709`).

<p align="center">
  <img src="XAI/shap_explanation.png" alt="SHAP Feature Importance" width="100%" />
</p>
<p align="center">
  <img src="XAI/lime_explanation.png" alt="LIME Local Decision Explanation" width="100%" />
</p>

---

## 6. Requirement-to-Evidence Map

| Requirement | Implementation & Evidence |
|---|---|
| Final System & End-to-End Pipeline | `main.py`, `demo.py`, `evidence/e2e_full_run.log`, `results/end_to_end_demo.md` |
| Multi-Agent System & Hybrid Interaction | `agents/`, `results/agent_interaction_results.md`, `results/hybrid_multi_agent_results.csv` |
| Q-Learning & DQN Algorithms | `Q_learning/`, `Person4_DQN_Evaluation/`, `dqn_agents.pt`, `q_tables.pkl` |
| Fair Comparison & Statistical Tests | `Person4_DQN_Evaluation/evaluation.py`, `comparison_results.csv`, `comparison_summary.json` |
| Two XAI Methods on Real Decisions | `XAI/xai_shap.py`, `XAI/xai_lime.py`, `XAI/xai_results.md` |
| Unit & Integration Tests (**75/75**) | `evidence/full_unit_tests_fresh.txt`, `evidence/dqn_tests_fresh.txt` |
| Final Reports & Audit | `FINAL_PHASE3_REPORT.md`, `PHASE3_FINAL_TEST_REPORT.md`, `FINAL_PHASE3_AUDIT.md` |
