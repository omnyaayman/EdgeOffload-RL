# Phase 3 Execution Guide (Reproducible)

This guide documents the commands used to validate the Phase 3 deliverables in this repository on Windows. It reflects the actual execution performed on 2026-12-19.

## 0. Preconditions

- Working directory: repository root (`EdgeOffload-RL-main`).
- Python 3.10+ (validated run used Python 3.10.2 on Windows 10).
- Use PowerShell for the commands below.
- Before running commands that overwrite outputs, preserve a backup/scratch copy.

### Backup / evidence preservation (performed)

```powershell
$ts = Get-Date -Format "yyyyMMdd_HHmmss"
$dst = "C:\Users\hp\AppData\Local\Temp\opencode\EdgeOffload-RL-backup-$ts"
New-Item -ItemType Directory -Force -Path $dst | Out-Null
Copy-Item -Recurse -Force ".\*" $dst
```

Historical artifacts were also copied into `evidence/historical_pre_phase3_run/` before fresh runs.

## 1. Environment / dependency check

`requirements-phase3-pinned.txt` was **not present** in this repository, so it could not be used. Existing `requirements.txt` was not modified.

Installed missing XAI packages (PyTorch/numpy/pandas/matplotlib/scipy/sklearn were already present):

```powershell
python -m pip install shap lime
python phase3/check_environment.py
```

Expected result: required packages importable (torch, numpy, pandas, matplotlib, scipy, scikit-learn, shap, lime). `gymnasium` is optional and not required by this project.

## 2. DQN unit tests

```powershell
$env:PYTHONPATH = ".;Person4_DQN_Evaluation;Q_learning"
python -m unittest Person4_DQN_Evaluation.dqn_tests -v
```

Evidence: `evidence/dqn_tests_fresh.txt`.

## 3. DQN training (documented configuration)

Uses `Person4_DQN_Evaluation/dqn_training.py` defaults (2500 episodes, seed 42, documented DQNConfig).

```powershell
$env:PYTHONPATH = ".;Person4_DQN_Evaluation;Q_learning"
$env:MPLBACKEND = "Agg"
python Person4_DQN_Evaluation/dqn_training.py
```

Outputs (overwritten by fresh run; historical copies preserved under `evidence/historical_pre_phase3_run/`):
- `Person4_DQN_Evaluation/models/dqn_agents.pt`
- `Person4_DQN_Evaluation/models/dqn_training_config.json`
- `Person4_DQN_Evaluation/results/dqn_training_results.csv`
- `Person4_DQN_Evaluation/results/dqn_learning_curve.png`

Evidence: `evidence/dqn_training_fresh.txt`.

## 4. Fair Q-Learning vs DQN evaluation (same env/seeds/metrics)

Evaluates both trained checkpoints on identical 100 episodes, seed base 10000, greedy policies. Includes baselines and paired statistical tests.

```powershell
$env:PYTHONPATH = ".;Person4_DQN_Evaluation;Q_learning"
$env:MPLBACKEND = "Agg"
python Person4_DQN_Evaluation/evaluation.py --episodes 100 --seed-base 10000
```

Outputs:
- `Person4_DQN_Evaluation/comparison_results.csv`
- `Person4_DQN_Evaluation/performance_comparison.png`
- `Person4_DQN_Evaluation/results/comparison_summary.json`
- `Person4_DQN_Evaluation/results/baseline_comparison.png`

Evidence: `evidence/evaluation_fresh.txt`, preserved copy in `evidence/fresh_100ep_eval/`.

## 5. Hybrid multi-agent execution (3 Q-Learning + 2 DQN)

```powershell
$env:PYTHONPATH = ".;Person4_DQN_Evaluation;Q_learning"
$env:MPLBACKEND = "Agg"
python agents/hybrid_multi_agent_test.py
```

Outputs: `results/hybrid_multi_agent_results.csv`
Evidence: `evidence/hybrid_fresh.txt`.

## 6. XAI (real DQN decisions)

```powershell
$env:PYTHONPATH = ".;Person4_DQN_Evaluation;Q_learning"
$env:MPLBACKEND = "Agg"
python XAI/xai_examples.py
python XAI/xai_shap.py
python XAI/xai_lime.py
python XAI/generate_xai_report.py
```

Outputs: `XAI/xai_decisions.csv`, `XAI/shap_importance.csv`, `XAI/shap_explanation.png`, `XAI/lime_contributions.csv`, `XAI/lime_selected_decision.json`, `XAI/lime_explanation.png`, `XAI/xai_results.md`.
Evidence: `evidence/xai_examples_fresh.txt`, `evidence/xai_shap_fresh.txt`, `evidence/xai_lime_fresh.txt`, `evidence/xai_report_fresh.txt`.

## 7. End-to-end demo

```powershell
$env:PYTHONPATH = ".;Person4_DQN_Evaluation;Q_learning"
$env:MPLBACKEND = "Agg"
python demo.py --steps 5 --seed 42
```

Output: `results/end_to_end_demo.md`
Evidence: `evidence/demo_fresh.txt`.

## 8. One-command smoke pipeline

```powershell
$env:PYTHONPATH = ".;Person4_DQN_Evaluation;Q_learning"
$env:MPLBACKEND = "Agg"
python main.py --quick
```

Note: `--quick` skips DQN unit tests and caps evaluation to 10 episodes (smoke test only). The 100-episode comparison artifacts were preserved/restored after the quick run. Evidence: `evidence/main_quick_fresh.txt`, `evidence/quick_eval_smoke/`.

## 9. Full end-to-end validation

Full validation was performed by executing the full component set: DQN unit tests (11 passed), full 100-episode evaluation with baselines/significance tests, hybrid integration test (PASS), demo, and XAI SHAP+LIME on real decisions. `main.py --quick` also completed successfully as an integrated smoke pipeline. A redundant full `main.py` (non-quick) run was not executed after the component-level full runs to avoid unnecessary overwrite/churn; it would repeat the same stages already evidenced above.

## Known caveats

- Training/evaluation are stochastic across runs; fresh DQN retraining produced different metrics than the historical checkpoint (documented in `FINAL_PHASE3_REPORT.md`).
- `edge_load_fraction` in the observation is the pre-step/load-state value seen at decision time; the post-step actual utilization is reported in `info` (one-step lag relative to current-step contention).
- Four state features are constant in the default config (`local_cpu_ghz`, `edge_network_latency_ms`, `uplink_bandwidth_mbps`, `cloud_extra_latency_ms`), so their SHAP contributions are zero.
- `pip show` in this environment has a pre-existing broken `earthengine-api` metadata warning unrelated to this project.
