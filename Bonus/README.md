# Bonus — EdgeOffload-RL Interactive AI Dashboard (FastAPI)

Premium, animated, dark-theme AI dashboard connected directly to the real **EdgeOffload-RL** environment, trained Q-Learning (`q_tables.pkl`) and DQN (`dqn_agents.pt`) checkpoints, fair evaluation summaries, hybrid multi-agent logs, and SHAP/LIME outputs.

## Structure
- `backend.py` — FastAPI backend exposing `/api/health`, `/api/evaluation`, `/api/xai`, `/api/hybrid`, `/api/simulate`, `/api/predict`, and `/assets/*`.
- `static/index.html` — Modern dark AI dashboard (`#080D1B`, `#101A2E`, `#00D9FF`, `#8957FF`, `#B7F34A`) with animated network background, interactive offloading topology canvas, Chart.js visualizations, and Presentation Mode.

## How to Run
From the project root (`EdgeOffload-RL`):
```powershell
python Bonus/backend.py
```
Then open **http://127.0.0.1:8000** in your browser.

## Sections Included
1. Overview (5 IoT device cards + Local/Edge/Cloud + real KPIs)
2. Interactive System Architecture (animated packets + Edge load meter)
3. Live Simulation (**Start / Pause / Resume / Reset**, steps, seed, DQN / Q-Learning / Hybrid)
4. RL Comparison (Q-Learning vs DQN specs & learning curves)
5. Multi-Agent System (Hybrid 3 QL + 2 DQN real data)
6. Explainable AI (interactive SHAP horizontal bar chart + real LIME Episode 1 Step 61 breakdown)
7. Evaluation & Results (real metrics table + Paired t-test & Wilcoxon p-values)
8. Project Information (problem, objectives, team)
9. **Presentation Mode** (projector-friendly 7-slide guided tour)
