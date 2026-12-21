"""FastAPI backend for EdgeOffload-RL Bonus GUI.

Connects the web dashboard directly to the real EdgeComputingEnvironment,
trained Q-Learning (q_tables.pkl) and DQN (dqn_agents.pt) checkpoints,
fair evaluation summaries, hybrid multi-agent logs, and SHAP/LIME outputs.

Run from project root:
    python Bonus/backend.py
Then open http://127.0.0.1:8000 in your browser.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parent.parent
STATIC_DIR = Path(__file__).resolve().parent / "static"

for sub in ("", "Person4_DQN_Evaluation", "Q_learning"):
    p = str(ROOT / sub) if sub else str(ROOT)
    if p not in sys.path:
        sys.path.insert(0, p)

from agents.agent import Agent  # noqa: E402
from agents.hybrid_multi_agent_test import QLearningAdapter  # noqa: E402
from agents.multi_agent_system import MultiAgentSystem  # noqa: E402
from environment.config import ACTION_NAMES, DEFAULT_CONFIG  # noqa: E402
from environment.environment import EdgeComputingEnvironment  # noqa: E402
from Person4_DQN_Evaluation.dqn import load_dqn_checkpoint  # noqa: E402
from Q_learning.algorithms.q_learning import load_agents  # noqa: E402

app = FastAPI(title="EdgeOffload-RL API", version="1.0.0")

# Cached models (loaded lazily on first simulation request)
_CACHE: dict[str, Any] = {}


def get_models():
    if "q_agents" not in _CACHE:
        q_path = ROOT / "Q_learning" / "models" / "q_tables.pkl"
        if not q_path.is_file():
            raise FileNotFoundError(f"Q-Learning checkpoint not found: {q_path}")
        _CACHE["q_agents"] = load_agents(q_path)
    if "dqn_agents" not in _CACHE:
        d_path = ROOT / "Person4_DQN_Evaluation" / "models" / "dqn_agents.pt"
        if not d_path.is_file():
            raise FileNotFoundError(f"DQN checkpoint not found: {d_path}")
        _CACHE["dqn_agents"] = load_dqn_checkpoint(d_path)
    return _CACHE["q_agents"], _CACHE["dqn_agents"]


ALLOWED_ASSETS = {
    "performance_comparison.png": ROOT / "Person4_DQN_Evaluation" / "performance_comparison.png",
    "baseline_comparison.png": ROOT / "Person4_DQN_Evaluation" / "results" / "baseline_comparison.png",
    "dqn_learning_curve.png": ROOT / "Person4_DQN_Evaluation" / "results" / "dqn_learning_curve.png",
    "q_learning_curve.png": ROOT / "Q_learning" / "results" / "q_learning_curve.png",
    "shap_explanation.png": ROOT / "XAI" / "shap_explanation.png",
    "lime_explanation.png": ROOT / "XAI" / "lime_explanation.png",
}


class SimulateRequest(BaseModel):
    mode: str = Field(default="dqn", description="dqn | ql | hybrid")
    steps: int = Field(default=20, ge=1, le=100)
    seed: int = Field(default=42, ge=0, le=999999)


class PredictRequest(BaseModel):
    device_id: int = Field(default=0, ge=0, le=4)
    task_size_mb: float = Field(default=2.5, ge=0.5, le=5.0)
    cpu_cycles_giga: float = Field(default=1.0, ge=0.2, le=2.0)
    deadline_ms: float = Field(default=450.0, ge=150.0, le=1200.0)
    battery_pct: float = Field(default=70.0, ge=0.0, le=100.0)
    edge_load_pct: float = Field(default=25.0, ge=0.0, le=100.0)


@app.get("/", response_class=HTMLResponse)
def serve_index():
    index_file = STATIC_DIR / "index.html"
    if not index_file.is_file():
        raise HTTPException(status_code=404, detail="Frontend index.html not found.")
    return HTMLResponse(content=index_file.read_text(encoding="utf-8"))


@app.get("/api/health")
def api_health():
    return {
        "status": "ok",
        "models_available": {
            "q_learning": (ROOT / "Q_learning" / "models" / "q_tables.pkl").is_file(),
            "dqn": (ROOT / "Person4_DQN_Evaluation" / "models" / "dqn_agents.pt").is_file(),
        },
        "models_loaded": {
            "q_learning": "q_agents" in _CACHE,
            "dqn": "dqn_agents" in _CACHE,
        },
    }


@app.get("/api/evaluation")
def api_evaluation():
    summary_path = ROOT / "Person4_DQN_Evaluation" / "results" / "comparison_summary.json"
    if not summary_path.is_file():
        raise HTTPException(status_code=404, detail="comparison_summary.json not found.")
    data = json.loads(summary_path.read_text(encoding="utf-8"))
    dqn_cfg_path = ROOT / "Person4_DQN_Evaluation" / "models" / "dqn_training_config.json"
    dqn_cfg = json.loads(dqn_cfg_path.read_text(encoding="utf-8")) if dqn_cfg_path.is_file() else {}
    return {
        "source": "Person4_DQN_Evaluation/results/comparison_summary.json",
        "data_type": "historical_evaluation",
        "summary": data,
        "dqn_config": dqn_cfg,
    }


@app.get("/api/xai")
def api_xai():
    shap_path = ROOT / "XAI" / "shap_importance.csv"
    lime_json_path = ROOT / "XAI" / "lime_selected_decision.json"
    lime_csv_path = ROOT / "XAI" / "lime_contributions.csv"

    shap_rows = pd.read_csv(shap_path).to_dict(orient="records") if shap_path.is_file() else []
    lime_decision = json.loads(lime_json_path.read_text(encoding="utf-8")) if lime_json_path.is_file() else {}
    lime_contribs = pd.read_csv(lime_csv_path).to_dict(orient="records") if lime_csv_path.is_file() else []

    return {
        "source": "XAI/ (fresh Phase 3 DQN decisions)",
        "data_type": "real_xai_outputs",
        "shap": shap_rows,
        "lime_decision": lime_decision,
        "lime_contributions": lime_contribs,
    }


@app.get("/api/hybrid")
def api_hybrid():
    hyb_path = ROOT / "results" / "hybrid_multi_agent_results.csv"
    if not hyb_path.is_file():
        return {"source": str(hyb_path.name), "total_rows": 0, "rows": [], "action_summary": {}}
    df = pd.read_csv(hyb_path)
    action_summary = {}
    if "algorithm" in df.columns:
        if "action_name" in df.columns:
            col = df["action_name"]
        elif "action" in df.columns:
            col = df["action"].map(lambda x: ACTION_NAMES.get(int(x), str(x)))
        else:
            col = None
        if col is not None:
            action_summary = (
                df.assign(_act=col)
                .groupby(["algorithm", "_act"])
                .size()
                .unstack(fill_value=0)
                .to_dict(orient="index")
            )
    return {
        "source": "results/hybrid_multi_agent_results.csv",
        "data_type": "real_hybrid_run",
        "total_rows": int(len(df)),
        "action_summary": action_summary,
        "rows": df.head(50).to_dict(orient="records"),
    }


@app.get("/assets/{name}")
def serve_asset(name: str):
    path = ALLOWED_ASSETS.get(name)
    if path is None or not path.is_file():
        raise HTTPException(status_code=404, detail=f"Asset {name} not found.")
    return FileResponse(path)


@app.post("/api/predict")
def api_predict(req: PredictRequest):
    """Run a single custom task through both real DQN and Q-Learning policies."""
    try:
        q_agents, dqn_agents = get_models()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=500, detail=str(exc))

    obs_dict = {
        "task_size_mb": float(req.task_size_mb),
        "cpu_cycles_giga": float(req.cpu_cycles_giga),
        "deadline_ms": float(req.deadline_ms),
        "battery_fraction": float(req.battery_pct) / 100.0,
        "local_cpu_ghz": float(DEFAULT_CONFIG.device.local_cpu_ghz),
        "edge_load_fraction": float(req.edge_load_pct) / 100.0,
        "edge_network_latency_ms": float(DEFAULT_CONFIG.device.edge_network_latency_ms),
        "uplink_bandwidth_mbps": float(DEFAULT_CONFIG.device.uplink_bandwidth_mbps),
        "cloud_extra_latency_ms": float(DEFAULT_CONFIG.cloud.cloud_extra_latency_ms),
    }
    vec = np.array(
        [
            obs_dict["task_size_mb"],
            obs_dict["cpu_cycles_giga"],
            obs_dict["deadline_ms"],
            obs_dict["battery_fraction"],
            obs_dict["local_cpu_ghz"],
            obs_dict["edge_load_fraction"],
            obs_dict["edge_network_latency_ms"],
            obs_dict["uplink_bandwidth_mbps"],
            obs_dict["cloud_extra_latency_ms"],
        ],
        dtype=np.float32,
    )

    dqn_policy = dqn_agents[req.device_id]
    raw_q = dqn_policy.get_q_values(vec)
    dqn_action_idx = int(np.argmax(raw_q))
    dqn_action = str(ACTION_NAMES[dqn_action_idx]).upper()
    q_values = {
        "LOCAL": round(float(raw_q[0]), 3),
        "EDGE": round(float(raw_q[1]), 3),
        "CLOUD": round(float(raw_q[2]), 3),
    }
    sorted_q = sorted(q_values.values(), reverse=True)
    margin = round(sorted_q[0] - sorted_q[1], 3)

    ql_adapter = QLearningAdapter(q_agents[req.device_id])
    ql_action_idx = int(ql_adapter.select_action(vec, explore=False))
    ql_action = str(ACTION_NAMES[ql_action_idx]).upper()

    return {
        "data_type": "live_prediction",
        "device_id": req.device_id,
        "observation": obs_dict,
        "dqn": {
            "action": dqn_action,
            "q_values": q_values,
            "decision_margin": margin,
        },
        "q_learning": {
            "action": ql_action,
        },
        "agreement": dqn_action == ql_action,
    }


@app.post("/api/simulate")
def api_simulate(req: SimulateRequest):
    if req.mode not in {"dqn", "ql", "hybrid"}:
        raise HTTPException(status_code=400, detail="mode must be 'dqn', 'ql', or 'hybrid'.")

    try:
        q_agents, dqn_agents = get_models()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=500, detail=str(exc))

    agents = []
    algo_labels = {}
    for i in range(5):
        if req.mode == "dqn":
            policy = dqn_agents[i]
            algo_labels[i] = "DQN"
        elif req.mode == "ql":
            policy = QLearningAdapter(q_agents[i])
            algo_labels[i] = "Q-Learning"
        else:
            if i < 3:
                policy = QLearningAdapter(q_agents[i])
                algo_labels[i] = "Q-Learning"
            else:
                policy = dqn_agents[i]
                algo_labels[i] = "DQN"
        agents.append(Agent(agent_id=i, policy=policy, explore=False))

    system = MultiAgentSystem(agents)
    env = EdgeComputingEnvironment()
    obs, _ = env.reset(seed=req.seed)

    step_frames = []
    action_counts = {"LOCAL": 0, "EDGE": 0, "CLOUD": 0}
    total_reward = 0.0
    latencies: list[float] = []
    energies: list[float] = []
    violations = 0
    total_tasks = 0

    for step in range(1, req.steps + 1):
        actions = system.select_actions(obs)
        next_obs, rewards, terminated, truncated, info = env.step(actions)
        devices_data = []

        for i in range(env.num_devices):
            o = obs[i]
            r = info["per_device"][i]
            act_name = str(ACTION_NAMES[actions[i]]).upper()
            action_counts[act_name] += 1
            total_reward += float(rewards[i])
            latencies.append(float(r["latency_ms"]))
            energies.append(float(r["energy_j"]))
            total_tasks += 1
            if not r["deadline_met"]:
                violations += 1

            q_vals = None
            if algo_labels[i] == "DQN":
                vec = np.array(
                    [
                        o["task_size_mb"],
                        o["cpu_cycles_giga"],
                        o["deadline_ms"],
                        o["battery_fraction"],
                        o["local_cpu_ghz"],
                        o["edge_load_fraction"],
                        o["edge_network_latency_ms"],
                        o["uplink_bandwidth_mbps"],
                        o["cloud_extra_latency_ms"],
                    ],
                    dtype=np.float32,
                )
                raw_q = dqn_agents[i].get_q_values(vec)
                q_vals = {
                    "LOCAL": round(float(raw_q[0]), 2),
                    "EDGE": round(float(raw_q[1]), 2),
                    "CLOUD": round(float(raw_q[2]), 2),
                }

            devices_data.append(
                {
                    "device_id": i,
                    "algo": algo_labels[i],
                    "task_size_mb": round(float(o["task_size_mb"]), 2),
                    "cpu_cycles_giga": round(float(o["cpu_cycles_giga"]), 2),
                    "deadline_ms": round(float(o["deadline_ms"]), 0),
                    "battery_pct": round(float(o["battery_fraction"]) * 100, 1),
                    "edge_load_pct": round(float(o["edge_load_fraction"]) * 100, 1),
                    "action": act_name,
                    "latency_ms": round(float(r["latency_ms"]), 1),
                    "energy_j": round(float(r["energy_j"]), 3),
                    "deadline_met": bool(r["deadline_met"]),
                    "reward": round(float(rewards[i]), 3),
                    "q_values": q_vals,
                }
            )

        m = info["metrics"]
        step_frames.append(
            {
                "step": step,
                "devices": devices_data,
                "metrics": {
                    "edge_utilization_pct": round(float(m["edge_utilization"]) * 100, 1),
                    "edge_tasks_count": int(m["edge_tasks_count"]),
                    "avg_latency_ms": round(float(m["average_latency_ms"]), 1),
                    "avg_energy_j": round(float(m["average_energy_j"]), 3),
                    "violation_rate_pct": round(float(m["deadline_violation_rate"]) * 100, 1),
                },
            }
        )

        system.distribute_feedback(rewards, next_obs, done=bool(terminated or truncated))
        obs = next_obs
        if terminated or truncated:
            break

    return {
        "data_type": "live_simulation",
        "mode": req.mode,
        "seed": req.seed,
        "steps_executed": len(step_frames),
        "summary": {
            "total_tasks": total_tasks,
            "total_reward": round(total_reward, 2),
            "avg_latency_ms": round(float(np.mean(latencies)), 1) if latencies else 0.0,
            "avg_energy_j": round(float(np.mean(energies)), 3) if energies else 0.0,
            "violation_rate_pct": round(violations / max(1, total_tasks) * 100, 1),
            "avg_edge_util_pct": round(
                float(np.mean([f["metrics"]["edge_utilization_pct"] for f in step_frames])), 1
            )
            if step_frames
            else 0.0,
        },
        "action_counts": action_counts,
        "frames": step_frames,
    }


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000, log_level="info")
