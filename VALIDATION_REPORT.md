# Person 1 Environment — Validation Report

## Scope
Validation of the Person 1 environment package against the Phase 2 task sheet:
- Python simulation for device, Local, Edge, and Cloud execution
- Task size, CPU demand, battery, Edge load, latency, and deadlines
- Latency, device-side energy, and Edge resource-utilization calculations
- Shared state/action/reward/reset/step interface
- Required code, test, result, and documentation files

## Implemented contract
- Five devices by default.
- Actions: `0 = Local`, `1 = Edge`, `2 = Cloud`.
- Nine observation features in the canonical order defined by `OBSERVATION_FEATURES`.
- `reset(seed)` returns per-device observations and metadata.
- `step(actions)` requires exactly one valid action per device and returns observations, per-device rewards, termination flags, and metrics.
- Device-side energy is modeled; data-center energy is not included.

## Edge utilization definition
`edge_utilization` is a modeled average CPU-utilization fraction over a configurable fixed measurement window (default 1.0 second):
`min(max_load_fraction, initial_load_fraction + edge_work / (edge_cpu_capacity * measurement_window))`.

The initial 20% is an explicit assumed background load. The estimate is bounded at 100%. It is not measured hardware telemetry and does not separately model queue backlog.

## Verification performed
- Unit tests: 15 passed, 0 failed.
- Python module compilation: passed.
- Four deterministic one-step scenarios rerun with seed 42: All Local, All Edge, All Cloud, Mixed.
- The scenario metrics and per-device rewards are recorded in `results/environment_results.md`.
- Edge-utilization tests cover the formula, no simulated Edge work, saturation at capacity, invalid measurement windows, and competition between Edge tasks.

## Important limitations
- This is a simplified software simulation, not a calibrated physical testbed.
- Edge and Cloud CPU capacity is divided equally among tasks selecting that destination in the same step.
- Cloud/Edge energy consumption is excluded; only device-side radio energy is modeled for offloading.
- The default results are one-step examples, not statistically meaningful averages over many episodes.
- The team must approve the shared state/action/reward/API contract before integrating the learning agents.

## Re-run
From the project root:
```bash
python -m unittest environment.environment_tests -v
python -m compileall -q environment
```
