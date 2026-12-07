# Person 1 — Environment & Simulation

This package contains Person 1's Phase 2 deliverables.

## Files
```text
environment/
  __init__.py
  config.py
  environment.py
  environment_tests.py
results/
  environment_results.md
documentation/
  environment_documentation.md
requirements.txt
```

## Install
```bash
python -m pip install -r requirements.txt
```

## Run a smoke test
```bash
python -c "from environment.environment import EdgeComputingEnvironment; env=EdgeComputingEnvironment(); obs,info=env.reset(seed=42); print('devices:',len(obs)); print('features:',len(obs[0])); print(env.step({i:i%3 for i in range(5)})[4]['metrics'])"
```

## Run tests
```bash
python -m unittest environment.environment_tests -v
```

## Integration note
The `edge_utilization` output is a model-based average CPU-utilization fraction over a configurable measurement window (default: 1 second), including the configured background load and capped at 100%. It is not a physical-server measurement and does not model queue backlog. Offloading energy is device radio energy only. The team must approve the shared state/action/reward/API contract before final integration. Sample results are one-step outputs for seed 42, not multi-episode averages.
