"""Compatibility loader for the shared Edge Computing environment.

Supports both the team package layout (``environment.config`` and
``environment.environment``) and the flat root layout where ``config.py`` and
``environment.py`` live alongside the project root without modifying either
shared file.
"""
from __future__ import annotations

import importlib
import importlib.util
import sys
import types
from pathlib import Path
from typing import Any


def load_environment_modules() -> tuple[Any, Any]:
    """Return ``(config_module, environment_module)`` without modifying shared files."""
    try:
        config_mod = importlib.import_module("environment.config")
        env_mod = importlib.import_module("environment.environment")
        return config_mod, env_mod
    except ImportError:
        pass

    root_dir = Path(__file__).resolve().parent.parent
    config_path = root_dir / "config.py"
    env_path = root_dir / "environment.py"

    if not config_path.is_file() or not env_path.is_file():
        raise ImportError(
            "Could not import 'environment.config'/'environment.environment' as a package "
            f"and could not find flat 'config.py'/'environment.py' in {root_dir}."
        )

    pkg = sys.modules.get("environment")
    if pkg is None or not hasattr(pkg, "__path__"):
        pkg = types.ModuleType("environment")
        pkg.__path__ = [str(root_dir)]
        pkg.__package__ = "environment"
        sys.modules["environment"] = pkg

    if "environment.config" not in sys.modules:
        cfg_spec = importlib.util.spec_from_file_location("environment.config", config_path)
        if cfg_spec is None or cfg_spec.loader is None:
            raise ImportError(f"Failed to load module spec from {config_path}.")
        config_mod = importlib.util.module_from_spec(cfg_spec)
        sys.modules["environment.config"] = config_mod
        cfg_spec.loader.exec_module(config_mod)
        setattr(pkg, "config", config_mod)
    else:
        config_mod = sys.modules["environment.config"]

    if "environment.environment" not in sys.modules:
        env_spec = importlib.util.spec_from_file_location("environment.environment", env_path)
        if env_spec is None or env_spec.loader is None:
            raise ImportError(f"Failed to load module spec from {env_path}.")
        env_mod = importlib.util.module_from_spec(env_spec)
        sys.modules["environment.environment"] = env_mod
        env_spec.loader.exec_module(env_mod)
        setattr(pkg, "environment", env_mod)
    else:
        env_mod = sys.modules["environment.environment"]

    return config_mod, env_mod
