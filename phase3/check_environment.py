"""Phase 3 environment check for EdgeOffload-RL.

Reports Python version, key package versions, and whether required modules import.
Exits with code 1 if required packages are missing.
"""
from __future__ import annotations

import importlib
import importlib.metadata as metadata
import platform
import sys


REQUIRED = [
    ("torch", "torch"),
    ("numpy", "numpy"),
    ("pandas", "pandas"),
    ("matplotlib", "matplotlib"),
    ("scipy", "scipy"),
    ("sklearn", "scikit-learn"),
    ("shap", "shap"),
    ("lime", "lime"),
]

OPTIONAL = [
    ("gymnasium", "gymnasium"),
]


def pkg_version(module_name: str, dist_name: str) -> str:
    try:
        mod = importlib.import_module(module_name)
    except Exception as exc:
        return f"NOT INSTALLED ({exc.__class__.__name__}: {exc})"
    ver = getattr(mod, "__version__", None)
    if ver:
        return str(ver)
    try:
        return metadata.version(dist_name)
    except Exception:
        return "installed (version unknown)"


def main() -> int:
    print("=== Phase 3 Environment Check ===")
    print(f"Python: {sys.version.replace(chr(10), ' ')}")
    print(f"Executable: {sys.executable}")
    print(f"Platform: {platform.platform()}")
    print()
    missing = []
    print("Required packages:")
    for module_name, dist_name in REQUIRED:
        ver = pkg_version(module_name, dist_name)
        print(f"  - {dist_name} ({module_name}): {ver}")
        if ver.startswith("NOT INSTALLED"):
            missing.append(dist_name)
    print()
    print("Optional packages:")
    for module_name, dist_name in OPTIONAL:
        ver = pkg_version(module_name, dist_name)
        print(f"  - {dist_name} ({module_name}): {ver}")
    print()
    if missing:
        print(f"RESULT: FAIL - missing required packages: {', '.join(missing)}")
        return 1
    print("RESULT: PASS - required packages are importable.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
