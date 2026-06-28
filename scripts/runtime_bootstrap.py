#!/usr/bin/env python3
"""Self-contained runtime bootstrap for chart-extract.

Ensures an isolated .runtime/ venv exists with opencv-python, paddleocr,
and any additional dependencies. If the current interpreter already has
them, returns immediately. Otherwise bootstraps via uv and re-execs
inside the venv.

Minimally adapted from zx-calc-benming/scripts/runtime_bootstrap.py.
"""

import os
import subprocess
import sys
import venv


RUNTIME_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".runtime")
REQUIRED_MODULES = ("cv2", "paddleocr", "numpy")
# Pinned packages for reproducible venv creation
RUNTIME_PACKAGES = (
    "opencv-python>=4.13",
    "paddlepaddle",
    "paddleocr>=3.7",
    "numpy>=2.0",
    "pyyaml>=6.0",
)
# Alternative lightweight OCR when PaddleOCR is too heavy
OPTIONAL_PACKAGES = (
    "easyocr>=1.7",
)


def _find_uv() -> str | None:
    for candidate in (
        os.path.expanduser("~/.local/bin/uv"),
        "/usr/local/bin/uv",
    ):
        if os.path.isfile(candidate) and os.access(candidate, os.X_OK):
            return candidate
    return _find_on_path("uv")


def _find_on_path(name: str) -> str | None:
    for d in os.environ.get("PATH", "").split(os.pathsep):
        p = os.path.join(d, name)
        if os.path.isfile(p) and os.access(p, os.X_OK):
            return p
    return None


def _current_python_ready() -> bool:
    """Smoke-test that all REQUIRED_MODULES import successfully."""
    smoke = "; ".join(f"import {m}" for m in REQUIRED_MODULES)
    result = subprocess.run(
        [sys.executable, "-c", smoke],
        capture_output=True,
        timeout=120,
    )
    return result.returncode == 0


def _runtime_ready(python_bin: str) -> bool:
    smoke = "; ".join(f"import {m}" for m in REQUIRED_MODULES)
    result = subprocess.run(
        [python_bin, "-c", smoke],
        capture_output=True,
        timeout=120,
    )
    return result.returncode == 0


def bootstrap_runtime() -> str:
    """Create .runtime/ venv, install packages, return python path."""
    uv = _find_uv()
    if uv is None:
        # Install uv as last resort
        subprocess.run(
            [sys.executable, "-m", "pip", "install", "--user", "uv"],
            check=True,
            timeout=60,
        )
        uv = _find_uv()
        if uv is None:
            raise RuntimeError("Cannot find or install uv")

    # Clean any broken runtime
    if os.path.exists(RUNTIME_DIR):
        import shutil
        shutil.rmtree(RUNTIME_DIR)

    # Create venv
    subprocess.run(
        [uv, "venv", "--python", "3.12", RUNTIME_DIR],
        check=True,
        timeout=30,
    )
    python_bin = os.path.join(RUNTIME_DIR, "bin", "python")

    # Install packages
    subprocess.run(
        [uv, "pip", "install", "--python", python_bin] + list(RUNTIME_PACKAGES),
        check=True,
        timeout=180,
    )

    # Verify
    if not _runtime_ready(python_bin):
        raise RuntimeError(f"Runtime created but smoke test failed: {RUNTIME_DIR}")

    return python_bin


def ensure_runtime_python() -> str:
    """Return path to a Python interpreter with all REQUIRED_MODULES available.

    Fast path: current interpreter already has them.
    Otherwise: check existing .runtime/, or bootstrap fresh one.
    """
    if _current_python_ready():
        return sys.executable

    python_bin = os.path.join(RUNTIME_DIR, "bin", "python")
    if os.path.isfile(python_bin) and _runtime_ready(python_bin):
        return python_bin

    return bootstrap_runtime()
