"""Shared helpers: run the desktop CLI (build/microllm, `make` first) from Python.

MICROLLM_LAUNCHER is an optional command prefix for running the Linux binary from elsewhere,
for example on Windows with WSL:  set MICROLLM_LAUNCHER=wsl -d Ubuntu-22.04
Files are passed as paths relative to the repository root (the working directory of the CLI).
"""
import os
import shlex
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "training"))
TMP = ROOT / "build" / "pytest"


def cli(*args, env=(), stdin=None):
    launcher = shlex.split(os.environ.get("MICROLLM_LAUNCHER", ""))
    cmd = launcher + (["env", *env] if env else []) + ["build/microllm", *map(str, args)]
    r = subprocess.run(cmd, cwd=ROOT, input=stdin, capture_output=True)
    if r.returncode:
        raise RuntimeError(f"{cmd} -> {r.returncode}: {r.stderr.decode(errors='replace')}")
    return r.stdout.decode("utf-8")


def rel(path):
    return Path(path).resolve().relative_to(ROOT).as_posix()
