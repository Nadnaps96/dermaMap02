#!/usr/bin/env python3
"""Smoke: prepare→train→package→assert analysis_enabled, then print start commands."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WORKSPACE = Path(os.environ.get("DM_PILOT_WORKSPACE", "/tmp/dm-pilot-smoke"))
PACKAGE = WORKSPACE / "release-package"


def main() -> int:
    os.chdir(ROOT)
    sys.path.insert(0, str(ROOT / "src"))

    if WORKSPACE.exists():
        shutil.rmtree(WORKSPACE)

    cmd = [
        sys.executable,
        "-m",
        "dermamap_acnefusion.research_pilot.cli",
        "all",
        "--workspace",
        str(WORKSPACE),
        "--archive-root",
        "data/archive",
        "--max-images",
        "8",
        "--epochs",
        "1",
        "--global-side-px",
        "96",
        "--tile-side-px",
        "48",
        "--max-tiles",
        "8",
        "--release-id",
        "research-pilot-smoke-v1",
        "--package-root",
        str(PACKAGE),
    ]
    print("RUN", " ".join(cmd), flush=True)
    completed = subprocess.run(cmd, cwd=ROOT)
    if completed.returncode != 0:
        print("PILOT_FAILED", completed.returncode, flush=True)
        return completed.returncode

    os.environ["DERMAMAP_APPROVED_MODEL_PACKAGE"] = str(PACKAGE)
    os.environ["DERMAMAP_ENABLE_ANALYSIS"] = "true"
    os.environ["DERMAMAP_RESEARCH_PILOT_TRUST"] = "true"

    from dermamap_acnefusion.api.app import _runtime_from_settings
    from dermamap_acnefusion.api.settings import Settings

    runtime = _runtime_from_settings(Settings())
    status = runtime.status
    payload = status.model_dump() if hasattr(status, "model_dump") else {"status": str(status)}
    print("RUNTIME", json.dumps(payload, default=str)[:2000], flush=True)
    if not status.analysis_enabled:
        print("ANALYSIS_DISABLED", flush=True)
        return 2
    print("ANALYSIS_OK", flush=True)

    # Start servers if requested
    if os.environ.get("DM_START_SERVERS") == "1":
        api_log = Path("/tmp/dm-api.log")
        web_log = Path("/tmp/dm-web.log")
        env = os.environ.copy()
        env["DERMAMAP_INSTALL_MODEL_RUNTIME"] = "true"
        api = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "uvicorn",
                "dermamap_acnefusion.api.app:app",
                "--host",
                "127.0.0.1",
                "--port",
                "8000",
            ],
            cwd=ROOT,
            env=env,
            stdout=api_log.open("w"),
            stderr=subprocess.STDOUT,
        )
        web_dir = ROOT / "apps" / "web"
        if not (web_dir / "node_modules").exists():
            subprocess.run(["npm", "install"], cwd=web_dir, check=False)
        web = subprocess.Popen(
            ["npm", "run", "dev", "--", "--host", "127.0.0.1", "--port", "5173"],
            cwd=web_dir,
            env=env,
            stdout=web_log.open("w"),
            stderr=subprocess.STDOUT,
        )
        time.sleep(4)
        print(f"API_PID={api.pid}", flush=True)
        print(f"WEB_PID={web.pid}", flush=True)
        print("WEBSITE=http://127.0.0.1:5173", flush=True)
        print("API=http://127.0.0.1:8000", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
