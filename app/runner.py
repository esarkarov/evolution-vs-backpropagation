import json
import os
import subprocess
import sys
from pathlib import Path

WORKER = Path(__file__).resolve().parent / "worker.py"
THREADS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")


def _stop(process):
    if os.name == "nt":
        subprocess.run(["taskkill", "/PID", str(process.pid), "/T", "/F"], capture_output=True)
    else:
        process.kill()


def run_job(job, timeout):
    env = dict(os.environ, **{name: "1" for name in THREADS})
    process = subprocess.Popen([sys.executable, str(WORKER)], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                               stderr=subprocess.PIPE, env=env, text=True)
    try:
        out, err = process.communicate(json.dumps(job), timeout=timeout)
    except subprocess.TimeoutExpired:
        _stop(process)
        process.communicate()
        return dict(ok=False, timed_out=True,
                    error=f"The run was stopped after {timeout} s. Nothing was saved.")
    if process.returncode != 0 or not out.strip():
        return dict(ok=False, error=f"The worker failed: {err.strip()[-400:]}")
    return json.loads(out)
