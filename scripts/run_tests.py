import argparse
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")


def run(command):
    started = time.time()
    result = subprocess.run(command, cwd=ROOT, env=os.environ.copy())
    return {"command": command, "returncode": result.returncode,
            "elapsed_seconds": round(time.time() - started, 3), "passed": result.returncode == 0}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-smoke", action="store_true")
    args = parser.parse_args()
    artifacts = ROOT / "artifacts" / datetime.now().strftime("%Y%m%dT%H%M%S")
    artifacts.mkdir(parents=True, exist_ok=True)
    checks = [run([sys.executable, "-m", "pytest", "-q", f"--junitxml={artifacts / 'pytest.xml'}"])]
    if args.model_smoke and checks[0]["passed"]:
        checks.append(run([sys.executable, str(ROOT / "scripts" / "model_smoke.py")]))
    report = {"passed": all(check["passed"] for check in checks),
              "created_at": datetime.now(timezone.utc).isoformat(), "checks": checks}
    (artifacts / "test_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    (ROOT / "artifacts" / "latest.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
