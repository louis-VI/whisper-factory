import argparse
import json
import time
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("--config", required=True)
args = parser.parse_args()
config = json.loads(Path(args.config).read_text(encoding="utf-8"))
output = Path(config["output_root"]) / config["run_name"]
(output / "metrics.jsonl").write_text(json.dumps({"step": 1, "loss": 1.0}) + "\n", encoding="utf-8")
if config["max_steps"] > 10:
    time.sleep(30)
(output / "worker_result.json").write_text(json.dumps({"status": "completed"}), encoding="utf-8")
print("fake worker completed", flush=True)
