import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from whisper_factory.config import TrainConfig
from whisper_factory.inference import WhisperEngine
from whisper_factory.jobs import JobManager


def main():
    parser = argparse.ArgumentParser(description="Real Whisper one-step training and inference smoke test")
    parser.add_argument("--model", default="/root/model/ug-whisper-test-train3")
    parser.add_argument("--train-manifest", default="/root/Documents/Trae-CN/default/ug-whisper-court/data/manifests/train.jsonl")
    parser.add_argument("--eval-manifest", default="/root/Documents/Trae-CN/default/ug-whisper-court/data/manifests/legal_dev.jsonl")
    parser.add_argument("--output-root", default=str(ROOT / "outputs"))
    parser.add_argument("--run-name", default="smoke-" + datetime.now().strftime("%Y%m%d-%H%M%S"))
    parser.add_argument("--max-steps", type=int, default=1)
    parser.add_argument("--eval-limit", type=int, default=1)
    parser.add_argument("--no-save-final", action="store_true")
    args = parser.parse_args()
    manager = JobManager(args.output_root)
    config = TrainConfig(base_model=args.model, train_manifest=args.train_manifest,
                         eval_manifest=args.eval_manifest, output_root=args.output_root,
                         run_name=args.run_name, max_steps=args.max_steps, batch_size=1,
                         eval_batch_size=1, gradient_accumulation=1, warmup_steps=0,
                         logging_steps=1, eval_steps=1, save_steps=args.max_steps + 1, num_beams=1,
                         workers=0, bf16=True, gradient_checkpointing=True,
                         save_final=not args.no_save_final)
    started = time.time()
    job = manager.start(config)
    print(json.dumps({"event": "smoke_started", "run_name": args.run_name, "pid": job["pid"]}), flush=True)
    while True:
        job = manager.get(args.run_name)
        if job["status"] != "running":
            break
        time.sleep(5)
    if job["status"] != "completed":
        print(manager.logs(args.run_name), flush=True)
        raise RuntimeError(f"Training smoke failed: {job['status']} {job.get('error')}")
    model_path = str(config.output_dir / "final") if not args.no_save_final else args.model
    if not args.no_save_final and not (Path(model_path) / "model.safetensors").is_file():
        raise RuntimeError("Final model.safetensors was not saved")
    engine = WhisperEngine()
    evaluation = engine.evaluate(args.eval_manifest, model_path, text_script=config.text_script,
                                 limit=args.eval_limit, num_beams=1)
    report = {"passed": True, "run_name": args.run_name, "training_status": job["status"],
              "base_model": args.model, "tested_model": model_path,
              "elapsed_seconds": round(time.time() - started, 3),
              "training_log": str(config.output_dir / "training.log"),
              "curves": str(config.output_dir / "curves.png"),
              "evaluation": evaluation["metrics"], "predictions": evaluation["predictions"]}
    path = config.output_dir / "smoke_report.json"
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
