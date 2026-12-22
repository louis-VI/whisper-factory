import argparse
import json
import traceback
from dataclasses import asdict, is_dataclass
from pathlib import Path

import torch
from transformers import Seq2SeqTrainer, Seq2SeqTrainingArguments, WhisperForConditionalGeneration, WhisperProcessor

from .config import TrainConfig
from .data import ManifestDataset, SpeechCollator, validate_manifest
from .metrics import MetricsCallback, make_compute_metrics
from .gpu import assert_gpu_compatible


def trainer_state_dict(state):
    return asdict(state) if is_dataclass(state) else dict(vars(state))


def run_training(config: TrainConfig):
    config.validate()
    if config.bf16 and not torch.cuda.is_available():
        raise RuntimeError("BF16 训练需要 CUDA GPU，已拒绝意外回退到 CPU")
    if torch.cuda.is_available():
        assert_gpu_compatible()
    torch.manual_seed(config.seed)
    output_dir = config.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    train_report = validate_manifest(config.train_manifest)
    eval_report = validate_manifest(config.eval_manifest)
    (output_dir / "data_validation.json").write_text(json.dumps(
        {"train": train_report, "eval": eval_report}, ensure_ascii=False, indent=2), encoding="utf-8")
    processor = WhisperProcessor.from_pretrained(config.base_model, language=config.language, task=config.task)
    model = WhisperForConditionalGeneration.from_pretrained(config.base_model)
    model.config.use_cache = False
    model.config.forced_decoder_ids = None
    model.generation_config.language = config.language
    model.generation_config.task = config.task
    model.generation_config.forced_decoder_ids = None
    train_data = ManifestDataset(config.train_manifest, processor, config.text_script)
    eval_data = ManifestDataset(config.eval_manifest, processor, config.text_script)
    do_eval = config.max_steps > 1
    save_strategy = "steps" if config.save_steps <= config.max_steps else "no"
    training_args = Seq2SeqTrainingArguments(
        output_dir=str(output_dir / "checkpoints"),
        per_device_train_batch_size=config.batch_size,
        per_device_eval_batch_size=config.eval_batch_size,
        gradient_accumulation_steps=config.gradient_accumulation,
        learning_rate=config.learning_rate,
        warmup_steps=config.warmup_steps,
        max_steps=config.max_steps,
        lr_scheduler_type="linear",
        bf16=config.bf16,
        gradient_checkpointing=config.gradient_checkpointing,
        eval_strategy="steps" if do_eval else "no",
        eval_steps=config.eval_steps,
        save_strategy=save_strategy,
        save_steps=config.save_steps,
        save_total_limit=config.save_total_limit,
        save_only_model=True,
        predict_with_generate=do_eval,
        generation_max_length=225,
        generation_num_beams=config.num_beams,
        logging_steps=config.logging_steps,
        logging_first_step=True,
        load_best_model_at_end=False,
        report_to=[],
        dataloader_num_workers=config.workers,
        remove_unused_columns=False,
        seed=config.seed,
        data_seed=config.seed,
        optim="adamw_torch",
    )
    trainer = Seq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=train_data,
        eval_dataset=eval_data if do_eval else None,
        data_collator=SpeechCollator(processor),
        compute_metrics=make_compute_metrics(processor) if do_eval else None,
        processing_class=processor,
        callbacks=[MetricsCallback(output_dir)],
    )
    print(json.dumps({"event": "training_started", "run_name": config.run_name,
                      "train_samples": len(train_data), "eval_samples": len(eval_data),
                      "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
                      "bf16": config.bf16}, ensure_ascii=False), flush=True)
    result = trainer.train(resume_from_checkpoint=config.resume_from_checkpoint or None)
    (output_dir / "trainer_state.json").write_text(json.dumps(
        trainer_state_dict(trainer.state), ensure_ascii=False, indent=2), encoding="utf-8")
    final_dir = output_dir / "final"
    if config.save_final:
        trainer.save_model(str(final_dir))
        processor.save_pretrained(str(final_dir))
    summary = {"status": "completed", "run_name": config.run_name,
               "global_step": trainer.state.global_step, "train_runtime": result.metrics.get("train_runtime"),
               "train_loss": result.metrics.get("train_loss"), "train_samples": len(train_data),
               "eval_samples": len(eval_data), "final_model": str(final_dir) if config.save_final else "",
               "log_history": trainer.state.log_history}
    (output_dir / "run_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"event": "training_completed", **{k: v for k, v in summary.items() if k != "log_history"}},
                     ensure_ascii=False), flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description="Whisper Factory training worker")
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    config = TrainConfig.from_dict(json.loads(Path(args.config).read_text(encoding="utf-8")))
    try:
        run_training(config)
    except Exception as exc:
        result = {"status": "failed", "error": str(exc), "traceback": traceback.format_exc()}
        config.output_dir.mkdir(parents=True, exist_ok=True)
        (config.output_dir / "worker_result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        traceback.print_exc()
        return 1
    (config.output_dir / "worker_result.json").write_text(json.dumps({"status": "completed"}, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
