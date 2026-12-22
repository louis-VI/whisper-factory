import threading
import time
from pathlib import Path

import librosa
import torch
from transformers import WhisperForConditionalGeneration, WhisperProcessor

from .data import convert_text, read_jsonl
from .metrics import cer_wer
from .gpu import assert_gpu_compatible


class WhisperEngine:
    def __init__(self):
        self._lock = threading.RLock()
        self._signature = None
        self.model = None
        self.processor = None
        self.device = None
        self.dtype = None

    def load(self, model_path, language="uzbek", task="transcribe", device="auto", bf16=True):
        with self._lock:
            selected_device = "cuda" if device == "auto" and torch.cuda.is_available() else (device if device != "auto" else "cpu")
            if selected_device == "cuda" and not torch.cuda.is_available():
                raise RuntimeError("CUDA 不可用")
            if selected_device == "cuda":
                assert_gpu_compatible()
            signature = (str(model_path), language, task, selected_device, bool(bf16))
            if signature == self._signature:
                return self.info()
            if not Path(model_path).is_dir():
                raise ValueError(f"模型目录不存在：{model_path}")
            self._signature = None
            self.model = None
            self.processor = None
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            self.dtype = torch.bfloat16 if selected_device == "cuda" and bf16 else torch.float32
            self.processor = WhisperProcessor.from_pretrained(model_path, language=language, task=task)
            self.model = WhisperForConditionalGeneration.from_pretrained(model_path, torch_dtype=self.dtype)
            self.model.to(selected_device)
            self.model.eval()
            self.model.config.forced_decoder_ids = None
            self.model.generation_config.forced_decoder_ids = None
            self.model.generation_config.language = language
            self.model.generation_config.task = task
            self.device = selected_device
            self._signature = signature
            return self.info()

    def info(self):
        return {"loaded": self.model is not None, "model": str(self._signature[0]) if self._signature else "",
                "device": self.device or "not_loaded", "dtype": str(self.dtype) if self.dtype else ""}

    def transcribe(self, audio_path, model_path, language="uzbek", task="transcribe", num_beams=1, device="auto", bf16=True):
        with self._lock:
            started = time.perf_counter()
            self.load(model_path, language, task, device, bf16)
            audio, _ = librosa.load(str(audio_path), sr=16000, mono=True)
            features = self.processor.feature_extractor(audio, sampling_rate=16000, return_tensors="pt").input_features
            features = features.to(self.device, dtype=self.dtype)
            with torch.inference_mode():
                generated = self.model.generate(features, max_length=225, num_beams=int(num_beams),
                                                language=language, task=task)
            text = self.processor.batch_decode(generated, skip_special_tokens=True)[0].strip()
            return {"text": text, "model": str(model_path), "device": self.device,
                    "audio_seconds": round(len(audio) / 16000, 3),
                    "elapsed_seconds": round(time.perf_counter() - started, 3)}

    def evaluate(self, manifest, model_path, language="uzbek", task="transcribe", text_script="latin",
                 limit=10, num_beams=1, device="auto", bf16=True):
        records = [row for row in read_jsonl(manifest, limit=limit) if 0.5 <= float(row["duration"]) < 30]
        if not records:
            raise ValueError("评测清单没有符合时长要求的样本")
        predictions = []
        for index, record in enumerate(records, 1):
            result = self.transcribe(record["audio_path"], model_path, language, task, num_beams, device, bf16)
            predictions.append({"id": record.get("id", index), "reference": convert_text(record["text"], text_script),
                                "hypothesis": result["text"], "audio_path": record["audio_path"],
                                "elapsed_seconds": result["elapsed_seconds"]})
        scores = cer_wer([row["reference"] for row in predictions], [row["hypothesis"] for row in predictions])
        return {"metrics": {**scores, "samples": len(predictions), "model": str(model_path)}, "predictions": predictions}
