<div align="center">
  <img src="docs/assets/logo.png" alt="Whisper Factory Logo" width="128">
  <h1>Whisper Factory</h1>
  <p>A visual fine-tuning, evaluation and inference platform for Whisper speech recognition models</p>
  <p><a href="README.md">简体中文</a> | <b>English</b></p>
</div>

A Whisper visual training, evaluation and inference platform inspired by LLaMA-Factory. The training backend is **PyTorch + Hugging Face Transformers `Seq2SeqTrainer`**, the UI is **Gradio**, and inference is also exposed via **FastAPI**.

## Features

- Full-parameter fine-tuning of the Whisper encoder-decoder; BF16, gradient accumulation, gradient checkpointing, and training resume.
- JSONL data validation and preview; supports `none/latin/arabic` writing systems.
- Independent training subprocess; start, stop, job history and complete logs.
- Real-time Train/Eval Loss, CER, WER, LR and Gradient Norm curves; persisted as JSONL/CSV/PNG.
- CER/WER on a fixed validation set with per-sample predictions; web audio upload / recording inference.
- FastAPI health check, job query, stop and audio transcription; Swagger documentation.
- Unit tests, API tests, UI build tests, background job tests and a real-GPU model smoke test.

## SeetaCloud Public Deployment

The production integration entry point is `/root/model/ug-whisper-test-train/service/server.py`. Container port `6008` serves:

- `/`: Whisper Factory visual training, log/Loss curves, evaluation and inference;
- `/asr`: a 30-minute streaming court-hearing recognition page;
- `/v1/transcribe`, `/v1/transcribe/stream`: the original ASR API;
- `/api/health`, `/api/jobs`, `/docs`: training platform API and documentation.

The public address is mapped by SeetaCloud to `0.0.0.0:6008`; there is no need to expose port `7860`.

## One-Click Start on Windows (Local GPU Training)

Prerequisites: Windows 11 + NVIDIA driver (RTX 4060 Ti or better) + Python 3.12.

```powershell
cd D:\WST\whisper-factory
powershell -ExecutionPolicy Bypass -File scripts\install_gpu.ps1   # Install CUDA 12.8 PyTorch and self-check
powershell -ExecutionPolicy Bypass -File start.ps1                 # Start in background, default port 7860
powershell -ExecutionPolicy Bypass -File status.ps1                # Check GPU / active job status
powershell -ExecutionPolicy Bypass -File stop.ps1                  # Stop the platform (running training jobs are unaffected)
```

Open `http://127.0.0.1:7860`. The default base model is the local `D:\WST\ModelHub\asr_model\ug_asr`, which can be overridden with environment variables: `WHISPER_FACTORY_MODEL`, `WHISPER_FACTORY_OUTPUT`, `WHISPER_FACTORY_TRAIN_MANIFEST`, `WHISPER_FACTORY_EVAL_MANIFEST`.

## One-Click Start (Linux Server)

```bash
cd /root/whisper-factory
bash start.sh
```

Open `http://<server-address>:7860`. On AutoDL you can expose instance port `7860` as a custom service or use SSH forwarding:

```bash
ssh -p <SSH_PORT> -L 7860:127.0.0.1:7860 root@<HOST>
```

Then visit `http://127.0.0.1:7860`. API docs are at `/docs`, health check at `/api/health`.

```bash
bash status.sh  # Status
bash stop.sh    # Stop the platform; running training jobs keep going
bash start.sh   # Restart to resume viewing jobs
```

## Data Format

One JSON object per line:

```json
{"id":"sample-001","audio_path":"/absolute/path/audio.wav","text":"reference text","duration":8.3,"domain":"my_dataset"}
```

Requirements: `audio_path` and `text` are required; audio must be decodable by librosa/soundfile; training uses samples in `[0.5, 30)` seconds. Split train/dev/test in advance and never leak test audio into the training set.

## Using the UI

1. **Train**: the model directory defaults to `/root/model/ug-whisper-test-train3`; fill in the train/eval manifests, validate the data first, then start.
2. **Live output**: select a job; the page refreshes logs and curves every 3 seconds.
3. **Evaluate**: point the model directory to `outputs/<job>/final`, compute CER/WER and inspect predictions.
4. **Inference**: upload audio or record, and view the transcript, latency and device. GPU inference is paused while training is running to avoid OOM.

When Whisper has no native Uyghur token, the baseline `uzbek` token is used. This is only a language-control token and does not convert text into Uzbek. Metrics from legal synthetic data must not be presented as real court-hearing metrics.

## Training Output

```text
outputs/<run_name>/
├── run_config.json
├── job.json
├── training.log
├── data_validation.json
├── metrics.jsonl
├── metrics.csv
├── curves.png
├── trainer_state.json
├── run_summary.json
├── checkpoints/
└── final/
```

## API Examples

```bash
curl http://127.0.0.1:7860/api/health
curl -F 'file=@/path/audio.wav' -F 'model_path=/root/model/ug-whisper-test-train3' \
  http://127.0.0.1:7860/api/v1/transcribe
```

You may set `WHISPER_FACTORY_API_KEY`; once set, the stop-job and transcription APIs require the `X-API-Key` header.

## Testing

```bash
cd /root/whisper-factory
/root/miniconda3/bin/python scripts/run_tests.py
# Real model: 1-step full-parameter BF16 training, save final, load final and run inference evaluation
/root/miniconda3/bin/python scripts/run_tests.py --model-smoke
```

Reports are written to `artifacts/latest.json`; see `docs/TEST_REPORT.md` for detailed acceptance notes. The model smoke test writes a ~1 GB final model, so reserve disk space.

## Boundary with whisper.cpp

whisper.cpp is a GGML/GGUF inference project and does not provide the full-parameter Transformers training required by this workflow. This platform keeps PyTorch training and FastAPI inference and does not force whisper.cpp into the critical path; GGUF conversion and whisper.cpp benchmarking may be added independently later.

## One-Click Public Start for the Current Instance (6008)

```bash
cd /root/whisper-factory
bash start_public.sh
```

Public URL: https://uu661606-dmt0dxw4vwtzt6wtss2etpe5hqzw4vpa-7966e824316e.weste.seetacloud.com:8443

Use `bash status_public.sh` and `bash stop_public.sh` for status and shutdown. See [docs/PUBLIC_STARTUP.md](docs/PUBLIC_STARTUP.md) for details and [docs/PUBLIC_TEST_REPORT.md](docs/PUBLIC_TEST_REPORT.md) for the acceptance record.