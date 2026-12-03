# Transcription Service

[![CI](https://github.com/rizwan-rizu/audio-transcription-pipeline/actions/workflows/ci.yml/badge.svg)](https://github.com/rizwan-rizu/audio-transcription-pipeline/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

A small service that takes an audio file, transcribes it with timestamps per segment, and returns a clean transcript for downstream use (JSON, SRT subtitles or plain text).

It uses [faster-whisper](https://github.com/SYSTRAN/faster-whisper), which runs OpenAI's Whisper models on the CTranslate2 inference engine. No model training is involved. The work here is the pipeline around the model: input validation, long audio, concurrency, failures, and the shape of the output.

**Measured result:** on a 2019 laptop CPU (Intel Core i5, 8 GB RAM), the `small` model reaches **2.7% word error rate** on a LibriSpeech sample, close to `medium` (2.5%), in about **a third of the processing time**. `medium` runs slower than real time on that machine. See [Results](#results).

## How it works

```mermaid
flowchart LR
    C([Client]) --> API["FastAPI<br/>app/api.py"]
    API -->|"declared size over limit"| E413["413"]
    API -->|"jobs: queue full"| E429["429 + Retry-After"]
    API --> SAVE["Stream upload to disk<br/>app/storage.py"]
    SAVE --> V["Validate with FFmpeg<br/>app/audio.py"]
    V -->|"not audio, or too long"| E4["400 / 413"]
    V -->|"sync: clip up to 2 min"| T
    V -->|"jobs: any length"| Q["Queue and worker<br/>app/jobs.py"]
    Q -->|"retries, crash recovery"| T["faster-whisper<br/>VAD, one slot per run"]
    T --> P["Post-process<br/>app/postprocess.py"]
    P --> O["JSON / SRT / TXT"]
```

Errors are returned before any transcription work starts. Short clips are transcribed during the request; long files become background jobs that report progress and are retried if they fail.

## Quick start (macOS / Linux)

Requires Python 3.10+. No system FFmpeg needed (PyAV bundles it).

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Make a test recording (macOS has text-to-speech built in; this also produces an AIFF file,
# which shows that format handling is not limited to WAV/MP3)
say -o samples/sample.aiff "One day the Hare laughed at the short feet and slow speed of the Tortoise. The Tortoise replied: You may be as fast as the wind, but I will beat you in a race! The Hare thought this idea was impossible and he agreed to the proposal. It was agreed that the Fox should choose the course and decide the end. The day for the race came, and the Tortoise and Hare started together. The Tortoise never stopped for a moment, walking slowly but steadily, right to the end of the course. The Hare ran fast and stopped to lie down for a rest. But he fell fast asleep. Eventually, he woke up and ran as fast as he could. But when he reached the end, he saw the Tortoise there already, sleeping comfortably after her effort."

# Command line
python transcribe.py samples/sample.aiff
python transcribe.py samples/sample.aiff --format srt

# API (the first start downloads the model weights)
uvicorn app.api:create_app --factory --port 8000
# open http://localhost:8000/docs for interactive API docs

# Tests (no model download needed, the model is faked) and lint
pytest
ruff check .
```

## API

| Method | Path | What it does |
|---|---|---|
| `POST` | `/v1/transcribe` | Synchronous. For short clips (≤ 120 s by default). Returns the transcript directly. |
| `POST` | `/v1/jobs` | Asynchronous. Validates and stores the file, queues it, returns `202` with a job ID and a `Location` header. |
| `GET` | `/v1/jobs/{id}` | Job status: `queued`, `processing` (with `progress`), `completed` or `failed` (with `error` and whether it is `retryable`). |
| `GET` | `/v1/jobs/{id}/transcript` | The result. `?format=json` (default), `srt` or `txt`. `409` if not finished yet. |
| `POST` | `/v1/jobs/{id}/retry` | Manually retry a job that failed with a transient error. |
| `GET` | `/health` | Liveness, model name and queue depth. |

Uploads are `multipart/form-data` with `file`, plus optional `language` (ISO code like `en`; omitted = auto-detect) and `word_timestamps` (`true`/`false`).

```bash
curl -F "file=@samples/sample.aiff" http://localhost:8000/v1/transcribe
curl -F "file=@long-meeting.mp3" http://localhost:8000/v1/jobs
curl http://localhost:8000/v1/jobs/<id>
curl "http://localhost:8000/v1/jobs/<id>/transcript?format=srt"
```

Example response (trimmed):

```json
{
  "text": "Hello, this is a short test of the transcription pipeline.",
  "language": "en",
  "language_probability": 0.98,
  "duration": 4.1,
  "model": "faster-whisper/base",
  "segments": [
    {"id": 0, "start": 0.0, "end": 3.8, "text": "Hello, this is a short test of the transcription pipeline.",
     "low_confidence": false, "avg_logprob": -0.21, "no_speech_prob": 0.01}
  ],
  "stats": {"segment_count": 1, "low_confidence_count": 0}
}
```

Errors always come back as `{"error": "<Type>", "detail": "<message>"}`: `400` unreadable audio, `413` file too large or too long, `429` busy (with `Retry-After`).

## Code layout

| File | Responsibility |
|---|---|
| `app/config.py` | All settings, read from environment variables |
| `app/errors.py` | Error types, split into **permanent** (bad input) and everything else (transient) |
| `app/audio.py` | Validates input by probing it with FFmpeg: real audio, non-empty, within limits |
| `app/transcriber.py` | The faster-whisper wrapper behind a small `Transcriber` interface |
| `app/postprocess.py` | Cleans model output, flags low-confidence segments, renders JSON/SRT/TXT |
| `app/storage.py` | Local storage for audio, job records and transcripts (atomic writes) |
| `app/jobs.py` | Queue, workers, bounded concurrency, retries with backoff, crash recovery |
| `app/api.py` | FastAPI routes and error-to-HTTP mapping |
| `transcribe.py` | CLI using the same pipeline |
| `scripts/benchmark.py` | Measures WER, speed and memory per model size (see Evaluation) |
| `scripts/metrics.py` | Word error rate calculation |
| `scripts/prepare_librispeech.py` | Picks a fixed, speaker-balanced LibriSpeech sample |
| `eval/own/` | Reference passages for your own recordings |
| `docs/DESIGN.md` | Design decisions, job lifecycle and scaling plan |

## Design

The full reasoning, with the alternatives I considered and the trade-offs, is in [docs/DESIGN.md](docs/DESIGN.md). In short:

- **Local faster-whisper, not a hosted API.** No API key or per-minute cost, audio stays on the machine, and no vendor file-size limit. The cost is running the compute myself.
- **Validate at the boundary.** Every upload is opened with FFmpeg and must contain real audio within the limits; the file extension is never trusted.
- **Long audio is two problems.** Voice activity detection skips silence for the model; async jobs with progress keep the HTTP side responsive.
- **Two predictable endpoints** rather than one whose response changes with file length.
- **Bounded concurrency and back-pressure.** One limit on concurrent transcriptions, oversized uploads rejected before the body is read, queue places reserved before saving, and `429` when full.
- **Permanent vs transient failures.** Bad input fails at once; anything else is retried with backoff, and unfinished jobs recover after a restart.
- **Output built for downstream use.** Clean text, sane timestamps and a low-confidence flag on doubtful segments, as JSON, SRT or plain text.

DESIGN.md also covers the job lifecycle and how the service would scale to production.

## Evaluation

The tests check the pipeline logic with a fake model. Accuracy and speed of the real model are measured separately, on two sets:

- **LibriSpeech test-clean**: 20 clips spread across speakers, from the standard public speech benchmark (CC BY 4.0). Clean read speech, so results can be compared with published figures.
- **Own recordings**: 10 passages read on a laptop microphone, with a non-American accent. Closer to what a real user would upload.

For each model size, `scripts/benchmark.py` records word error rate (WER), real-time factor (processing time ÷ audio length), model load time and peak memory.

```bash
# 1. LibriSpeech sample (download test-clean.tar.gz from https://www.openslr.org/12 and extract it)
python -m scripts.prepare_librispeech ~/Downloads/LibriSpeech/test-clean

# 2. Record eval/own/NN.txt as eval/own/NN.m4a (instructions in eval/own/README.md)

# 3. Run
python -m scripts.benchmark --models tiny base small medium
```

Results go to `results/summary.md` and, per clip with reference and hypothesis side by side, `results/benchmark.csv`.

## Results

Measured on 1 December 2026 on an Intel Core i5-8257U (2019 MacBook Pro, 4 cores / 8 threads, 8 GB RAM), CPU only, int8, beam size 5, VAD on. Full output: [`results/summary.md`](results/summary.md).

| Model | WER, LibriSpeech (20 clips) | WER, own recordings (10 clips) | Real-time factor | Processing per audio hour | Load time | Peak memory |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| tiny | 6.3% | 0.9% | 0.09 | 5 min | 1.1 s | 343 MB |
| base | 3.9% | 0.6% | 0.14 | 9 min | 1.3 s | 399 MB |
| small | 2.7% | 0.3% | 0.37 | 22 min | 3.8 s | 836 MB |
| medium | 2.5% | 0.9% | 1.11 | 67 min | 9.4 s | 1,910 MB |

Real-time factor and processing time are from the LibriSpeech set; the own-recording set ran at similar speed.

**What this shows**

- **`small` is the best accuracy-for-cost point on this hardware.** Going from `small` to `medium` cuts LibriSpeech WER from 2.7% to 2.5% but triples processing time and more than doubles memory. On a 20-clip sample, a 0.2-point difference is within noise.
- **`medium` is slower than real time on a laptop CPU** (an hour of audio takes 67 minutes), so it only makes sense on a GPU.
- **The own recordings scored better than LibriSpeech**, which I didn't expect. They are short, modern, scripted sentences read clearly in a quiet room; LibriSpeech is audiobook text with older vocabulary and more varied recording conditions. So the honest conclusion is that clear, scripted speech is easy for Whisper even with a non-American accent, not that accents are solved. Noise and unscripted speech are the harder test, and the next thing to measure. With 344 reference words, the differences between models on this set (0.3% vs 0.9%) are one error versus three.
- **Numbers cost points.** One of `medium`'s errors was writing "2 cloves" where the reference said "two cloves", because WER here does not normalise numbers.

**Latency on the sync endpoint.** `/v1/transcribe` accepts clips up to 2 minutes. At the measured real-time factors, a full 2-minute clip takes about 11 s on `tiny`, 17 s on `base`, 44 s on `small` and 133 s on `medium` on this machine. That is why `base` is the default: it keeps the synchronous path well under half a minute on modest hardware. `WHISPER_MODEL=small` is the better choice where accuracy matters more than response time, or on faster CPUs.

### Cost: self-hosted vs a hosted API

Published prices for recorded (non-streaming) transcription, checked on 1 December 2026:

| Service | Price per audio hour | Source |
| --- | ---: | --- |
| AssemblyAI Universal-2 | $0.15 | [assemblyai.com/pricing](https://www.assemblyai.com/pricing) |
| AssemblyAI STT-3.7 | $0.21 | [assemblyai.com/pricing](https://www.assemblyai.com/pricing) |
| OpenAI gpt-transcribe | $0.27 ($0.0045/min) | [OpenAI model page](https://developers.openai.com/api/docs/models/gpt-transcribe) |
| Deepgram Nova-3 (monolingual, pay as you go) | $0.29 ($0.0048/min) | [deepgram.com/pricing](https://deepgram.com/pricing) |
| OpenAI whisper-1 (marked deprecated) | $0.36 ($0.006/min) | [OpenAI model page](https://developers.openai.com/api/docs/models/whisper-1) |

Self-hosted cost per audio hour is roughly **real-time factor × server price per hour**, if the server is kept busy. Working backwards from the measured real-time factors, a server would have to cost less than this per hour to beat OpenAI's gpt-transcribe ($0.27 per audio hour), assuming it runs at the same speed as this laptop and is fully used:

| Model | Real-time factor | Break-even server price |
| --- | ---: | ---: |
| tiny | 0.09 | $3.00 / hour |
| base | 0.14 | $1.93 / hour |
| small | 0.37 | $0.73 / hour |
| medium | 1.11 | $0.24 / hour |

The catch is utilisation: an API charges only for audio sent, while a server costs the same idle or busy. In practice:

- **Use a hosted API** for low or spiky volume, when you'd rather not run infrastructure, or when you need features this service doesn't have (speaker labels, streaming, the vendors' newer models). I haven't measured the APIs' accuracy on these sets, so I'm not comparing them on WER.
- **Self-host** when volume is steady enough to keep a server busy, when audio must not leave your infrastructure (recordings often contain personal data), or when you need control a vendor doesn't give, such as file-size limits or segment timestamps on every model.

Prices change often; check the linked pages before relying on them.

How the numbers are made fair:
- Each model runs in its own process, so its memory figure isn't inflated by the model before it.
- The model download is done before timing, so it isn't counted as load time; one warm-up transcription runs before timing starts.
- The language is fixed to English, so language-detection mistakes don't mix into WER.
- Text is normalised (case and punctuation) before comparing. Numbers are not, so "six" vs "6" counts as an error; the own-recording passages avoid digits for that reason.
- WER is corpus-level (total errors ÷ total reference words), so long clips weigh more than short ones.

## Limitations and next steps

- In-process queue and local disk: fine for one machine, but jobs can't be spread across servers (see above).
- No speaker diarization. Next step: pyannote or WhisperX.
- Word timestamps (`word_timestamps=true`) are approximate. For subtitle-grade word timing I'd add forced alignment (for example WhisperX's wav2vec2 alignment).
- The evaluation set is small (20 + 10 clips), so WER differences of a point or two between models aren't meaningful. Next step: a larger set with noisy audio and more accents, run whenever the model or settings change.
- **Known trade-off: short clips can wait behind long jobs.** Sync requests and background jobs share the same transcription slots. With `WORKERS=1`, a long job holds the only slot, so a sync request waits up to 30 s and then gets `429`. I kept it this way because it keeps the hardware from being overloaded with one simple rule. The fix, if short clips matter more, is to reserve a slot for sync requests or give short work its own queue.
- CPU-only by default. `WHISPER_DEVICE=cuda` with `WHISPER_COMPUTE_TYPE=float16` on a GPU machine, and `WHISPER_MODEL=small` or larger for better accuracy.
- No auth on the API.
- FFmpeg parses files from untrusted users. In production I'd restrict accepted formats to the ones actually needed and run decoding in an isolated worker.
- The low-confidence thresholds are Whisper's defaults. They should be tuned on real recordings.

## Configuration

| Variable | Default | Notes |
|---|---|---|
| `WHISPER_MODEL` | `base` | `tiny`, `base`, `small`, `medium`, `large-v3`, … Bigger is more accurate and slower |
| `WHISPER_DEVICE` / `WHISPER_COMPUTE_TYPE` | `cpu` / `int8` | `cuda` / `float16` on a GPU |
| `VAD_FILTER` | `true` | Skip silence |
| `CONDITION_ON_PREVIOUS_TEXT` | `true` | Set `false` if long files produce repetition loops |
| `WORKERS` | `1` | Concurrent transcriptions |
| `MAX_QUEUE_SIZE` | `20` | Beyond this, new jobs get `429` |
| `MAX_ATTEMPTS` / `RETRY_BASE_DELAY_S` | `3` / `2` | Retry policy |
| `MAX_UPLOAD_MB` / `MAX_DURATION_S` | `200` / `14400` | Input limits |
| `SYNC_MAX_DURATION_S` | `120` | Longer files must use `/v1/jobs` |
| `DATA_DIR` | `data` | Where audio, job records and transcripts are stored |

## Testing

`pytest` runs in seconds without downloading a model: a fake transcriber stands in for Whisper, and test audio is generated (sine-wave WAVs, stereo, corrupt bytes, a text file renamed `.mp3`). The tests cover format validation, timestamp clean-up, SRT output, the job lifecycle, retries, giving up after the maximum attempts, crash recovery, back-pressure and the HTTP status codes. Model accuracy and speed are measured separately with the evaluation scripts (see Evaluation).

GitHub Actions runs `ruff check .` and the full test suite on Python 3.10 and 3.12 for every push to `main` and every pull request (`.github/workflows/ci.yml`).

## License

[MIT](LICENSE). The LibriSpeech clips used for evaluation are CC BY 4.0 (see `eval/librispeech/SOURCE.md`); they are not included in this repository.
