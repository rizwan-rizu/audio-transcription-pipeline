# Design

How the transcription service is built, and why. The [README](../README.md) covers setup, the API and the measured results; this document covers the decisions behind the code and how it would change at scale.

- [Request flow](#request-flow)
- [Design decisions](#design-decisions)
- [Job lifecycle](#job-lifecycle)
- [Scaling to production](#scaling-to-production)

## Request flow

See the diagram in the [README](../README.md#how-it-works). Every request goes through the same validation, transcription and post-processing code, whether it comes from the sync endpoint, a background job or the CLI.

## Design decisions

**1. faster-whisper, running locally, rather than a hosted API.**
Whisper handles punctuation, casing and many languages out of the box, and returns segment timestamps natively. faster-whisper runs the same models more efficiently and supports int8 on CPU, so it runs on a laptop. I chose local over a hosted API because anyone can run this repo without an API key or cost, audio never leaves the machine, and there is no vendor file-size limit (OpenAI's transcription API, for example, caps uploads at 25 MB and only returns timestamps from its `whisper-1` model). The cost is that I manage compute myself, and CPU is much slower than GPU. The engine sits behind the `Transcriber` interface, so a hosted backend could be added without touching the pipeline.

**2. Format handling: normalise at the boundary, never trust the extension.**
Every file is opened with FFmpeg (through PyAV) and checked for a real audio stream, a non-zero duration and the size and duration limits. A text file renamed to `.mp3` is rejected with a clear `400`, not a stack trace from deep inside the model. Anything FFmpeg can read is accepted (WAV, MP3, M4A, FLAC, OGG, AIFF, video with an audio track), and faster-whisper decodes it to 16 kHz mono, which is what Whisper expects. Adding a new format therefore needs no new code. Stereo is downmixed. For call recordings with one speaker per channel, I would transcribe each channel separately instead.

**3. Long audio.**
Whisper processes audio in 30-second windows, so length is really two problems: model quality and service behaviour.
- *Model:* voice activity detection (Silero VAD, built into faster-whisper) skips silence. That saves compute and reduces Whisper's tendency to invent text during silent stretches. `CONDITION_ON_PREVIOUS_TEXT` can be switched off if a long file falls into a repetition loop.
- *Service:* an HTTP request should not stay open for an hour of audio. The sync endpoint is capped (120 s by default) and tells the client to use `/v1/jobs` instead. Jobs report progress as segments come out of the model, because faster-whisper yields segments lazily rather than all at the end.

**4. Two endpoints instead of one.**
Short clips go to `/v1/transcribe` and get the transcript straight back. Anything long goes to `/v1/jobs`. I thought about a single endpoint that decides for itself based on file length, but then the response would sometimes be a transcript and sometimes a job ID, so every client would need to handle both anyway. Two endpoints keep each response predictable. `/v1/jobs` works for any length, so if a client doesn't know how long its file is, that's the safe choice. Long term I'd move to a single async endpoint with webhooks (see "API" under [Scaling to production](#scaling-to-production)), with the sync endpoint kept only as a shortcut for very short clips.

**5. Bounded concurrency and back-pressure.**
Transcription is CPU/GPU-bound, so running more of them at once than the hardware can handle just makes every one slower. A single semaphore (`WORKERS`, default 1) bounds model use for both sync requests and background jobs. Oversized uploads are rejected from the `Content-Length` header before the body is read (FastAPI otherwise receives the whole multipart body before a route runs, so a limit checked inside the route would only apply after every byte had arrived). Uploads without a declared length are still caught by a byte count while the file is copied to job storage in 1 MB chunks. A place in the queue is reserved *before* the upload is saved and validated, and given back if that fails, so uploads arriving at the same moment can't all slip past the limit. When the queue is full (`MAX_QUEUE_SIZE`), new work gets `429` with `Retry-After` instead of being accepted and then timing out. Work that has already been accepted is never dropped.

**6. Failures: permanent vs transient.**
Bad input is rejected *before* queueing, while the client is still connected. In the worker:
- **Permanent errors** (corrupt or invalid audio): fail immediately. Retrying gives the same result.
- **Anything else** (model crash, memory, I/O): retried with exponential backoff (2 s, 4 s, …) up to `MAX_ATTEMPTS`. After that the job is `failed` but marked `retryable`, and `POST /v1/jobs/{id}/retry` re-runs it.
- **Crash recovery:** on startup, jobs left `queued` or `processing` are queued again. A job that has already used all its attempts, for example one that keeps running the process out of memory, is failed instead of looping across restarts.

I treat unknown errors as transient on purpose: retrying a broken job wastes a couple of attempts, while giving up on a recoverable job loses work.

**7. Storage.**
Local disk, laid out the way production would be: `audio.*` (→ object storage), `job.json` (→ database row), `transcript.json` (→ database or object storage). Job records are written atomically (temp file plus rename), so a crash never leaves a half-written record behind. Synchronous requests keep no audio. Job IDs are validated before being used in paths, which blocks path traversal.

**8. Output built for downstream use.**
The transcript is cleaned (whitespace, empty segments), timestamps are kept sane (never negative, end ≥ start, within the file), and each segment carries `low_confidence`. That flag reuses the thresholds Whisper applies internally (`avg_logprob < -1.0` or `no_speech_prob > 0.6`), so a downstream step can send doubtful lines for review instead of trusting every line equally. JSON for systems, SRT for subtitles, TXT for search and LLM input.

## Job lifecycle

States and transitions for a background job (`app/jobs.py`). Bad input never gets this far: it is rejected at upload, before a job exists.

```mermaid
stateDiagram-v2
    [*] --> queued: upload validated
    queued --> processing: picked up
    processing --> completed: transcript saved
    processing --> queued: transient error or restart, retried
    processing --> failed: permanent error or out of attempts
    failed --> queued: manual retry
    completed --> [*]
```

"Manual retry" is `POST /v1/jobs/{id}/retry`, allowed only for jobs that failed with a transient error. A job interrupted by a restart counts the interrupted attempt, so one that keeps crashing the process ends in `failed` instead of looping across restarts.

## Scaling to production

The code in this repo runs on one machine. The states and rules stay the same at scale; the pieces underneath change.

**Concurrent uploads.** Clients upload straight to object storage using presigned URLs, so API servers never stream audio bytes and stay small and stateless. The API then creates a job and puts a message on a queue (SQS, or Redis/RabbitMQ). A separate pool of GPU workers pulls from the queue and autoscales on queue depth. Per-client rate limits and quotas stop one tenant from starving everyone else. Short clips can go to a priority queue so they aren't stuck behind hour-long files.

**Storage.** Audio in S3 (or GCS) with encryption and a lifecycle rule that deletes originals after N days, because recordings often contain personal data. Job metadata in Postgres. Transcripts as JSONB in Postgres if they are queried, or in S3 if they are large and only fetched whole. Transcript text can be indexed for search.

**Retries and recovery.** The same permanent/transient split. Workers take a lease on a job (the queue's visibility timeout): if a worker dies, the lease expires and another worker picks the job up. Jobs that use up their attempts go to a dead-letter queue with alerting. Processing is idempotent per job ID (one job ID, one transcript), so a duplicate delivery doesn't create duplicate work. Very long files are split at silences and each chunk is checkpointed, so a retry resumes rather than starting again.

**API.** The async job pattern shown here is the core: `POST` returns `202` and a job ID, the client polls or registers a **webhook** to be notified on completion. Add API-key or OAuth auth, an `Idempotency-Key` header so retried uploads don't create duplicate jobs, versioned routes (`/v1`), consistent error bodies, and the OpenAPI spec (already generated at `/docs`) as the contract.

```mermaid
flowchart LR
    C([Client]) -->|"1. ask for an upload URL"| API["API servers<br/>stateless"]
    C -->|"2. upload audio directly"| S3[("Object storage<br/>encrypted, auto-delete")]
    API -->|"3. create job"| DB[("Postgres<br/>jobs and transcripts")]
    API -->|"4. enqueue"| MQ["Queue<br/>SQS or Redis"]
    MQ --> W["GPU workers<br/>scale on queue depth"]
    W -->|"read audio"| S3
    W -->|"save status and transcript"| DB
    MQ -->|"attempts used up"| DLQ["Dead-letter queue<br/>with alerting"]
    W -->|"job finished"| WH["Webhook to the client"]
```
