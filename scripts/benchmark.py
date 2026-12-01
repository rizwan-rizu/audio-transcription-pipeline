"""Benchmark speed, memory and accuracy for each Whisper model size.

    python -m scripts.benchmark --sets eval/librispeech eval/own --models tiny base small medium

An evaluation set is a folder of audio files, each with a reference transcript of
the same name (clip.flac + clip.txt). For every model this records:

- load time      how long the model takes to load (the download is done beforehand
                 and not counted)
- real-time factor (RTF)  processing time / audio length; 0.25 = four times faster
                 than real time
- peak memory    highest resident memory of the process
- WER            word error rate against the reference transcripts

Each model runs in its own process, so its memory figure isn't inflated by the
model that ran before it. One warm-up transcription runs before timing starts.
Results go to results/benchmark.csv (one row per clip) and results/summary.md.
"""

import argparse
import csv
import dataclasses
import json
import os
import platform
import resource
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Tuple

from scripts.metrics import WordErrors, combine, word_errors

AUDIO_EXTENSIONS = {".wav", ".flac", ".mp3", ".m4a", ".aiff", ".aif", ".ogg", ".webm", ".caf"}
CSV_FIELDS = [
    "model", "set", "clip", "duration_s", "processing_s", "rtf",
    "ref_words", "substitutions", "deletions", "insertions", "wer", "reference", "hypothesis",
]


def find_clips(set_dir: Path) -> List[Tuple[str, Path, str]]:
    """(clip id, audio path, reference text) for every audio file that has a .txt beside it."""
    clips = []
    for audio in sorted(set_dir.iterdir()):
        if audio.suffix.lower() not in AUDIO_EXTENSIONS:
            continue
        ref = audio.with_suffix(".txt")
        if not ref.exists():
            print(f"  skipping {audio.name}: no {ref.name}", file=sys.stderr)
            continue
        clips.append((audio.stem, audio, ref.read_text(encoding="utf-8").strip()))
    return clips


def peak_memory_mb() -> float:
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # macOS reports bytes, Linux reports kilobytes.
    return peak / (1024 * 1024) if sys.platform == "darwin" else peak / 1024


# Worker: one model, in its own process

def run_worker(model: str, sets: List[Path], language: str, out_json: Path) -> None:
    from faster_whisper.utils import download_model

    from app.audio import probe
    from app.config import Settings
    from app.postprocess import build_transcript
    from app.transcriber import WhisperTranscriber

    settings = dataclasses.replace(Settings.from_env(), model_size=model)
    print(f"[{model}] downloading if needed...", file=sys.stderr)
    download_model(model)  # so the download isn't counted as load time

    transcriber = WhisperTranscriber(settings)
    start = time.perf_counter()
    transcriber.warm_up()
    load_s = time.perf_counter() - start

    clips = [(s.name, *clip) for s in sets for clip in find_clips(s)]
    if not clips:
        raise SystemExit("no clips found")
    transcriber.transcribe(clips[0][2], language=language)  # warm-up, not timed

    rows = []
    for n, (set_name, clip_id, audio, reference) in enumerate(clips, start=1):
        duration = probe(audio).duration_s
        start = time.perf_counter()
        raw = transcriber.transcribe(audio, language=language)
        elapsed = time.perf_counter() - start
        hypothesis = build_transcript(raw)["text"]
        errs = word_errors(reference, hypothesis)
        rows.append({
            "model": model, "set": set_name, "clip": clip_id,
            "duration_s": round(duration, 2), "processing_s": round(elapsed, 2),
            "rtf": round(elapsed / duration, 3),
            "ref_words": errs.reference_words, "substitutions": errs.substitutions,
            "deletions": errs.deletions, "insertions": errs.insertions,
            "wer": round(errs.wer, 4), "reference": reference, "hypothesis": hypothesis,
        })
        print(f"[{model}] {n}/{len(clips)} {set_name}/{clip_id}: WER {errs.wer:.1%}, "
              f"RTF {elapsed / duration:.2f}", file=sys.stderr)

    out_json.write_text(json.dumps({
        "model": model,
        "load_s": round(load_s, 2),
        "peak_memory_mb": round(peak_memory_mb()),
        "device": settings.device,
        "compute_type": settings.compute_type,
        "beam_size": settings.beam_size,
        "vad_filter": settings.vad_filter,
        "rows": rows,
    }))


# Coordinator: runs each model, then writes the CSV and summary

def hardware_description() -> str:
    cpu = platform.processor() or platform.machine()
    memory = ""
    if sys.platform == "darwin":
        try:
            cpu = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"],
                                 capture_output=True, text=True, check=True).stdout.strip() or cpu
            mem_bytes = int(subprocess.run(["sysctl", "-n", "hw.memsize"],
                                           capture_output=True, text=True, check=True).stdout)
            memory = f", {mem_bytes / 1024 ** 3:.0f} GB RAM"
        except (OSError, subprocess.CalledProcessError, ValueError):
            pass
    return f"{cpu}, {os.cpu_count()} logical cores{memory}, {platform.system()} {platform.release()}"


def summarise(results: List[dict], hardware: str, language: str) -> str:
    try:
        from importlib.metadata import version
        fw_version = version("faster-whisper")
    except Exception:
        fw_version = "unknown"
    first = results[0]
    sets = sorted({r["set"] for res in results for r in res["rows"]})

    lines = [
        "# Benchmark results",
        "",
        f"- Run: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}",
        f"- Hardware: {hardware}",
        f"- faster-whisper {fw_version}; device `{first['device']}`, compute `{first['compute_type']}`, "
        f"beam size {first['beam_size']}, VAD {'on' if first['vad_filter'] else 'off'}, "
        f"language `{language}`",
        "- RTF = processing time / audio length (lower is faster). "
        "WER is corpus-level: total errors / total reference words.",
        "",
        "## Accuracy and speed",
        "",
        "| Model | Set | Clips | Audio (min) | WER | RTF | Processing per audio hour |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for res in results:
        for set_name in sets:
            rows = [r for r in res["rows"] if r["set"] == set_name]
            if not rows:
                continue
            audio_s = sum(r["duration_s"] for r in rows)
            proc_s = sum(r["processing_s"] for r in rows)
            total = combine(WordErrors(r["substitutions"], r["deletions"], r["insertions"], r["ref_words"])
                            for r in rows)
            rtf = proc_s / audio_s
            lines.append(f"| {res['model']} | {set_name} | {len(rows)} | {audio_s / 60:.1f} | "
                         f"{total.wer:.1%} | {rtf:.2f} | {rtf * 60:.0f} min |")

    lines += [
        "",
        "## Resources",
        "",
        "| Model | Load time | Peak memory |",
        "| --- | ---: | ---: |",
    ]
    for res in results:
        lines.append(f"| {res['model']} | {res['load_s']:.1f} s | {res['peak_memory_mb']:,} MB |")
    lines += ["", "Per-clip results, including each reference and hypothesis, are in `benchmark.csv`.", ""]
    return "\n".join(lines)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Benchmark Whisper model sizes for speed, memory and WER.")
    parser.add_argument("--sets", nargs="+", type=Path, default=[Path("eval/librispeech"), Path("eval/own")])
    parser.add_argument("--models", nargs="+", default=["tiny", "base", "small", "medium"])
    parser.add_argument("--language", default="en",
                        help="fixed so language detection errors don't mix into WER")
    parser.add_argument("--out", type=Path, default=Path("results"))
    parser.add_argument("--worker", help=argparse.SUPPRESS)
    parser.add_argument("--worker-out", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)

    sets = [s for s in args.sets if s.is_dir()]
    for missing in set(args.sets) - set(sets):
        print(f"skipping missing set {missing}", file=sys.stderr)
    if not sets:
        parser.error("none of the evaluation sets exist")

    if args.worker:
        run_worker(args.worker, sets, args.language, args.worker_out)
        return 0

    args.out.mkdir(parents=True, exist_ok=True)
    results = []
    for model in args.models:
        out_json = args.out / f".{model}.json"
        cmd = [sys.executable, "-m", "scripts.benchmark", "--worker", model, "--worker-out", str(out_json),
               "--language", args.language, "--sets", *map(str, sets)]
        if subprocess.run(cmd).returncode != 0:
            print(f"model {model} failed; continuing with the rest", file=sys.stderr)
            continue
        results.append(json.loads(out_json.read_text()))
        out_json.unlink()
    if not results:
        print("no model finished", file=sys.stderr)
        return 1

    with open(args.out / "benchmark.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        writer.writeheader()
        for res in results:
            writer.writerows(res["rows"])
    summary = summarise(results, hardware_description(), args.language)
    (args.out / "summary.md").write_text(summary, encoding="utf-8")
    print("\n" + summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
