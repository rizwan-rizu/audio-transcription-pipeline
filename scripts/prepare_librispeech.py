"""Copy a small, speaker-balanced sample of LibriSpeech test-clean into eval/librispeech.

Download test-clean.tar.gz from https://www.openslr.org/12 and extract it, then:

    python -m scripts.prepare_librispeech ~/Downloads/LibriSpeech/test-clean

Each clip is written as <id>.flac with its reference transcript in <id>.txt.
"""

import argparse
import random
import shutil
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

DEFAULT_OUT = Path("eval/librispeech")
SOURCE_NOTE = """# LibriSpeech sample

Clips from LibriSpeech test-clean (Panayotov et al., 2015), https://www.openslr.org/12,
licensed CC BY 4.0. Selected with `python -m scripts.prepare_librispeech` (seed {seed}).
"""


def read_utterances(root: Path) -> List[Tuple[str, Path, str]]:
    """Return (utterance id, flac path, transcript) for every utterance under root."""
    utterances = []
    for trans_file in sorted(root.rglob("*.trans.txt")):
        for line in trans_file.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            utt_id, text = line.split(" ", 1)
            flac = trans_file.parent / f"{utt_id}.flac"
            if flac.exists():
                utterances.append((utt_id, flac, text.strip()))
    return utterances


def pick_sample(utterances, count: int, seed: int, min_words: int, max_words: int):
    """Spread the sample across speakers, so one voice doesn't dominate the result."""
    by_speaker: Dict[str, list] = defaultdict(list)
    for utt in utterances:
        if min_words <= len(utt[2].split()) <= max_words:
            by_speaker[utt[0].split("-")[0]].append(utt)

    rng = random.Random(seed)
    speakers = sorted(by_speaker)
    rng.shuffle(speakers)
    for speaker in speakers:
        rng.shuffle(by_speaker[speaker])

    sample = []
    while len(sample) < count and any(by_speaker[s] for s in speakers):
        for speaker in speakers:  # one clip per speaker per round
            if by_speaker[speaker] and len(sample) < count:
                sample.append(by_speaker[speaker].pop())
    return sorted(sample)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("test_clean", type=Path, help="path to the extracted LibriSpeech/test-clean folder")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--count", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--min-words", type=int, default=12, help="skip very short clips")
    parser.add_argument("--max-words", type=int, default=40, help="skip very long clips")
    args = parser.parse_args(argv)

    utterances = read_utterances(args.test_clean)
    if not utterances:
        parser.error(f"no LibriSpeech transcripts found under {args.test_clean}")
    sample = pick_sample(utterances, args.count, args.seed, args.min_words, args.max_words)

    args.out.mkdir(parents=True, exist_ok=True)
    for utt_id, flac, text in sample:
        shutil.copy2(flac, args.out / f"{utt_id}.flac")
        (args.out / f"{utt_id}.txt").write_text(text + "\n", encoding="utf-8")
    (args.out / "SOURCE.md").write_text(SOURCE_NOTE.format(seed=args.seed), encoding="utf-8")

    speakers = {u[0].split("-")[0] for u in sample}
    print(f"wrote {len(sample)} clips from {len(speakers)} speakers to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
