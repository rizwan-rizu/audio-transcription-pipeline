"""Evaluation tooling: WER maths, clip discovery and LibriSpeech sampling."""

import pytest

from scripts.benchmark import find_clips
from scripts.metrics import WordErrors, combine, normalise, word_errors
from scripts.prepare_librispeech import pick_sample, read_utterances


def test_normalise_ignores_case_and_punctuation():
    assert normalise("Hello, World! It's a well-known fact.") == [
        "hello", "world", "it's", "a", "well", "known", "fact"]
    assert normalise("‘Don’t’") == ["don't"]


def test_perfect_match():
    errs = word_errors("THE CAT SAT", "The cat sat.")
    assert errs.errors == 0 and errs.wer == 0.0


def test_counts_each_error_type():
    assert word_errors("the cat sat", "the dog sat") == WordErrors(1, 0, 0, 3)
    assert word_errors("the cat sat", "the sat") == WordErrors(0, 1, 0, 3)
    assert word_errors("the cat sat", "the cat sat down") == WordErrors(0, 0, 1, 3)


def test_wer_can_exceed_one():
    errs = word_errors("yes", "no no no")
    assert errs.errors == 3 and errs.wer == pytest.approx(3.0)


def test_empty_cases():
    assert word_errors("", "").wer == 0.0
    assert word_errors("hello there", "").wer == 1.0


def test_combine_is_weighted_by_reference_length():
    total = combine([WordErrors(1, 0, 0, 10), WordErrors(0, 0, 0, 90)])
    assert total.wer == pytest.approx(0.01)  # not the 5% you'd get averaging per clip


def test_find_clips_needs_a_reference(tmp_path, capsys):
    (tmp_path / "a.wav").write_bytes(b"x")
    (tmp_path / "a.txt").write_text("hello\n")
    (tmp_path / "b.m4a").write_bytes(b"x")          # no reference -> skipped
    (tmp_path / "notes.md").write_text("ignored")
    clips = find_clips(tmp_path)
    assert [(c[0], c[2]) for c in clips] == [("a", "hello")]
    assert "b.m4a" in capsys.readouterr().err


def make_librispeech(root, speakers=3, utts=4):
    for s in range(speakers):
        chapter = root / str(100 + s) / "1"
        chapter.mkdir(parents=True)
        lines = []
        for u in range(utts):
            utt_id = f"{100 + s}-1-{u:04d}"
            (chapter / f"{utt_id}.flac").write_bytes(b"x")
            lines.append(f"{utt_id} " + " ".join(["WORD"] * (15 + u)))
        (chapter / f"{100 + s}-1.trans.txt").write_text("\n".join(lines) + "\n")


def test_librispeech_sample_is_spread_across_speakers(tmp_path):
    make_librispeech(tmp_path)
    utterances = read_utterances(tmp_path)
    assert len(utterances) == 12
    sample = pick_sample(utterances, count=3, seed=0, min_words=12, max_words=40)
    assert len({u[0].split("-")[0] for u in sample}) == 3  # one per speaker
    assert pick_sample(utterances, 3, 0, 12, 40) == sample  # same seed, same sample


def test_librispeech_word_limits(tmp_path):
    make_librispeech(tmp_path)
    sample = pick_sample(read_utterances(tmp_path), count=20, seed=0, min_words=16, max_words=17)
    assert sample and all(16 <= len(u[2].split()) <= 17 for u in sample)
