# Own recordings

Real-world speech for the benchmark: your own voice and accent, recorded on a normal
laptop microphone, against reference transcripts you know are exact.

## How to record

1. Open each `NN.txt` and read it aloud **as written**, at a natural pace.
2. Save the recording next to it with the same number: `01.txt` → `01.m4a`.
   QuickTime Player (File → New Audio Recording) or Voice Memos both work; any
   format the service accepts is fine.
3. If you stumble or change a word, record it again. The text file is the reference,
   so the recording must match it.
4. A quiet room is best for these. For a harder set, record a few again with
   background noise (a fan, a TV) into a separate folder such as `eval/own-noisy/`,
   copying the matching `.txt` files, and pass that folder to `--sets` as well.

The passages avoid digits on purpose: WER here doesn't normalise numbers, so
"six" vs "6" would count as an error.

Audio files are git-ignored by default. Commit them only if you're happy for your
voice to be public.
