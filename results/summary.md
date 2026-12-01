# Benchmark results

- Run: 2026-12-01 09:58 UTC
- Hardware: Intel(R) Core(TM) i5-8257U CPU @ 1.40GHz, 8 logical cores, 8 GB RAM, Darwin 24.6.0
- faster-whisper 1.2.1; device `cpu`, compute `int8`, beam size 5, VAD on, language `en`
- RTF = processing time / audio length (lower is faster). WER is corpus-level: total errors / total reference words.

## Accuracy and speed

| Model | Set | Clips | Audio (min) | WER | RTF | Processing per audio hour |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| tiny | librispeech | 20 | 2.8 | 6.3% | 0.09 | 5 min |
| tiny | own | 10 | 2.0 | 0.9% | 0.07 | 4 min |
| base | librispeech | 20 | 2.8 | 3.9% | 0.14 | 9 min |
| base | own | 10 | 2.0 | 0.6% | 0.12 | 7 min |
| small | librispeech | 20 | 2.8 | 2.7% | 0.37 | 22 min |
| small | own | 10 | 2.0 | 0.3% | 0.30 | 18 min |
| medium | librispeech | 20 | 2.8 | 2.5% | 1.11 | 67 min |
| medium | own | 10 | 2.0 | 0.9% | 1.18 | 71 min |

## Resources

| Model | Load time | Peak memory |
| --- | ---: | ---: |
| tiny | 1.1 s | 343 MB |
| base | 1.3 s | 399 MB |
| small | 3.8 s | 836 MB |
| medium | 9.4 s | 1,910 MB |

Per-clip results, including each reference and hypothesis, are in `benchmark.csv`.
