---
license: apache-2.0
language:
- km
- en
library_name: onnx
pipeline_tag: automatic-speech-recognition
base_model: Netra-Lab/karna-base
datasets:
- Digital-Divide-Data/khmer-speech-dataset
- google/fleurs
- openslr/librispeech_asr
- NTQAI/nxkmer-tts-450
- rinabuoy/khm-asr-open
- seanghay/khmer_grkpp_speech
- sengtha/iany-khmer-voice
- seanghay/km-speech-corpus
- openslr/openslr
metrics:
- cer
- wer
tags:
- speech-recognition
- khmer
- english
- ctc
- streaming
- onnx
- netra-lab
---

<p align="center">
  <img src="https://huggingface.co/Netra-Lab/karna-base/resolve/main/assets/header.png" width="260" alt="Netra Lab" />
</p>

<hr>

<p align="center">
  <a href="https://github.com/netra-ai-lab/Karna"><b>GitHub</b></a> |
  <a href="https://huggingface.co/Netra-Lab/karna-base"><b>karna-base</b></a> |
  <a href="https://huggingface.co/Netra-Lab/karna-large"><b>karna-large</b></a>
</p>

# karna-base-stream

**A streaming-native Khmer and English speech recogniser, with offline accuracy as well.** karna-base-stream is karna-base (71M, CTC, 9,812 characters) trained on for 200,000 more steps with six more Khmer corpora, noise, reverb and phone augmentation, and **dynamic chunk training**. One model transcribes whole files and streams chunk by chunk: each chunk is encoded once against a bounded cache, so text settles in about half a second and is never rewritten, and the cost per chunk stays flat however long the stream runs.

It runs on ONNX Runtime with the `netra-karna` package, on a CPU, without PyTorch.

> **Licence note.** Two of the added training corpora have unsettled terms: khm-asr-open declares no licence, and grkpp is research-only. They were used at the maintainers' risk. Check before commercial use.

## Usage

```bash
# the package release that knows this model is pending; until then install from GitHub
pip install "netra-karna[cpu] @ git+https://github.com/netra-ai-lab/Karna"
```

```python
import karna

asr = karna.load_model("karna-base-stream")
print(asr.transcribe("speech.wav"))          # whole file, full context

live = asr.stream(chunk_ms=640)              # native streaming
for chunk in chunks:                         # 16 kHz mono float32, any block size
    for event in live.feed(chunk):
        print(event["type"], event["text"])
live.finish()
```

`asr.stream(final="rescore")` decodes each closed utterance again in full context (the S3 system below): more accurate, and a line may be rewritten when it closes. `norm_tau_s=20` makes the input normalisation follow level changes. `karna serve` uses native streaming automatically for this model (`/v1/stream`); the Docker image does not include it yet.

## Offline and chunked accuracy

Test sets, greedy CTC, error rates in %. "Full" is the whole utterance at once; the other columns run the same model in chunk mode with unlimited left context. The 1.3.0 checkpoint was never trained for chunks, so it fails there.

| Test set | 1.3.0 full | **new full** | 1.3.0 640 ms | **new 640 ms** | **new 320 ms** | **new 160 ms** |
|---|---:|---:|---:|---:|---:|---:|
| DDD | 1.9 | **1.7** | 18.2 | **2.0** | 2.4 | 3.0 |
| FLEURS-km | 15.2 | **10.7** | 55.1 | **13.2** | 14.9 | 17.4 |
| km-speech-corpus (held-out videos) | 25.2 | **18.3** | 41.3 | **18.4** | 19.3 | 22.4 |
| iany (held-out speakers) | 18.6 | **9.0** | 65.9 | **11.1** | 12.8 | 15.6 |
| OpenSLR 42 (held-out speakers) | 8.8 | **6.6** | 50.6 | **7.1** | 8.8 | 10.5 |
| khm-asr-open | 15.9 | **11.2** | 61.2 | **13.9** | 15.3 | 17.8 |
| grkpp | 8.4 | **5.7** | 30.7 | **7.5** | 8.1 | 9.4 |
| nxkmer | 10.7 | **6.3** | 27.7 | **5.0** | 5.7 | 7.2 |
| FLEURS-en (WER) | 29.7 | **26.7** | 81.8 | **34.4** | 38.6 | 44.8 |
| LibriSpeech test-clean (WER) | 10.9 | **10.0** | 66.4 | **13.7** | 16.8 | 21.4 |
| LibriSpeech test-other (WER) | 23.5 | **21.6** | 74.7 | **28.3** | 32.8 | 38.8 |

- **Full context:** the new model is better on every test set (FLEURS-km 15.2 → 10.7, DDD 1.9 → 1.7, LibriSpeech test-clean 10.9 → 10.0).
- **Chunked:** at 640 ms the new model is within 0.3 to 3 points of its own full-context error on the Khmer sets (DDD 1.7 → 2.0, FLEURS-km 10.7 → 13.2). English loses more (test-clean 10.0 → 13.7).
- **Seen corpora:** the new corpora sit in the training mix, so their test sets (held out by speaker, video or block) are in-domain.

## Streaming benchmark

Simulated live sessions, with the same endpointer for every system and a simulated clock; CPU, 4 threads. Settled-text delay is how long after a character was spoken it became final for good.

| System (FLEURS-km test streams, 10 min each) | clean CER | noise CER | far CER | Settled-text delay (clean) | Chars rewritten per final char | Compute per audio s |
|---|---:|---:|---:|---:|---:|---:|
| S0: 1.3.0 + re-decoding workaround | 15.9 | 33.4 | 51.5 | 3.7 s | 2.8 | 0.32 s |
| S1: new model + workaround | 11.4 | 24.9 | 37.7 | 2.5 s | 1.9 | 0.30 s |
| S2: new model, native chunk streaming (640 ms) | 12.8 | 24.8 | 39.9 | **0.46 s** | **0** | **0.043 s** |
| S3: native drafts + one full-context final per sentence | 11.4 | 21.3 | 37.1 | 4.5 s | 0.8 | 0.079 s |
| S3 with beam search + character LM finals | **10.3** | **18.4** | **34.4** | 4.4 s | 0.8 | 0.085 s |

- **Native streaming (S2)** settles text within about 0.5 s, never rewrites a character, and uses about 7× less compute than the workaround (S0, S1). On Khmer it beats the 1.3.0 workaround (clean 12.8 against 15.9) and is 1 to 2 points behind the new model with the workaround; on English it is behind (LibriSpeech test-other clean: WER 30.2 against 24.1).
- **S3 with beam search** is the most accurate system on every Khmer stream, and also on English (test-other far-field 46.9 against 82.4 for S0), at about 0.09 s of compute per audio second.
- **Chunk size:** 640 ms is the default. On the FLEURS-km dev set, error relative to full context is +15% at 1,280 ms, +24% at 640 ms, +43% at 320 ms and +65% at 160 ms. Left context of 2.56 s costs about 7% relative against unbounded.
- **Long streams:** one hour of continuous speech (52.6 min, no endpointer, no reset, 640 ms chunks, 2.56 s left context) kept memory flat, took 6.2 ms per chunk on a GPU and 31 ms on CPU (0.048 s per audio second), had no late chunks, and showed no accuracy drift between the halves of the stream. With unbounded left context state grows without limit, so it is bounded.
- **Known weakness:** the running input normalisation is cumulative over the stream; a sudden 20 dB level drop raised second-half CER from 25% to 42%. An optional decaying window (`norm_tau_s`, 20 s) restores 22.7%. It is off by default, as in training.

Scripts: `scripts/eval_chunked.py`, `scripts/eval_longstream.py` and `scripts/test_table.py` in the GitHub repository.

## How it was made

Continued training from karna-base 1.3.0 (CTC only, the full 9,812-character head kept; no distillation from a teacher, no attention decoder):

- **Steps:** 200,000, peak learning rate 5e-5 to step 140k, then linear decay to 0.
- **Data:** the 1.3.0 mix plus nxkmer-tts-450 (188 h, 20% of the Khmer audio), khm-asr-open, grkpp, iany, km-speech-corpus and OpenSLR 42 (about 16 h of real speech together), after held-out sets and de-duplication; targets normalised to the DDD conventions.
- **Augmentation:** noise, reverb and phone-band simulation.
- **Dynamic chunk training:** half of the batches use chunked attention (chunks of 160 ms to 1.28 s, left context none, 64, 128 or 256 frames), a zero-future positional convolution and chunked cumulative input normalisation.
- **English anchor:** a frozen 1.3.0 copy gives a KL term on clean full-context batches (weight 2), so English does not drift.

## Files

| File | Contents |
|---|---|
| `onnx/model.onnx` | the whole-utterance graph (fp32): audio and lengths in, per-frame ids out |
| `onnx/stream.onnx` | one streaming step: a chunk plus the caches in, ids and the caches out |
| `onnx/vocab.json`, `onnx/netra-model.json` | vocabulary; preprocessing, streaming settings and the sha256 of each file |
| `model.safetensors`, `config.json`, `vocab.json` | PyTorch weights, for fine-tuning (load with the `karna_train` code in the GitHub repository) |

The ONNX graphs give the same ids as PyTorch: `model.onnx` on 16 of 16 random batches and 4 of 4 real clips, `stream.onnx` on 3,377 of 3,377 frames of 68 s of speech.

## License and attribution

- **Weights:** derived from Meta's Omnilingual ASR `omniASR_CTC_300M` (Apache 2.0) through karna-base, and released under Apache 2.0.
- **Training data:** DDD (CC BY-SA 4.0), FLEURS (CC BY 4.0), LibriSpeech (CC BY 4.0), nxkmer-tts-450 (CC BY 4.0), iany (CC BY-SA 4.0), km-speech-corpus (CC BY 4.0), OpenSLR 42 (CC BY-SA 4.0); khm-asr-open (no licence declared) and grkpp (research only).
