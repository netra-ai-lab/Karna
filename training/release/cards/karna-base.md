---
license: apache-2.0
language:
- km
- en
library_name: onnx
pipeline_tag: automatic-speech-recognition
base_model: facebook/omniASR-CTC-300M
datasets:
- Digital-Divide-Data/khmer-speech-dataset
- google/fleurs
- openslr/librispeech_asr
metrics:
- cer
- wer
tags:
- speech-recognition
- khmer
- english
- ctc
- wav2vec2
- omnilingual-asr
- structured-pruning
- onnx
- netra-lab
---

<p align="center">
  <img src="https://huggingface.co/Netra-Lab/karna-base/resolve/main/assets/header.png" width="260" alt="Netra Lab" />
</p>

<hr>

<p align="center">
  <a href="https://github.com/netra-ai-lab/Karna"><b>GitHub</b></a> |
  <a href="https://github.com/netra-ai-lab/Karna/pkgs/container/karna"><b>Docker Image</b></a> |
  <a href="https://pypi.org/project/netra-karna/"><b>PyPI</b></a> |
  <a href="https://huggingface.co/Netra-Lab/karna-large"><b>Karna-large</b></a>
</p>

# karna-base

**Khmer and English speech in, text out.** karna-base is a **71M-parameter** CTC speech recogniser, made by structured pruning of
Meta's Omnilingual ASR `omniASR_CTC_300M` to **about 80% encoder sparsity**. It runs on ONNX Runtime with the `netra-karna` package, on a CPU, without PyTorch.
It is the Base size of a pair, named after DiariZen's Base-s80 / Large-s80 pruned WavLM models; the other size is
[Netra-Lab/karna-large](https://huggingface.co/Netra-Lab/karna-large).

## Results

Test sets; greedy CTC decoding, no language model. CER for Khmer, WER for English, in %. Lower is better.

| Model | Params | GMAC / s audio | DDD (km) | FLEURS-km | FLEURS-en | LibriSpeech test-clean | LibriSpeech test-other |
|---|---|---|---|---|---|---|---|
| `omniASR_CTC_300M` (stock) | 325M | 18.3 | 9.65 | 16.26 | – | 6.53 | 14.45 |
| Fine-tuned 300M (teacher) | 325M | 18.3 | 1.47 | 9.95 | 18.78 | 5.57 | 13.20 |
| **karna-base** | **71M** | **5.8** | **1.94** | **15.20** | **29.66** | **10.96** | **23.53** |

- **Khmer:** on DDD it is within 0.5 points of its unpruned fine-tuned teacher, and its error is a fifth of the stock model's.
- **English:** it keeps much less of its teacher's accuracy, with about 1.5–2× the teacher's WER, and is behind the stock model.
- **Version:** this is v2. The first release (73M; DDD 2.60, test-clean 11.15) is at revision [`5cadb20f7e`](https://huggingface.co/Netra-Lab/karna-base/tree/5cadb20f7e); v2 improves every test set.
- **In-domain test sets:** FLEURS-km and FLEURS-en train are in the training mix, so their test sets are in-domain.

<p align="center"><img src="https://huggingface.co/Netra-Lab/karna-base/resolve/main/assets/inference_time.png" width="60%" alt="Inference time for 60 s of audio at 0% and 80% encoder sparsity, for the base and large models"></p>

*Inference time* for one 60 s utterance (batch 1, bf16, median of 20 runs), at 0% sparsity (the fine-tuned teacher) and about 80% (Karna).

## Continued training for streaming: karna-base-stream

Released as [`Netra-Lab/karna-base-stream`](https://huggingface.co/Netra-Lab/karna-base-stream): karna-base trained on with six more Khmer corpora and dynamic chunk training, so one model serves whole files and native streaming. `karna.load_model("karna-base-stream")` (package code on `master`, not yet in a PyPI release). **Licence note:** khm-asr-open (no licence declared) and grkpp (research only) are in its training data, used at the maintainers' risk; check before commercial use.

The run starts from the 1.3.0 checkpoint and trains for 200,000 steps (CTC only, the full 9,812-character head kept). It adds six Khmer corpora (nxkmer-tts-450, khm-asr-open, grkpp, iany, km-speech-corpus, OpenSLR 42; about 16 h of real speech and 188 h of nxkmer after held-out sets and de-duplication), noise, reverb and phone augmentation, and **dynamic chunk training**: half of the batches use chunked attention (chunks of 160 ms to 1.28 s with a bounded left context), so a single model serves whole files and native streaming. A frozen 1.3.0 copy anchors English with a KL term. There is no distillation from a teacher and no attention decoder.

### Offline and chunked accuracy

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

### Streaming benchmark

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

Details and scripts: [github.com/netra-ai-lab/Karna](https://github.com/netra-ai-lab/Karna). This page's weights are still karna-base 1.3.0; the streaming model is [karna-base-stream](https://huggingface.co/Netra-Lab/karna-base-stream).

## Architecture

<p align="center"><img src="https://huggingface.co/Netra-Lab/karna-base/resolve/main/assets/architecture.png" width="45%" alt="Karna's architecture, reading upwards from 16 kHz audio to the CTC head, with one transformer layer opened up"></p>

*The model*, reading upwards, with one transformer layer opened up: 16 kHz audio, a feature extractor of 7 convolutional layers giving one frame every 20 ms, a convolutional position encoder added back to the frames, 48 pre-LayerNorm transformer layers of width 1,280, a final LayerNorm and a CTC head over 9,812 characters. Every attention head and every FFN unit has its own Hard Concrete gate z. The cells in the opened layer are layer 12 of karna-large: 11 of 16 heads and 3,788 of 5,120 FFN units kept; which ones are kept is schematic.

<p align="center"><img src="https://huggingface.co/Netra-Lab/karna-base/resolve/main/assets/pruning.png" width="100%" alt="The fine-tuned omniASR CTC-1B before structured pruning and karna-large after: CNN and CTC head kept, attention heads and FFN units removed"></p>

*What is pruned*, shown for karna-large: whole attention heads (MHA) and FFN units are removed from every transformer layer, and the CNN front end is kept. Each cell is a quarter of a layer's heads or units.

- **Base:** a wav2vec2-style CTC encoder with Omnilingual's 9,812-entry character vocabulary, which covers Khmer and Latin script.
- **Pruned parts:** per-layer attention heads and FFN units, so every layer has its own width. `config.json` lists the exact `num_heads` and `ffn_dims`; the encoder has 61M parameters, 19% of the 300M's 315M.
- **Unchanged parts:** the CNN feature extractor and the output layer.
- **Loading:** the layer widths are non-uniform, so fairseq2 / `omnilingual-asr` cannot load it. Use the `karna` package (ONNX, see Usage) or the PyTorch code bundled in this repo.

## How it was made

The recipe follows *Fine-tune Before Structured Pruning* (arXiv 2505.24111), with the pruning method of
DPHuBERT (arXiv 2305.17651) as used in DiariZen.

1. **Fine-tune** (62k steps, about one pass over the mix). Train `omniASR_CTC_300M` with CTC on the training mix. The result is the teacher. The first release's teacher, fine-tuned for 6k steps, is [omniASR-CTC-300M-km-en](https://huggingface.co/Darayut/omniASR-CTC-300M-km-en).
2. **Prune** (12k steps). Hard Concrete L0 gates sit on the attention heads and FFN units. An augmented-Lagrangian constraint ramps the target sparsity to 80% over the first 6k steps. The pruned model is distilled to the teacher with an L1 − cosine loss on hidden states at layers 6, 12, 18 and 24.
3. **Cut.** Remove the pruned units for good.
4. **Distil** (5k steps). Keep the mask frozen and continue the layer distillation.
5. **Recover** (24k steps). Train with CTC plus a frame-level KL divergence to the teacher's output distribution (temperature 1, weight 1).

**Training mix**, 50/50 by language:
- Khmer: [DDD](https://huggingface.co/datasets/Digital-Divide-Data/khmer-speech-dataset) train and FLEURS-km train.
- English: LibriSpeech train-clean-100 + 360 + other-500 (961 h) and FLEURS-en train.
- FLEURS is fixed at 20% of each language's audio.

## Try the app

The Docker image bundles both Karna models with a web app and a REST API (`POST /v1/transcribe`), and runs offline. Drop an audio file on the page or record from the microphone.

```bash
docker run -d -p 8000:8000 -v karna-data:/data ghcr.io/netra-ai-lab/karna
# then open http://localhost:8000
```

## Usage

The `karna` package runs the ONNX model in `onnx/` on ONNX Runtime, with no PyTorch:

```bash
pip install "netra-karna[cpu]"         # or [gpu] for CUDA
```

```python
import karna

asr = karna.load_model("karna-base")         # downloads onnx/ from this repo once (287 MB)
print(asr.transcribe("audio.wav"))
print(asr.transcribe(["a.wav", "b.flac"]))
```

```bash
karna transcribe audio.wav --model karna-base
karna serve                              # web app and REST API at http://localhost:8000 ([server] extra)
```

Audio of any sample rate is accepted; it is mixed to mono and resampled to 16 kHz. Output text is in the
Omnilingual character set: lowercase, with no Khmer punctuation.

To fine-tune or prune further, the PyTorch weights at the repo root load with the training package in the
GitHub repo (`training/`, `karna_train.release.load_release`). Without it, the code bundled here also works:

```bash
huggingface-cli download Netra-Lab/karna-base --local-dir karna-base
pip install torch torchaudio soundfile safetensors
python karna-base/inference.py audio.wav
```

## Files

| File | Contents |
|---|---|
| `onnx/model.onnx` | the model as an ONNX graph (fp32, opset 18): normalised 16 kHz audio and lengths in, per-frame token ids (argmax of the CTC logits) and frame lengths out |
| `onnx/vocab.json` | the Omnilingual character vocabulary, in id order |
| `onnx/netra-model.json` | preprocessing, decoding and metadata, and the sha256 of each file |
| `model.safetensors` | PyTorch weights, for fine-tuning |
| `config.json` | architecture, including per-layer `num_heads` and `ffn_dims` |
| `vocab.json` | the same vocabulary |
| `omniprune/` | PyTorch model and text code (`model.py`, `hardconcrete.py`, `text.py`) |
| `inference.py` | load and transcribe with PyTorch |
| `assets/` | the figures on this card |

The PyTorch files reproduce the training checkpoint's logits exactly (maximum difference 0). The ONNX model gives
transcripts identical to PyTorch on 40 of 40 real clips (20 Khmer, 20 English) and 16 of 16 random batches of mixed lengths.

## Learn more

| | |
|---|---|
| [README](https://github.com/netra-ai-lab/Karna#readme) | The project overview: data, architecture, evaluation, install, usage and limitations |
| [Usage](https://github.com/netra-ai-lab/Karna/blob/master/docs/USAGE.md) | The Python API, CLI flags, REST routes, environment variables and devices |
| [Results](https://github.com/netra-ai-lab/Karna/blob/master/docs/RESULTS.md) | Every test and dev number, the ablations, the pruning run step by step |
| [Design](https://github.com/netra-ai-lab/Karna/blob/master/docs/DESIGN.md) | The pruning recipe and each decision behind it |
| [Training](https://github.com/netra-ai-lab/Karna/blob/master/docs/TRAINING.md) | The full recipe, fine-tuning on your own data, evaluation and export |
| [Issues](https://github.com/netra-ai-lab/Karna/issues) | Bug reports and questions |

## License and attribution

- **Weights:** derived from Meta's Omnilingual ASR `omniASR_CTC_300M` (Apache 2.0) and released under Apache 2.0.
- **`omniprune/hardconcrete.py`:** ported from DiariZen (MIT), itself derived from DPHuBERT and FLOP.
- **Training data:** DDD (CC BY-SA 4.0), FLEURS (CC BY 4.0) and LibriSpeech (CC BY 4.0); check their terms before commercial use.
