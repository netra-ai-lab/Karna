<div align="center">
  <img src="https://raw.githubusercontent.com/netra-ai-lab/Karna/master/assets/symbol.png" height="72" alt="Netra Lab" style="vertical-align: middle; margin-right: 24px;" />
  <img src="https://raw.githubusercontent.com/netra-ai-lab/Karna/master/assets/wordmark-latin.png" height="56" alt="Netra" style="vertical-align: middle;" />
</div>

<hr>

<p align="center">
  <a href="https://github.com/netra-ai-lab/Karna"><b>GitHub</b></a> |
  <a href="https://github.com/netra-ai-lab/Karna/pkgs/container/karna"><b>Docker Image</b></a> |
  <a href="https://pypi.org/project/netra-karna/"><b>PyPI</b></a> |
  <a href="https://huggingface.co/Netra-Lab/karna-base"><b>Karna-base</b></a> |
  <a href="https://huggingface.co/Netra-Lab/karna-large"><b>Karna-large</b></a> |
  <a href="https://huggingface.co/Darayut/omniASR-CTC-1B-km-en"><b>Fine-tuned 1B</b></a> |
  <a href="https://huggingface.co/Darayut/omniASR-CTC-300M-km-en"><b>Fine-tuned 300M</b></a> |
  <a href="https://huggingface.co/datasets/Digital-Divide-Data/khmer-speech-dataset"><b>Khmer Dataset</b></a>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/license-Apache--2.0-e75f1b?labelColor=4f2724" alt="License: Apache-2.0" />
  <img src="https://img.shields.io/badge/python-3.10%2B-e75f1b?labelColor=4f2724&logo=python&logoColor=f5efe5" alt="Python 3.10+" />
  <a href="https://huggingface.co/Netra-Lab/karna-base"><img src="https://img.shields.io/badge/params-71M%20%7C%20217M-e75f1b?labelColor=4f2724&logo=huggingface&logoColor=f5efe5" alt="71M and 217M parameters" /></a>
  <a href="https://pypi.org/project/netra-karna/"><img src="https://img.shields.io/badge/pypi-netra--karna-e75f1b?labelColor=4f2724&logo=pypi&logoColor=f5efe5" alt="PyPI: netra-karna" /></a>
  <a href="https://github.com/netra-ai-lab/Karna/pkgs/container/karna"><img src="https://img.shields.io/badge/docker-ghcr.io-e75f1b?labelColor=4f2724&logo=docker&logoColor=f5efe5" alt="Docker image" /></a>
  <img src="https://img.shields.io/badge/runs%20on-CPU,%20offline-e75f1b?labelColor=4f2724" alt="Runs on CPU, offline" />
</p>

<h2>
<p align="center">
  Karna: Streaming Speech Recognition for Khmer and English
</p>
</h2>

<p align="center">
  Khmer and English speech in, text out, as you speak or from a file. <b>karna-base</b> is a 71M-parameter CTC model that streams chunk by chunk and also transcribes whole recordings.
</p>

## 1. Abstract

**karna-base** is a **71M-parameter** CTC speech recogniser for Khmer and English that is **streaming-native and works offline too**. One model, one set of weights:
- **Streaming.** It encodes each chunk of audio once (160 ms to 1.28 s, 640 ms by default) against a bounded cache of the last 2.56 s. Text settles about half a second after it is spoken, no character is ever rewritten, cost per chunk stays flat however long the stream runs, and a CPU transcribes about 20× faster than real time.
- **Offline.** Given a whole file it uses full context, and reaches **1.7% CER on DDD**, 10.7% on FLEURS-km and 10.0% WER on LibriSpeech test-clean (greedy; beam search with a character language model lowers these further).

It runs on ONNX Runtime with no PyTorch. It was trained with dynamic chunk training, so the same network handles every chunk size and full context, on about 2,200 hours of Khmer and English with noise, reverb and phone augmentation. Its encoder is a structurally pruned Omnilingual ASR CTC model (`omniASR_CTC_300M`, about 80% encoder sparsity). **karna-large** (217M, pruned from `omniASR_CTC_1B`) is the larger offline model: 1.33% CER on DDD, 5.44% WER on LibriSpeech test-clean.

## 2. Dataset

karna-base was trained on about **2,240 hours** of speech, mixed 50/50 between Khmer and English by audio seconds. FLEURS is fixed at 20% of each language's audio and repeated as needed; nxkmer is 20% of the Khmer audio.

### Sources

| Dataset | Type | Size | Domains |
| :--- | :--- | ---: | :--- |
| [DDD Khmer Speech](https://huggingface.co/datasets/Digital-Divide-Data/khmer-speech-dataset) | Khmer speech | 1,058 h | Cambodian culture, 61 topics, native speakers |
| [FLEURS](https://huggingface.co/datasets/google/fleurs) km_kh train | Khmer read speech | 7.1 h | Wikipedia sentences |
| [LibriSpeech](https://www.openslr.org/12) train-clean-100 + 360 + other-500 | English read speech | 961 h | Audiobooks |
| [FLEURS](https://huggingface.co/datasets/google/fleurs) en_us train | English read speech | 7.5 h | Wikipedia sentences |
| [nxkmer-tts-450](https://huggingface.co/datasets/NTQAI/nxkmer-tts-450) | Khmer read speech (TTS corpus) | 188 h | Studio recordings |
| km-speech-corpus, khm-asr-open, iany, OpenSLR 42, grkpp | Khmer read and spontaneous speech | 16 h | Videos, phones and laptops, audiobooks |
| **Total** | | **about 2,240 h** | |

khm-asr-open (no licence declared) and grkpp (research only) are in the mix; see [Licensing](#8-licensing).

### Preprocessing

1. **Held-out sets.** The DDD test set, a DDD dev pool and an exclude list are removed from DDD training at the shard-row level.
2. **Duration filter.** Utterances shorter than 1 s or longer than 25 s are dropped.
3. **Resampling.** Audio is resampled to 16 kHz mono, which affects some 48 kHz DDD rows.
4. **Text normalisation.**
   - NFC, with zero-width characters removed and whitespace collapsed; English is lowercased.
   - Text is filtered to the Omnilingual character vocabulary, which has no Khmer punctuation such as `។`. This drops 1.2% of DDD characters. Every Khmer corpus is normalised to one convention (phrase-break spaces, Khmer digits, repaired spellings).
5. **Loudness normalisation.** Offline, each utterance is normalised to zero mean and unit variance, as in Omnilingual ASR. Streaming uses the running statistics of the audio so far (or, optionally, of a decaying window).
6. **Augmentation.** Noise, reverb and phone-band simulation on training clips.

## 3. Model Architecture

<p align="center">
  <img src="https://raw.githubusercontent.com/netra-ai-lab/Karna/master/assets/architecture.png" width="420" alt="Karna's architecture, reading upwards from 16 kHz audio to the CTC head, with one transformer layer opened up" />
</p>

<p><em>Figure 1: The model, reading upwards, with one transformer layer opened up: 16 kHz audio, a feature extractor of 7 convolutional layers giving one frame every 20 ms, a convolutional position encoder added back to the frames, 48 pre-LayerNorm transformer layers of width 1,280, a final LayerNorm and a CTC head over 9,812 characters. Every attention head and every FFN unit has its own Hard Concrete gate z. The cells in the opened layer are layer 12 of karna-large: 11 of 16 heads and 3,788 of 5,120 FFN units kept; which ones are kept is schematic.</em></p>

**The base model.** A wav2vec2-style encoder:
- a 7-layer CNN feature extractor (20 ms frames);
- a convolutional position encoder;
- pre-LayerNorm transformer layers;
- a linear CTC head over Omnilingual's 9,812-character vocabulary.

### How karna-base learns to stream

A speech encoder trained on whole utterances cannot simply be fed audio piece by piece: each of its parts assumes it can see the end of the clip. Three of them do (see the table below), so karna-base was trained to work with and without that view, in the same weights.

<p align="center">
  <img src="https://raw.githubusercontent.com/netra-ai-lab/Karna/master/assets/streaming_attention.png" width="1000" alt="A real 9.5 s clip as loudness bars. Offline, every frame sees the whole clip. Streaming, the current 640 ms chunk sees itself and the 2.56 s before it; older audio is dropped and the rest is not spoken yet." />
</p>

<p><em>Figure 2: What a frame may use, drawn on a real 9.5 s clip (FLEURS km validation 0000; each bar is 80 ms of its loudness). Offline, every frame attends to the whole utterance. Streaming, the ninth 640 ms chunk (orange) attends to itself and the 2.56 s before it (yellow, held in the cache); older audio (grey) is no longer used, and the rest has not been spoken yet. The small grids are the attention masks: rows are frames, columns the frames they use.</em></p>

| What the offline model assumes | What streaming needs | What we changed in training |
| --- | --- | --- |
| Self-attention sees every frame of the clip | A frame can only use audio that has already arrived | A chunk attention mask: a frame sees its own chunk and up to `left` frames before it (Figure 2) |
| The input is normalised with the mean and variance of the whole clip | The whole clip does not exist yet | Running normalisation: each sample is normalised with the statistics of the audio up to the end of its chunk |
| The convolutional position encoder reads frames on both sides | Future frames do not exist yet | Zero-future positional conv: it reads the real frames before it and inside its chunk, and zeros after the chunk's end |

<p align="center">
  <img src="https://raw.githubusercontent.com/netra-ai-lab/Karna/master/assets/streaming_training.png" width="1000" alt="The training data, the two kinds of batch (full context and chunked with random chunk size and left context), the three parts that stop looking ahead in a chunked batch, and the losses" />
</p>

<p><em>Figure 3: What karna-base was taught. Every batch is full context, as for a file, or chunked, with a chunk size of 160 ms to 1.28 s and a left context of none, 1.28, 2.56 or 5.12 s drawn at random. In a chunked batch, attention, the position convolution and the normalisation stop using audio after the chunk. Both kinds train the same weights with a CTC loss; on clean full-context clips, a KL term to a frozen copy of the starting model keeps English steady.</em></p>

- **A mix of both.** Every batch is full context or chunked, so one set of weights serves files and live audio. Drawing the chunk size and the left context at random makes the model robust to the chunk size chosen at run time (the sweep in §4.1 covers 160 ms to 1,280 ms).
- **Why zeros after the chunk.** Removing the future taps of the positional convolution outright made the released model output nothing (CER 1.000). Reading zeros after the chunk is what the convolution already sees at the end of an utterance, so the model recovered within about 80 training steps.
- **The anchor.** The added data is almost all Khmer, so, as in the earlier release recipe, clean full-context clips are also matched to the frozen starting model's output distribution, to keep English from drifting.
- **Training length.** 200k steps, on a pool of about 2,240 h of audio that includes the six added Khmer corpora.

### How it runs

<p align="center">
  <img src="https://raw.githubusercontent.com/netra-ai-lab/Karna/master/assets/streaming_runtime.png" width="1000" alt="The clip streamed by karna-base, steps 7 to 13: each step encodes one 640 ms chunk against the cached 2.56 s and appends the Khmer characters it produced; earlier text never changes" />
</p>

<p><em>Figure 4: The same clip streamed by karna-base, steps 7 to 13 of 15. Each step encodes one new 640 ms chunk (orange) against the cache of the last 2.56 s (yellow) and appends the characters it produced (highlighted). Text already written never changes, and a pause adds nothing. The text is the model's real output (greedy, language auto); the reference begins កាលដើមឡើយ, so the first word is one character off. Optionally a finished sentence is decoded once more with full context, beam search and the language model.</em></p>

The exported `stream.onnx` is one such step: it takes the chunk's normalised samples, the caches and a language bias, and returns the chunk's CTC ids and the updated caches (at most 128 frames, 2.56 s, are kept). The running sums, buffering and endpointing stay in numpy, in `karna/inference/stream_engine.py`. Its output equals the PyTorch streaming mode id for id (3,377 of 3,377 on 68 s of speech), and because each chunk sees a fixed-size cache, the cost per chunk does not grow with the stream: 6.2 ms per 640 ms chunk on a GPU, 31 ms on a CPU, with memory flat over 52.6 minutes.

Three ways to use it, from fastest to most accurate (numbers in §4.2): native streaming (text settles in about 0.5 s and is never rewritten); native with a full-context final per sentence (`final="rescore"`); and the same with beam search and the language model.

**What pruning removes.** Each encoder layer keeps only the attention heads and FFN units that the L0 gates leave open, so every layer has its own width. The model dimension, the CNN front end and the CTC head stay intact.

<p align="center">
  <img src="https://raw.githubusercontent.com/netra-ai-lab/Karna/master/assets/pruning.png" width="1000" alt="The fine-tuned omniASR CTC-1B before structured pruning and karna-large after: CNN and CTC head kept, attention heads and FFN units removed" />
</p>

<p><em>Figure 5: Structured pruning removes whole attention heads (MHA) and FFN units from every transformer layer, chosen by one Hard Concrete gate each; the CNN front end is kept. Each cell is a quarter of a layer's heads or FFN units: layer 12 of karna-large keeps 11 of 16 heads and 3,788 of 5,120 FFN units, and layer 40 keeps no heads and 264 FFN units. Training runs in five steps: fine-tune, prune, cut, distil with the mask frozen, and recover with CTC and logit distillation ([docs/DESIGN.md](docs/DESIGN.md)).</em></p>

<p align="center">
  <img src="https://raw.githubusercontent.com/netra-ai-lab/Karna/master/assets/inference_time.png" width="560" alt="Inference time for 60 s of audio at 0% and 80% encoder sparsity, for the base and large models" />
</p>

<p><em>Figure 6: Inference time before and after pruning, for one 60 s utterance (batch 1, bf16, median of 20 runs on one machine; `training/scripts/07_time_inference.py`). At about 80% encoder sparsity karna-base runs 1.6× faster than its teacher and karna-large 2.2× faster. Over the batched test sets (the Speed column below) the speed-ups are 1.8× and 2.4×.</em></p>

| Feature | Detail |
| :--- | :--- |
| Pruned units | Attention heads and FFN intermediate units (Hard Concrete L0 gates) |
| Sparsity control | Augmented Lagrangian; target ramps 0 → 80% over the first 50% of Stage 2 |
| Distillation | L1 − cosine on hidden states at 5 layers (Stages 2 and 2b); frame-level KL on outputs (Stage 3) |
| Decoding | CTC beam search with a character 8-gram language model ([Netra-Lab/karna-lm](https://huggingface.co/Netra-Lab/karna-lm)); greedy with `KARNA_LM=none` |

| Hyperparameter | karna-base | karna-large |
| :--- | ---: | ---: |
| Pruned from | omniASR CTC-300M | omniASR CTC-1B |
| Encoder layers × model dim | 24 × 1024 | 48 × 1280 |
| Heads kept (of 384 / 768) | 91 | 198 |
| FFN units kept (of 98,304 / 245,760) | 11,740 | 41,045 |
| Encoder sparsity | 80.6% | 78.7% |
| Stage 1 / 2 / 2b / 3 steps | 62k / 12k / 5k / 24k | 62k / 12k / 5k / 24k |
| Chunk training (streaming) | 200k steps | – |
| Compute (GMAC / s of audio) | 5.8 | 12.9 |
| Total parameters | 71M | 217M |

## 4. Evaluation

All numbers are for **karna-base** (71M) unless stated, on held-out test sets, in %. Lower is better.

### 4.1 Accuracy on test sets

Greedy CTC, no language model. *Full context* gives the model the whole utterance (offline); the other columns run the same weights in chunk mode, with the chunk size as the latency, and unlimited left context.

| Test set | Utterances | Metric | Full context | 1,280 ms | 640 ms | 320 ms | 160 ms |
|---|---:|---|---:|---:|---:|---:|---:|
| DDD | 1,993 | CER | **1.7** | 1.8 | 2.0 | 2.4 | 3.0 |
| FLEURS-km | 771 | CER | **10.7** | 12.2 | 13.2 | 14.9 | 17.4 |
| km-speech-corpus (held-out videos) | 581 | CER | **18.3** | 18.9 | 18.4 | 19.3 | 22.4 |
| iany (held-out speakers) | 166 | CER | **9.0** | 8.9 | 11.1 | 12.8 | 15.6 |
| OpenSLR 42 (held-out speakers) | 224 | CER | **6.6** | 5.9 | 7.1 | 8.8 | 10.5 |
| khm-asr-open | 753 | CER | **11.2** | 12.8 | 13.9 | 15.3 | 17.8 |
| grkpp | 40 | CER | **5.7** | 6.2 | 7.5 | 8.1 | 9.4 |
| nxkmer | 187 | CER | **6.3** | 4.7 | 5.0 | 5.7 | 7.2 |
| FLEURS-en | 647 | WER | **26.7** | 31.2 | 34.4 | 38.6 | 44.8 |
| LibriSpeech test-clean | 2,620 | WER | **10.0** | 11.8 | 13.7 | 16.8 | 21.4 |
| LibriSpeech test-other | 2,939 | WER | **21.6** | 25.4 | 28.3 | 32.8 | 38.8 |

- **Offline:** 1.7% CER on DDD, 10.7% on FLEURS-km and 10.0% / 21.6% WER on LibriSpeech test-clean / test-other.
- **Streaming:** at 640 ms the Khmer sets are within 3 points of full context (DDD 1.7 → 2.0, FLEURS-km 10.7 → 13.2; the long nxkmer clips are better chunked). English loses more (test-clean 10.0 → 13.7, and 11.8 at 1,280 ms).
- **Chunk size is a latency knob.** On the FLEURS-km dev set, the error relative to full context is +15% at 1,280 ms, +24% at 640 ms, +43% at 320 ms and +65% at 160 ms; 640 ms is the default. A left context of 2.56 s costs about 7% relative against an unbounded one, and keeps the state constant.
- **Test sets held out by speaker, video or block.** The test sets of the added Khmer corpora are in-domain (their training splits are in the mix).

**karna-large** (217M, offline only, greedy): DDD 1.33% CER, FLEURS-km 10.20% CER, LibriSpeech test-clean 5.44% WER.

### 4.2 Streaming benchmark

Simulated live sessions of 10 minutes (utterances with 0.3 to 2 s gaps, noise, reverb, far-field and phone conditions), the same endpointer for every system, CPU with 4 threads, a simulated clock. *Settled delay* is how long after a character was spoken it became final for good; *rewritten* is how many characters the screen showed and then changed, per final character.

| Mode | FLEURS-km clean CER | noise | far | LibriSpeech test-other clean WER | far | Settled delay (clean) | Rewritten | CPU compute per audio s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Native streaming** (640 ms) | 12.8 | 24.8 | 39.9 | 30.2 | 68.2 | **0.46 s** | **0** | **0.043 s** |
| Native + full-context final per utterance | 11.4 | 21.3 | 37.1 | 23.8 | 55.7 | 4.5 s | 0.8 | 0.079 s |
| &nbsp;&nbsp;+ beam search and character LM | **10.3** | **18.4** | **34.4** | **17.3** | **46.9** | 4.4 s | 0.8 | 0.085 s |
| Re-decoding mode (draft every 0.8 s, one final per utterance) | 11.4 | 24.9 | 37.7 | 24.1 | 55.8 | 2.5 s | 1.9 | 0.30 s |

- **Native streaming settles text in half a second and never rewrites it**, with about 7× less compute than re-decoding.
- **A full-context final per utterance** (`final="rescore"`) is the most accurate; its text is final only when the utterance closes, so choose it when accuracy matters more than a stable line.

### 4.3 Long streams

One hour of continuous speech (52.6 min, no endpointer and no reset, 640 ms chunks, 2.56 s left context): memory stayed flat (the cache and the process size did not grow), a chunk took 6.2 ms on a GPU and 31 ms on a CPU (0.048 s per audio second; 0.074 s with 320 ms chunks), no chunk was late, and accuracy did not drift (CER 24.8% in the first half, 23.9% in the second). An unbounded left context is not used: its state grows linearly and accuracy falls.

- **Level changes.** The model normalises its input with the running statistics of the stream, as in training. A sudden 20 dB drop raised the second-half CER from 25% to 42%; `norm_tau_s=20`, a decaying window, restores it to 23%. It is off by default.

Scripts: `scripts/eval_chunked.py` (test sets and live sessions), `scripts/eval_longstream.py`, `scripts/test_table.py`; results in `training/runs/eval/chunked/`.

## 5. Quick start

The quickest way in is the Docker image: a web app and REST API with both models inside.

1. Install [Docker Desktop](https://www.docker.com/products/docker-desktop/) for Windows, Mac or Linux. In its settings, give it at least 6 GB of memory (2 GB is enough if you only use karna-base).
2. Open a terminal (PowerShell on Windows, Terminal on Mac) and run:

   ```bash
   docker run -d --name karna -p 8000:8000 -v karna-data:/data ghcr.io/netra-ai-lab/karna
   ```

3. Open http://localhost:8000. Drop an audio file on the page, or record from the microphone.

> **The page won't open?** The app needs port 8000, which `-p 8000:8000` sets up. If you start the image from Docker Desktop's *Images* tab instead, open *Optional settings* and set *Host port* to `8000`. The models load in the background for the first few seconds, and the header says *Ready* once they have.

| | |
| :--- | :--- |
| Platforms | Windows and Linux PCs (x86-64) and ARM64, including Apple Silicon Macs |
| GPU | Not needed; runs on the CPU |
| Download | About 1.2 GB (1.4 GB unpacked), karna-base and karna-large included; karna-base now includes its streaming graph |
| Memory | About 0.5 GB idle, 1.7 GB with karna-base in use, 4 GB with both models in use |
| Speed | karna-base 8.7 s and karna-large 17.0 s per minute of audio (16-thread AMD Zen 3 laptop CPU, batch 8) |
| Internet | Not needed after the download. Audio never leaves your computer. |
| Input | wav, flac, ogg or mp3 of Khmer or English speech, up to 1 hour per file (longer than 30 s is split at pauses) |
| Output | Lowercase text without punctuation, as txt or json |

**Python package.** For scripts and pipelines, install from PyPI. Inference runs on [ONNX Runtime](https://onnxruntime.ai), so PyTorch isn't needed.

```bash
pip install "netra-karna[cpu]"          # or [gpu] for CUDA, [full] for the web app too
```

| Extra | Adds |
| --- | --- |
| *(none)* | The `karna` library and command: numpy, soundfile, soxr, huggingface_hub. Add one runtime below. |
| `cpu` | ONNX Runtime for the CPU |
| `gpu` | ONNX Runtime with CUDA (instead of `cpu`) |
| `server` | The web app and REST API (`karna serve`): fastapi, uvicorn |
| `full` | `cpu` and `server` |

The first run downloads the ONNX model from [Hugging Face](https://huggingface.co/Netra-Lab/karna-base) and caches it under `~/.cache/huggingface` (`HF_HOME`): karna-base is 571 MB (offline and streaming graphs) and karna-large 871 MB, plus the 65 MB language model ([karna-lm](https://huggingface.co/Netra-Lab/karna-lm)). `karna download` fetches them ahead of time, for offline use.

## 6. Usage

**Python.** Two lines to a transcript. Load a model once, then transcribe files, arrays or batches of either.

```python
import karna

asr = karna.load_model("karna-base")       # or "karna-large", a Hugging Face id, a local folder
print(asr.transcribe("speech.wav"))             # one file -> one string
print(asr.transcribe(["a.wav", "b.flac"]))      # a list -> a list, batched
print(asr.transcribe((waveform, 44100)))        # a numpy array with its sample rate
print(asr.transcribe("speech.wav", language="km"))  # Khmer only: never Latin letters ("en", default "auto")

live = asr.stream(chunk_ms=640)                 # streaming: feed 16 kHz chunks as they arrive
for event in live.feed(chunk):                  # partial text that only grows, then a final per utterance
    print(event["type"], event["text"])
live.finish()                                   # asr.stream(final="rescore"): a full-context final per utterance
```

**Command line.** Each file prints as one line: the path, a tab, then the text.

```bash
karna transcribe speech.wav other.flac --model karna-large    # --language auto|km|en, --format txt|json, --device cpu|cuda
karna models                                                  # list the released models
karna download karna-base karna-large                         # fetch now, run offline later
karna serve --port 8000                                       # the web app and REST API ([server] extra)
```

**REST API.** Upload, then poll, or wait for the text in one call. Interactive docs are at `http://localhost:8000/docs`.

```bash
curl -F file=@speech.wav "http://localhost:8000/v1/transcribe?wait=true"           # the finished job, with result.text
curl -F file=@speech.wav -F model=karna-large -F language=km http://localhost:8000/v1/transcribe  # -> 202, the queued job
curl http://localhost:8000/v1/jobs/<id>                                            # until "status": "done"
curl -o speech.txt "http://localhost:8000/v1/jobs/<id>/export?format=txt"          # or json
```

**Live.** The web app's **Live captions** show text as you speak. With karna-base every chunk is encoded once, so the text on screen is already final: each utterance is a line that only grows. Behind it, the `/v1/stream` WebSocket takes 16 kHz PCM frames and sends back partial and final text, and the session is saved as a job when you stop (`"final": "rescore"` in the start message adds a full-context final per utterance). Models without a streaming graph (karna-large, karna-base) are decoded again as each utterance grows. For Khmer, choose **ខ្មែរ**. **Microphone** switches the browser's noise suppression between Filtered (on) and Raw (off). See [docs/USAGE.md](docs/USAGE.md#live-transcription-v1stream).

| Setting | Default | Meaning |
| :--- | :--- | :--- |
| `KARNA_API_KEY` | *(unset)* | Require `X-API-Key` / `Authorization: Bearer` on `/v1/*`. Set it before exposing the port beyond your machine. |
| `KARNA_MODEL` | `karna-base` | The model loaded at start; the other loads on first use |
| `KARNA_MAX_SECONDS` | `3600` | Longer audio is refused with HTTP 422; audio over 30 s is split at pauses |
| `KARNA_LM` | `karna-lm` | The language model for beam search; `none` decodes greedily. See [docs/USAGE.md](docs/USAGE.md#decoding) |
| `KARNA_CACHE_DIR` | `~/.cache/karna` | Where each model's copy with a language input is kept (made on first load: 0.3 GB base, 0.9 GB large) |

[docs/USAGE.md](docs/USAGE.md) lists every flag, route, environment variable and device.

**Train it yourself.** One script runs the whole recipe: data, conversion, fine-tune, prune, distil, recover, evaluate and export to ONNX. It resumes where it stopped. Training is a separate package in `training/`, with PyTorch.

```bash
pip install -e . -e training                       # or: bash training/setup.sh
cp training/local.env.example training/local.env   # point it at your data
training/run.sh base                               # or: training/run.sh large
```

| Reference | |
| --- | --- |
| [Usage](docs/USAGE.md) | Python API, CLI flags, REST routes, environment variables, devices |
| [Training](docs/TRAINING.md) | `run.sh` step by step, data layout, environment variables, checkpoints and resuming |
| [Design](docs/DESIGN.md) | The pruning recipe, each decision and how it departs from DiariZen, the code map |
| [Results](docs/RESULTS.md) | All test and dev numbers, the ablations, the pruning run step by step |
| [Releasing](docs/RELEASING.md) | Exporting to ONNX, uploading, PyPI and Docker releases |

## 7. Limitations

- **English is the weak side, most of all when streaming.** English loses more than Khmer to pruning and to short chunks (LibriSpeech test-clean 10.0% WER with full context, 13.7% at 640 ms). Use `final="rescore"`, a longer chunk, or `karna-large` (offline) when English accuracy matters.
- **Streaming expects a steady input level.** The running input statistics follow the whole stream; a sudden large level change hurts the rest of it unless `norm_tau_s` is set (README §4.3).
- **No punctuation or casing.** Output is lowercase with no punctuation, because the Omnilingual character vocabulary has no Khmer punctuation.
- **A character language model, not a word one.** Beam search with [karna-lm](https://huggingface.co/Netra-Lab/karna-lm) lowered error on nearly every real-world proxy, for example karna-base OpenSLR Khmer CER 11.3 → 8.5 and karna-large test-other WER 13.3 → 11.0 ([docs/RESULTS.md](docs/RESULTS.md#8-real-world-proxies-inference-only-2026-11-26)), but it barely helps on spontaneous, colloquial Khmer (kmcorpus 37.0 → 36.9). `language` only limits which characters can be written; English from a microphone is still weak.
- **Long files are split at pauses.** Training used clips of 1–25 s, so files over 30 s are cut at pauses (as in live transcription), each piece decoded with 1 s of the previous one as context. A cut inside a word can still cost a few characters.
- **Two languages only.** The models were trained and tested on Khmer and English only; other languages Omnilingual supports will have degraded.
- **The Khmer corpus is a manual download.** [DDD](https://huggingface.co/datasets/Digital-Divide-Data/khmer-speech-dataset) is public, but `training/run.sh` doesn't fetch it, and it reads DDD through its own shard index (see [docs/TRAINING.md](docs/TRAINING.md)).

## 8. Licensing

This project is released under the Apache License 2.0 (see [LICENSE](LICENSE)); [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md) lists what it builds on.
- **Weights:** derived from Meta's Omnilingual ASR CTC models, released under Apache 2.0.
- **`training/karna_train/hardconcrete.py`:** ported from DiariZen, which is MIT-licensed.
- **Training data:** DDD is CC BY-SA 4.0 ([Digital Divide Data](https://huggingface.co/datasets/Digital-Divide-Data/khmer-speech-dataset)), LibriSpeech, FLEURS, nxkmer-tts-450 and km-speech-corpus are CC BY 4.0, iany and OpenSLR 42 are CC BY-SA 4.0. **khm-asr-open declares no licence and grkpp is research-only; both are in karna-base's training mix and were used at the maintainers' risk.** Check them before commercial use.

## References

1. **Omnilingual ASR: Open-Source Multilingual Speech Recognition for 1600+ Languages**  
   *Omnilingual ASR team, Meta AI*  
   2025.  
   [facebookresearch/omnilingual-asr](https://github.com/facebookresearch/omnilingual-asr)

2. **Fine-tune Before Structured Pruning: Towards Compact and Accurate Self-Supervised Models for Speaker Diarization**  
   *Jiangyu Han et al.*  
   Interspeech 2025.  
   [arXiv:2505.24111](https://arxiv.org/abs/2505.24111)

3. **Efficient and Generalizable Speaker Diarization via Structured Pruning of Self-Supervised Models**  
   *Jiangyu Han et al.*  
   2025.  
   [arXiv:2506.18623](https://arxiv.org/abs/2506.18623)

4. **DPHuBERT: Joint Distillation and Pruning of Self-Supervised Speech Models**  
   *Yifan Peng, Yui Sudo, Shakeel Muhammad, Shinji Watanabe*  
   Interspeech 2023.  
   [arXiv:2305.17651](https://arxiv.org/abs/2305.17651)

5. **Learning Sparse Neural Networks through L0 Regularization**  
   *Christos Louizos, Max Welling, Diederik P. Kingma*  
   ICLR 2018.  
   [arXiv:1712.01312](https://arxiv.org/abs/1712.01312)

6. **FLEURS: Few-shot Learning Evaluation of Universal Representations of Speech**  
   *Alexis Conneau et al.*  
   SLT 2022.  
   [arXiv:2205.12446](https://arxiv.org/abs/2205.12446)

7. **LibriSpeech: an ASR corpus based on public domain audio books**  
   *Vassil Panayotov, Guoguo Chen, Daniel Povey, Sanjeev Khudanpur*  
   ICASSP 2015.  
   [OpenSLR 12](https://www.openslr.org/12)

8. **Khmer ASR Cultural Dataset**  
   *Digital Divide Data*  
   Hugging Face Datasets.  
   [Digital-Divide-Data/khmer-speech-dataset](https://huggingface.co/datasets/Digital-Divide-Data/khmer-speech-dataset)
