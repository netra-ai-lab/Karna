# Using Karna

Karna runs in four ways. All of them use the same ONNX models and give the same text. Python and the server can also transcribe live, as audio arrives ([Python](#live-transcription), [WebSocket](#live-transcription-v1stream)).

| Way in | Install | For |
| --- | --- | --- |
| [Docker image](#docker) | `docker run ... ghcr.io/netra-ai-lab/karna` | The web app and REST API, with both models inside and no Python needed |
| [Python](#python) | `pip install "netra-karna[cpu]"` | Scripts and pipelines |
| [Command line](#command-line) | the same package | Shell scripts and batch jobs |
| [Web app and REST API](#web-app-and-rest-api) | `pip install "netra-karna[full]"`, then `karna serve` | The Docker app, run without Docker |

Pick one ONNX Runtime extra: `cpu` (`onnxruntime`) or `gpu` (`onnxruntime-gpu`, CUDA). Installing both breaks both, because the two packages share one module name. Without either, `import karna` still works, but loading a model tells you which extra to install.

## Python

```python
import karna

asr = karna.load_model("karna-base")         # loads once; reuse it
asr.transcribe("speech.wav")                 # -> "text"
asr.transcribe(["a.wav", "b.flac"])          # -> ["text", "text"], same order
karna.transcribe("speech.wav")               # one call; the model is cached per process
asr.transcribe("speech.wav", language="km")  # Khmer: Latin letters are never written
asr.transcribe_long("meeting.mp3")           # any length: {"text", "segments": [{"start", "end", "text"}]}
```

**Language.** Karna's vocabulary has 9,812 characters inherited from Omnilingual, but only Khmer and English are ever right. `language` limits what the decoder may pick:

| `language` | Allowed characters |
| --- | --- |
| `auto` (default) | Khmer, ASCII letters, digits and punctuation |
| `km` | Khmer, digits and punctuation: no Latin letters |
| `en` | ASCII only |

The limit is applied before the model's last step (`karna/inference/bias.py`): the first time a model loads, Karna makes a copy of its graph with a `token_bias` input. That needs the `onnx` package, a dependency of `netra-karna`. The copy is cached in `KARNA_CACHE_DIR/graphs` (about 290 MB for karna-base and 870 MB for karna-large). Without `onnx`, `auto` still works and `km` / `en` raise an error.

Measured on Khmer speech:
- `km` removed every Latin letter (karna-base wrote 29–48 % Latin on a 50 s Chrome microphone recording);
- it lowered karna-large's CER on the golden FLEURS clip 0000 from 0.243 to 0.229.

`auto` gave the same golden transcripts as before. English text is unchanged in `auto` and `en`.

**Clean-up** (`clean=True`, the default; `karna.text.clean_khmer`) repairs Khmer that can't be written:
- a vowel or sign repeated back to back;
- e + aa written as two vowels;
- two vowels in a row;
- a coeng with no consonant after it;
- vowels at the start of a word.

Such sequences show as ◌. Streamed on the golden km clips, the clean-up took karna-large's CER in `auto` from 0.195 to 0.179.

| Call | |
| --- | --- |
| `karna.load_model(name_or_path="karna-base", device=None)` | A `Karna` object. `name_or_path` is a short name (`karna-base`, `karna-large`), a Hugging Face repo id with an `onnx/` folder, an `hf://repo/folder@revision` source, or a local model folder. |
| `Karna.transcribe(audio, batch_size=8, language="auto", clean=True, decoder="auto")` | Text for one input, or a list of texts for a list. Inputs are sorted by length and batched, then returned in your order. Each input is decoded in one pass. |
| `Karna.transcribe_long(audio, language="auto", clean=True, decoder="auto", batch_size=8, vad=None, context_s=1.0)` | A recording of any length, split at pauses as [live transcription](#live-transcription) does, each piece decoded with the last 1 s of the one before it as context. Returns `{"text", "segments"}`. `vad` is `energy` (default) or `silero`; other keywords go to the endpointer (e.g. `max_segment_s`). |
| `Karna.set_lm(path, **beam)` | The character language model for beam search (see [Decoding](#decoding)) and beam settings: `lm_weight`, `insertion_bonus` (Khmer characters), `insertion_bonus_latin` (ASCII and space), `beam`. |
| `karna.transcribe(audio, model="karna-base", device=None, batch_size=8, language="auto")` | Both steps in one call. |
| `karna.available_models()` | `{"karna-base": "Netra-Lab/karna-base", ...}` |
| `asr.device`, `asr.name`, `asr.num_parameters`, `asr.sample_rate` | What was loaded. `num_parameters` comes from the model folder's `netra-model.json`. |

An **input** is:
- a file path (wav, flac, ogg, mp3 and anything else libsndfile reads);
- the file's bytes;
- a mono 16 kHz waveform, as a numpy array (a torch tensor also works; Karna never imports torch);
- a `(waveform, sample_rate)` tuple, resampled to 16 kHz with soxr.

### Live transcription

`Karna.stream()` gives text while audio is still arriving, from a microphone or a socket:

```python
live = asr.stream()                          # karna.StreamingTranscriber
for chunk in chunks:                         # mono 16 kHz float32 numpy arrays, any size
    for event in live.feed(chunk):
        print(event["type"], event["segment"], event["text"])
for event in live.finish():                  # closes the last utterance
    print(event)
print(live.text)                             # every final, joined with spaces
```

Karna is an offline model with no streaming state, so live text comes from **endpointed re-decoding**:
1. An energy VAD splits the audio into utterances at pauses.
2. While an utterance is open, all of it is decoded again after every 0.8 s of new audio and sent as a `partial`, which may still change.
3. When it closes, it is decoded once more and sent as a `final`, which never changes.
4. From the second utterance on, each decode starts with the last 1 s of the previous utterance as context, and the text of those frames is dropped. On a 50 s Khmer microphone recording, this cut karna-base's share of Latin letters from 0.48 to 0.35 (`scripts/stream_eval.py`).

| Event | |
| --- | --- |
| `{"type": "partial", "segment": n, "text": ...}` | The open utterance so far. A newer partial or the final for `n` replaces it. |
| `{"type": "final", "segment": n, "text": ..., "start": s, "end": s}` | The utterance's text, and its place in the stream in seconds. An empty `text` means the segment was noise: clear its partial. |

An utterance closes:
- at a 600 ms pause once it holds 5 s of audio;
- at a 1.5 s pause, whatever its length;
- at 15 s, at its quietest point in the last 2 s.

Short pieces lose context: cut at every brief pause, a 2 s piece of Khmer can come back in Latin script. Each decode gets 0.5 s of silence on both sides, which brought karna-large back to the offline text on a quiet FLEURS clip.

The options are keyword arguments to `stream()`: `language`, `clean`, `decoder` (finals only), `partial_interval_s`, `pad_ms`, `context_s`, `min_silence_ms`, `min_segment_s`, `long_silence_ms`, `max_segment_s`, `preroll_ms`, `tail_ms`, `min_speech_ms`, `abs_floor`, `ratio` and `vad` (see `karna/streaming.py`).

`vad="silero"` detects speech with Silero VAD v5.1.2 (MIT, 2.3 MB, downloaded once from its GitHub tag into `KARNA_CACHE_DIR/vad` and checked by sha256) instead of the energy rule. It tells speech from noise, so in a noisy room segments close at pauses instead of running to the 15 s cut. But it scores much Khmer speech low, so the energy rule stays the default ([docs/RESULTS.md](RESULTS.md#8-real-world-proxies-inference-only-2026-11-26)).

How close it is: on the golden clips, fed in 100 ms chunks, 4 of 8 (clip, model) pairs give exactly the offline text, and the rest are 1–5 characters apart. A partial costs a decode of the whole open utterance, at the batch speed below: a 5 s utterance takes about 0.7 s with karna-base and 1.4 s with karna-large on the reference laptop CPU. A final arrives about 1 s (base) or 2–4 s (large) after the speaker stops; for long karna-large utterances (13 s) it was about 5–6 s. Shorter segments would bring finals sooner, but cost accuracy: on the 50 s microphone recording, karna-large's CER against its offline text went from 0.24 (segments up to 15 s) to 0.35 (8 s) and 0.60 (6 s).

For Khmer from a microphone, use karna-large. On the same 50 s recording, karna-large's live output was 0.6 % Latin letters, while karna-base's was 35–48 %, even offline.

Stereo is averaged to mono. `transcribe` decodes each input in one pass, and the models were trained on 1–25 s clips, so use `transcribe_long` for anything longer than about 30 s. The CLI and the server do this for you.

#### Native streaming (chunk-trained models)

A model trained with dynamic chunks (`netra-model.json` has a `streaming` entry and a `stream.onnx`) streams natively: `asr.stream()` picks `mode="native"` by itself (`mode="rewrite"` forces the re-decoding scheme above). Each chunk is encoded once against a bounded cache, so text settles in about half a second and is never rewritten, and the cost per chunk does not grow with the stream.

```python
asr = karna.load_model("karna-base-stream")
live = asr.stream(chunk_ms=640)              # 160-1280; 640 is the default
for chunk in chunks:
    for event in live.feed(chunk):           # partial and final events, as above
        print(event["type"], event["text"])
live.finish()
```

- `final="rescore"` decodes each closed utterance again in full context (beam search + LM when the model has one): more accurate, but a line may be rewritten when it closes.
- `norm_tau_s=20` makes the input normalisation follow level changes (a sudden drop of 20 dB otherwise hurts the rest of the stream); off by default, as in training.
- Lower-level: `karna.inference.stream_engine.NativeStreamer` (push samples, read `ids` / `text`).
- Export: `STREAM=1 training/export.sh <checkpoint>` writes `stream.onnx` next to `model.onnx`.

### Decoding

`decoder` picks how the model's per-frame scores become text:

| `decoder` | |
| --- | --- |
| `greedy` | The likeliest character per frame, repeats and blanks removed. What the published graph's `ids` output gives. |
| `beam` | CTC prefix beam search (`karna/inference/beam.py`), with a character 8-gram language model of Khmer and English text (`karna/inference/lm.py`, pure numpy). |
| `auto` (default) | `beam` when a language model is set, else `greedy`. |

The released models use [Netra-Lab/karna-lm](https://huggingface.co/Netra-Lab/karna-lm) (65 MB, CC BY-SA 4.0), downloaded at a pinned revision the first time a model loads, so `auto` means beam search. `KARNA_LM=none` (or `--lm none`, or `decoder="greedy"` per call) gives greedy decoding, exactly as before 1.3. `KARNA_LM=<file.npz>` or `asr.set_lm(path)` uses another model, and the beam settings tuned for each Karna model are read from `<file>.json` next to it. Local model folders and other repos get a language model only when `KARNA_LM` names one. If the model can't be downloaded and isn't cached (offline), Karna logs a warning and decodes greedily; `karna download` fetches it ahead of time. Build your own with `scripts/build_char_lm.py` (below), and tune its settings with `scripts/tune_lm.py`. Numbers are in [docs/RESULTS.md](RESULTS.md#8-real-world-proxies-inference-only-2026-11-26).

To make beam search possible, the cached graph copy (`KARNA_CACHE_DIR/graphs`) has one more output, `sub_logp`: log-probabilities over the blank and the 127 characters a model can write in `auto` mode, so the 9,812-wide scores still never leave the session. Live partials are always greedy; finals use `decoder`.

PyTorch checkpoints and release folders (`config.json` + `model.safetensors`) don't load here. They run in the training package (`karna_train.release.load_release`), and `training/export.sh` turns them into a model folder.

## Command line

```
karna transcribe AUDIO... [--model karna-base] [--device auto] [--batch-size 8] [--language auto|km|en]
                          [--decoder auto|greedy|beam] [--lm FILE.npz] [--format tsv]
karna models
karna download [MODEL...] [--device cpu] [--no-lm]
karna serve [--host 127.0.0.1] [--port 8000] [--model karna-base] [--device auto]
karna --version
```

| Command | |
| --- | --- |
| `transcribe` | `--format tsv` (default) prints `path<TAB>text` per file; `txt` prints the text only; `json` prints `{"model", "device", "results": [{"file", "text"}, ...]}`, with `segments` for files over 30 s. Files over 30 s are split at pauses (`transcribe_long`). `--lm` (or `KARNA_LM`) picks the language model: `karna-lm` (the default), a `.npz` file, or `none`. |
| `models` | The released models, their size and repo. |
| `download` | Fetches models and the language model now, for offline use later (then set `HF_HUB_OFFLINE=1`). `--device` fetches only the files that device needs; `--no-lm` skips the language model. |
| `serve` | The web app and REST API. Needs the `server` extra; without it, the command names the extra. |

`python -m karna` works the same as `karna`.

## Web app and REST API

`karna serve` (or the Docker image) serves the web page at `/` and the API under `/v1`. Interactive API docs are at `/docs`.

One worker thread runs the models, so jobs run one at a time, in order. A job is a directory under `KARNA_DATA_DIR`, so jobs survive restarts. The uploaded audio is deleted once the job has run.

| Route | |
| --- | --- |
| `GET /health` | `{"status": "ok"}`; the Docker HEALTHCHECK |
| `GET /v1/info` | Version, device, `models_ready`, the models and the limits. Needs no key. |
| `POST /v1/transcribe` | Form fields `file` (the audio), and optionally `model` and `language` (`auto`, `km` or `en`). Returns 202 with the queued job. With `?wait=true`, it blocks for up to 5 minutes and returns the finished job. Audio over 30 s is split at pauses, and `result.segments` gives each piece with its times. |
| `GET /v1/jobs` | All jobs, newest first |
| `GET /v1/jobs/{id}` | One job: `status` is `queued`, `running`, `done` or `failed` (with `error`); the text is in `result.text` |
| `DELETE /v1/jobs/{id}` | 204 |
| `GET /v1/jobs/{id}/export?format=txt\|json` | The text, or the whole job, as a download |
| `WebSocket /v1/stream` | Live transcription (below) |

```bash
curl -F file=@speech.wav "http://localhost:8000/v1/transcribe?wait=true"
curl -H "X-API-Key: $KEY" -F file=@speech.flac -F model=karna-large http://localhost:8000/v1/transcribe
```

### Live transcription: `/v1/stream`

The web page's **Live** button uses this. Text appears as you speak, and the session is saved as a job in Recent when you stop. Each utterance gets its own line, with an orange bar while it is open. The line settles from the front: words turn white once two drafts in a row agree on them, white text only grows and later drafts don't change it, and only the end of the line (about the last 4 s of speech) is grey. In a real-time karna-large session of a 50 s Khmer recording, 29 % of the open line was white and the final changed 3.3 % of the white characters. Once you move on, the grey words shimmer while the final decode runs; when the final arrives the whole line is white and never changes. **Settled only** in the stage header hides the grey words (the choice is remembered).

1. Open `ws://host:port/v1/stream` and send `{"type": "start", "model": "karna-base", "api_key": "..."}`. `model` and `api_key` are optional. Partials are decoded by the same model as finals. To get faster but rougher partials, send `"partial_model"`, for example `"karna-base"` with `"model": "karna-large"`: karna-base drafts came about every 1 s instead of every 1–3 s, but on a 50 s Khmer microphone recording they were mostly unreadable (CER 0.55 against 0.24 for karna-large). `"language"` is `auto`, `km` or `en`, and `"decoder"` is `auto`, `greedy` or `beam` (for finals), as in [Python](#python). A browser can't set headers on a WebSocket, so the key goes in this message; other clients may send `X-API-Key` or `Authorization: Bearer` instead.
2. The server answers `{"type": "ready", "model", "partial_model", "language", "decoder", "sample_rate": 16000, "max_seconds"}`.
3. Send binary frames of **16 kHz mono little-endian int16 PCM**, of any size; about 100 ms each works well.
4. The server sends `partial` and `final` events, as in [Live transcription](#live-transcription) above.
5. Send `{"type": "stop"}`. The server closes the last utterance and sends `{"type": "done", "text", "job", "reason"}`, then closes the socket. `job` is the saved job, or `null` when no speech was heard. `reason` is `stop`, `limit` (the session reached `KARNA_MAX_STREAM_SECONDS`) or `disconnect`. Saved jobs have `"live": true` and `result.segments` with times; no audio is kept.

The web page captures the microphone with an `AudioContext` at 16 kHz, so the browser resamples it. Firefox refuses that, so there the page resamples with a windowed-sinc filter (7 kHz cutoff); a plain averaging filter let 8–16 kHz noise alias into the speech band. Automatic gain control is off, because the model normalises each utterance itself. **Microphone** on the page picks the browser's noise suppression: **Filtered** (on, the default) or **Raw** (off). It is remembered, and applies to recordings too.

Live decodes run on the same worker as file jobs, ahead of any queued ones. A new partial is skipped while the last one is still decoding, so a slow machine sends fewer partials instead of falling behind. Close codes:
- **1003:** the first message wasn't a start message;
- **1008:** a missing or wrong key, or an unknown model, language or decoder (after an `error` event);
- **1013:** `KARNA_MAX_STREAMS` sessions are already open.

```python
import asyncio, json, websockets   # pip install websockets

async def live(pcm16: bytes):
    async with websockets.connect("ws://localhost:8000/v1/stream") as ws:
        await ws.send(json.dumps({"type": "start", "model": "karna-base"}))
        await ws.recv()                                     # ready
        for i in range(0, len(pcm16), 3200):                # 100 ms frames
            await ws.send(pcm16[i:i + 3200])
        await ws.send(json.dumps({"type": "stop"}))
        async for message in ws:
            event = json.loads(message)
            print(event["type"], event.get("text"))
```

Errors are JSON `{"detail": "..."}`:
- **401:** a missing or wrong key;
- **404:** no such job;
- **409:** an export of an unfinished job;
- **413:** an upload over the size limit;
- **422:** audio that can't be read, audio over the duration limit, or an unknown model.

For a chunk-trained model the server feeds each block to the model as it arrives (`NativeLiveSession`): there is no draft decoder, `partial` events grow and `final` events close an utterance. The start message may add `"final": "rescore"`; `partial_model` is ignored.

## Environment variables

| Variable | Default | |
| --- | --- | --- |
| `KARNA_DEVICE` | `auto` | The device when none is passed (see below) |
| `KARNA_BUNDLES` | *(unset)* | A folder of local model folders by short name (`<dir>/karna-base/netra-model.json`). Names missing from it come from Hugging Face. |
| `KARNA_ORT_SPIN` | `0` | `1` keeps ONNX Runtime's threads spinning between calls: a little faster under constant load, but busy CPUs when idle |
| `HF_HOME`, `HF_HUB_OFFLINE` | | Hugging Face's cache folder, and offline mode |
| `KARNA_HOST`, `KARNA_PORT` | `127.0.0.1`, `8000` | Where `karna serve` listens (the Docker image listens on `0.0.0.0`) |
| `KARNA_MODEL` | `karna-base` | The model the server loads at start; the other loads on first use |
| `KARNA_DATA_DIR` | `~/.cache/karna/server` | Where jobs live (`/data` in Docker) |
| `KARNA_CACHE_DIR` | `~/.cache/karna` | The graphs with a `token_bias` input and a `sub_logp` output, in `graphs/` (`/data/cache` in Docker) |
| `KARNA_LM` | `karna-lm` for the released models | The language model for beam search: `karna-lm`, a `.npz` file (tuned settings in `<file>.json`), or `none` for greedy decoding |
| `KARNA_VAD_MODEL` | *(unset: download)* | A local Silero VAD v5 file for `vad="silero"`, for offline use |
| `KARNA_API_KEY` | *(unset)* | Requires `X-API-Key: <key>` or `Authorization: Bearer <key>` on `/v1/*` except `/v1/info` |
| `KARNA_MAX_SECONDS` | `3600` | Longer audio is refused with 422. Audio over 30 s is split at pauses. |
| `KARNA_MAX_UPLOAD_MB` | `200` | Larger uploads are refused with 413 |
| `KARNA_KEEP_JOBS` | `200` | Finished jobs kept on disk; the oldest are deleted first |
| `KARNA_MAX_STREAM_SECONDS` | `600` | The longest live session; it then finishes as if stopped (`reason: "limit"`) |
| `KARNA_MAX_STREAMS` | `2` | Live sessions at once; more are refused with close code 1013 |

## Devices

| Device | Needs | |
| --- | --- | --- |
| `cpu` | `[cpu]` or `[gpu]` | Always available |
| `cuda`, `cuda:N` | `[gpu]`, an NVIDIA driver and CUDA 12 | |
| `tensorrt`, `tensorrt:N` | `[gpu]` and TensorRT | Falls back to CUDA, then CPU, op by op. Never picked by `auto`. |
| `openvino` | `onnxruntime-openvino` | Intel CPUs and iGPUs |
| `auto` | | `cuda` if usable, else `cpu` |

If a GPU device can't start, Karna logs a warning and runs on the CPU.

## Docker

```bash
docker run -d --name karna -p 8000:8000 -v karna-data:/data ghcr.io/netra-ai-lab/karna
docker run -d -p 8000:8000 -e KARNA_API_KEY=change-me -e KARNA_MODEL=karna-large ghcr.io/netra-ai-lab/karna
docker compose up --build              # from a checkout, see docker-compose.yml
```

The image is CPU-only. It has both models inside and runs offline (`HF_HUB_OFFLINE=1`), as a non-root user, with jobs in the `/data` volume. Every image build runs `docker/smoke_test.py`, which transcribes the test clips with both models. For a GPU, install the `gpu` extra on the host instead.

## Building the language model

```bash
python scripts/build_char_lm.py --out training/runs/lm/karna-char8      # 134 s on an i7-13700KF; a 65 MB file
python scripts/tune_lm.py --model karna-base --lm training/runs/lm/karna-char8.npz \
    --weights 0.3 0.5 0.7 --bonus 0.5 1 1.5 2 2.5 --bonus-latin 0.5
```

`build_char_lm.py` reads the text on this machine (paths at the top of the script): the Khmer web corpus, the ASR text corpus, the Khmer side of the Khmer-English MT corpus and the DDD training transcripts, plus the LibriSpeech-960 transcripts and the English side of the MT corpus. It samples each to a character quota, removes duplicates and every line that shares 20 characters with an evaluation sentence (FLEURS, DDD dev/test, SLR42, kmcorpus, Common Voice, LibriSpeech dev/test, the golden clips), and counts an interpolated modified Kneser-Ney 8-gram with pruning. It writes `<out>.npz` and `<out>.json`, a manifest with the sources, hashes, counts and bits per character. `tune_lm.py` grid-searches the beam settings on the dev sets of `scripts/realworld_eval.py`, which include spontaneous speech (`kmcorpus_dev`): there, a large insertion bonus makes karna-large insert characters, so pick a setting that is no worse than greedy on any dev set. Copy the chosen settings into the manifest as `"beam": {"karna-base": {...}, "karna-large": {...}}`.
