# Next karna-base: one CTC model for files and live, trained on the larger pool

2026-11-29, refined with the user. **This round is training and testing only.** Packaging, the API and the live engine come later, after the trained model has been measured.

**Status (2026-11-29, 23:30):** the code is written and tested; run A is armed. On the user's instruction ("once the data, cleaning, and normalization is finish, start training for many many steps") it starts by itself when the last corpus (nxkmer) is prepared, without a separate sign-off of the data report. `training/runs/launch_stream_a.sh` (unit `karna-launch-a`, log `training/runs/logs/launch_stream_a.log`) waits for the pipeline, gates on `pytest training/tests`, sets nxkmer's share and starts `configs/base_stream/stream_a.yaml`.

karna-base goes first because it is the fast one (the last 16k-step stage took 5.3 h on the RTX 3060). karna-large follows the same recipe only if karna-base passes.

## The model

The architecture is the same as today: the karna-base encoder (71M) and its **CTC head**, the only output head.
- No attention decoder, no other decoder.
- The CTC head keeps the full 9,812-column vocabulary, so the trained model loads in every existing script: `evaluate.py`, `export_onnx.py`, `realworld_eval.py`, `tune_lm.py`.
- English works as it does now. The `auto` character set (blank + 84 Khmer + a–z, 0–9, space, `' - \ ` |`) is unchanged.

Decoding is CTC in both modes:
- greedy, the per-frame best character
- or beam search with the LM, as the existing scripts already do

## Training (`training/`)

| # | Change | What it does | Where |
| --- | --- | --- | --- |
| 1 | **Data** | The mix: DDD + FLEURS km/en + LibriSpeech, plus the six corpora (train manifests only).<br>`khnorm` is applied to DDD targets too: DDD keeps the legacy `ុ` spellings, and its capitals are garbled.<br>nxkmer (read speech) is capped at a fixed share of the Khmer audio. In the self-feedback work, a TTS pool at half the mix raised Latin false positives on SLR42.<br>FLEURS stays at `fleurs_fraction` 0.2. | `data.py`, new `configs/base_stream/` |
| 2 | **Augmentation** (none today) | On the fly, each with its own probability:<br>- background noise (MUSAN / ESC-50) at 0–20 dB SNR<br>- simulated rooms (RIRS_NOISES)<br>- far-field: reverb, a lower level, then noise<br>- telephone band<br>- speed 0.9 / 1.0 / 1.1<br>The noise and RIR files that `scripts/realworld_eval.py` samples are excluded, so its noisy and far conditions stay unseen. | new `augment.py`, `data.py` |
| 3 | **Dynamic chunk training** | About half the batches use full attention, as now. The rest are chunked: a random chunk size from 160 ms to 1.28 s and a random left context. A frame sees its own chunk and the past, never later audio. The loss is CTC against the transcript in every batch. | `model.py`, `train.py` |
| 4 | **Eval in both modes** | Dev sets are scored at full context and at 640 ms chunks during training. Checkpoint selection needs both. | `train.py`, config |

### Chunked mode inside the encoder

Three parts assume the whole utterance is there. Each gets a chunk-mode version. Full-context mode is unchanged, so the trained model exports and runs offline exactly like karna-base 1.3.0.

- **Self-attention.** The mask allows the frame's own chunk plus N past chunks. Attention is already SDPA with `attn_mask` (`model.py`), so this is a mask builder.
- **Positional convolution** (128 frames, centred; it would look 1.28 s ahead). In chunk mode a frame reads the real frames before it and inside its chunk, and zeros after the chunk's end: the same zeros it reads after the end of every utterance (`model.chunked_pos_conv`). It runs as one causal conv plus one conv per chunk, so it costs about the same as the full conv, and a live engine needs only the last 64 input frames as cache.
  - **Not kept: the strictly causal conv** (the future taps dropped). On the released karna-base it gave empty output on every clip (CER 1.000 on 60 DDD and 60 LibriSpeech dev clips) and a training loss of about 4.1 against 0.4. Zero-future at 640 ms: DDD 0.184, LibriSpeech CER 0.266 before any training.
  - Measured one at a time on that model (DDD / LibriSpeech CER, 640 ms): full context 0.026 / 0.063; chunk attention mask alone 0.064 / 0.127; zero-future conv alone 0.163 / 0.201; chunked normalisation alone 0.025 / 0.067. All three: 0.712 at 160 ms, 0.350 at 320 ms, 0.184 at 640 ms, 0.118 at 1.28 s. That is the starting point chunk training has to close.
- **Input normalisation** (mean and variance of the whole utterance). In chunk mode, statistics come from the audio up to the current chunk, as a live session would have them (`normalize_audio_chunked_`; each block ends 80 samples past the chunk, where the conv front end's last window ends). It costs nothing on the released model.

### Not in this round

| Option | Why it's out |
| --- | --- |
| Distillation from another model | the user's decision. **One exception (user, 2026-11-30):** the frozen 1.3.0 model is a KD anchor on clean clips in full-context batches, because CTC alone drifted clean English (LibriSpeech dev WER 0.115 → 0.148 by step 4k, with 464 h or 961 h of English), as `docs/DESIGN.md` recorded for the original recovery stage. |
| Intermediate / self-conditioned CTC | The user's matched 2×2 (`khmer-self-feedback-asr/results/2x2/`): flat CTC 2.43 val / 22.36 FLEURS-test vs self-conditioned at layers 8/16 2.59 / 22.87. No other tap positions were tested. |
| Attention decoder | Bounded at 1–8 % of errors where Karna is weak (`ctc-decoder.md`). |
| CR-CTC | It doubles the compute per step. |
| A 127-column output layer | It would save about 10M parameters and keep all of Khmer + English. It's deferred because it changes the vocabulary that every script expects. It's lossless, so it can be done at packaging time. |

### Runs

| Run | What | When |
| --- | --- | --- |
| **A** | rows 1–4 | first |
| **B** (control) | the same without chunk training | only if A misses the full-context bar, to tell whether chunk training or the data change caused it |

Run A is **200k steps** ("many many steps"): about 2.5 passes over the Khmer pool. A 160 s batch took 0.6 s on the 3060 in the smoke runs, so about 33 h of training plus about 4 h of evals every 2,000 steps (12 dev sets, each at full context and 640 ms). Settings: lr 5e-5, 1k warm-up, linear decay over the last 30 %, half the batches in chunk mode (chunks 160 / 320 / 640 / 1280 ms, left context all / 1.28 / 2.56 / 5.12 s), init from `Netra-Lab/karna-base@563d364` (package 1.3.0).

The Khmer pool per epoch: DDD 1,067 h (khnorm targets) + km-speech-corpus ×3, iany ×3, khm-asr-open ×2, slr42 ×2, grkpp ×2 (about 108 h) + nxkmer at the factor that makes it 20 % (set at launch from its train manifest). Augmentation: 40 % clean, 30 % noise (0–20 dB), 15 % reverb, 10 % far (room + 0–10 dB), 5 % phone; speed 0.9 / 1.1 on 30 %. In the 80-step smoke run, DDD at 640 ms went 0.184 → 0.075 with full context unchanged (0.026 → 0.027).

## Benchmark: today's workaround vs native streaming

The claim this round makes is that **native chunk streaming beats today's endpointed re-decoding**. The new model differs from 1.3.0 in two ways at once: training (data + augmentation) and the streaming method. So the benchmark has three systems, which separates the two:

| System | Model | How it streams |
| --- | --- | --- |
| **S0: today** | karna-base 1.3.0 | the workaround: the endpointer cuts at pauses, and the whole open utterance is re-decoded for each partial (`karna/streaming.py`, 1 s left context, 0.5 s padding) |
| **S1: new training, old method** | run A at full context (exported with the unchanged `export_onnx.py`) | the same workaround, the same settings |
| **S2: proposed** | run A in chunk mode | native: each chunk encoded once, text appended (`scripts/eval_chunked.py`); the same endpointer only marks sentence ends |
| **S3: two-pass** (added 2026-11-30) | run A, chunk mode for drafts, full context for finals | S2's drafts; each closed sentence decoded once more at full context (padding and 1 s of context as the workaround's finals), so the draft is rewritten once (`--system twopass`) |

- **S0 → S1** is what the training alone buys.
- **S1 → S2** is what the streaming method buys. That's the contribution.
- **S2 vs S3**: chunk mode gives up future context, so S2's finals may stay less accurate than full-context finals; S3 keeps S2's cheap, stable drafts and takes full-context accuracy for finals, at one extra encoder pass per sentence and one rewrite. S0 vs S2 at step 2k on dev clips (per clip, not live): FLEURS-km clean 0.149 (1.3.0 full) vs 0.222 (640 ms), far 0.628 vs 0.532, iany 0.320 vs 0.259.
- If run B exists, it can be benchmarked as a fourth row under S1's method.

**Fixed for every system:**
- the same audio
- the same endpointer settings (`ratio` 3, `min_segment_s` 5)
- the same decoding of finals: greedy, plus a second table with beam + LM
- S2's chunk size is picked on dev sets; everything is reported on test sets

**Sets:**
- the `realworld_eval` live proxies: FLEURS-km and LibriSpeech, clean / noise / reverb / far / phone; kmcorpus
- the new per-corpus test sets (`kmcorpus_vid_test`, `iany_test`, `slr42_spk_test`, `khmasr_test`, `grkpp_test`, `nxkmer_test`)

Audio is streamed as long sessions, as in `realworld_eval`'s live condition.

**Metrics:**

| Metric | What it measures | How |
| --- | --- | --- |
| **Final accuracy** | CER (Khmer, spaces removed) / WER (English) of the finals | same scoring as `realworld_eval` |
| **Partial accuracy** | how right the live text is while you're still talking | CER of each partial against the reference prefix it covers, averaged over time |
| **Stability** | how much shown text is later changed | share of displayed characters that are later rewritten, and how far back rewrites reach. S0 rewrites by design; S2 only appends, except where a beam + LM final differs from its streamed text. |
| **Latency** | how long after speech the text appears | On a simulated clock: audio arrives in real time, and each decode costs its measured compute time on the same device.<br>- **time to first character** of each utterance<br>- **character delay**: the median time from audio arrival to the character's appearance (character times from CTC peak frames of the full-context decode)<br>- **final delay** after speech ends |
| **Compute** | the work per second of audio | encoder frames processed per second of audio, which doesn't depend on the runtime (S0 re-encodes the open utterance on every partial), plus measured time per second of audio on CPU and GPU |
| **Files (no regression)** | full-context accuracy | S1's model vs 1.3.0 with `evaluate.py` and `realworld_eval.py` (greedy and beam + LM), on dev and test sets |

**Chunk sweep:** S2 at 160 / 320 / 640 / 1280 ms, shown as an accuracy-versus-latency curve, with S0 and S1 as single points on the same axes.

**The bar for moving on to packaging:**
- S2 at some chunk size of 1.28 s or less is at least as accurate as S0 on finals, with lower character delay and less compute. If S2 misses that, S3 is the candidate: S0-level or better finals with S2's drafts and less compute than S0.
- Files: S1's model is no worse than 1.3.0 on any dev set.

Test sets are scored once, on the final checkpoint.

## Before training starts

- Done: exclusions are misaligned (empty or 3× length mismatch) + suspect (cps outlier with CER > 0.3); CER > 0.6 alone is kept. The user asked to start without a separate sign-off.
- Done: noise/RIR split (`training/karna_train/noise_split.py`): rooms split whole, MUSAN by file, ESC-50 eval-only, about 30 % of groups on the eval side; the 92 room-noise recordings in `rir/` count as noise. `realworld_eval.py` now draws from the eval side only, so its results go to `realworld-v2` (new cache and output folders); the old numbers are not comparable.
- Done: rows 2–4 with tests (`training/tests/test_streaming_train.py`): no output in a chunk changes when later audio changes, the fast conv equals a per-chunk recomputation, a padded row equals the same row alone, chunked normalisation over one chunk equals the full one, the split is disjoint.
- Still to do (while run A trains): `eval_chunked.py`, and `realworld_eval.py`'s live mode with the partial-accuracy, stability, latency and compute metrics. Run S0 on `realworld-v2` as the fixed baseline.
