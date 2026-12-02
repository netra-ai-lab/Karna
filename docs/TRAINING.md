# Training Karna

Everything for training lives in `training/` and is separate from the `karna` package, so the package never needs it. One command runs the whole recipe for one model size:

```bash
bash training/setup.sh                              # .venv with karna + karna_train (PyTorch)
cp training/local.env.example training/local.env      # then point it at your data
training/run.sh base                                   # omniASR CTC-300M -> karna-base v1 (73M)
training/run.sh large                                  # omniASR CTC-1B   -> karna-large v1 (204M)
```

`run.sh` reproduces the first release. The released v2 models come from the v2 chains, `scripts/run_chain.sh base_v2|large_v2`, after the same assets, manifests and conversion (see **karna-base v2** below).

Each step skips itself once its output exists, and each training stage resumes from its last checkpoint. To continue after an interruption, run the same command again.

## 1. What `run.sh` does

| Step | Command | Output |
| --- | --- | --- |
| 1. Assets | `scripts/00_get_assets.sh 1b\|300m` | stock checkpoint, char tokenizer, LibriSpeech (100 + 360 h, dev, test) |
| 2. Manifests | `scripts/01_prepare_data.py` and `--only fleurs` | `data/*.jsonl`, `data/*_units.json`; downloads FLEURS en_us from the Hub |
| 3. Convert | `python -m karna_train.convert --size 1b\|300m` | `<KARNA_MODELS_DIR>/<name>/<name>.karna.pt`, after a logit-parity check against fairseq2 |
| 4. Chain | `scripts/run_chain.sh large\|base` | `runs/<size>/…`, then `runs/eval/<size>.json` and `runs/eval/<size>_teacher.json` |
| 5. Release | `scripts/06_export_pruned.py`, `scripts/05_export_teacher.py`, `export.sh` | `runs/<size>/release/` in the Hugging Face layout, and `release/onnx/karna-<size>/`, the ONNX model folder the package runs |

`scripts/run_chain.sh` runs the stages in this order:

| Stage | Config (`configs/<size>/`) | What it does |
| --- | --- | --- |
| 1 | `stage1_finetune.yaml` | CTC fine-tune of the full model. Its weights are exported to `teacher.pt`. |
| 2 | `stage2_prune_s80.yaml` | Hard Concrete gates on heads and FFN units, plus distillation to the teacher, at 80% target sparsity. |
| Cut | `scripts/04_apply_pruning.py` | Folds the gates into the weights and removes pruned structures. Checks that the cut model reproduces the masked one. |
| 2b | `stage2b_distill.yaml` | Distillation with the mask frozen. |
| 3 | `stage3_recover.yaml` | CTC plus frame-level KL to the teacher's outputs, for 16k steps. |

The method and the reasons behind it are in [DESIGN.md](DESIGN.md), and every number is in [RESULTS.md](RESULTS.md).

## 2. Data and paths

All locations are environment variables. `training/local.env` (git-ignored) sets them once for a machine, and an unset variable defaults to a folder inside `training/`:

| Variable | Default | Holds |
| --- | --- | --- |
| `KARNA_MODELS_DIR` | `training/pretrained` | `omniASR-CTC-1B/`, `omniASR-CTC-300M/` (stock `.pt`, converted `.karna.pt`) and `omniASR_tokenizer.model` |
| `ASR_ROOT` | `training/corpora/khmer` | the Khmer corpus (below) |
| `LIBRI_DIR` | `training/corpora/librispeech` | `LibriSpeech/<subset>/`, downloaded by step 1 |
| `FLEURS_EN_DIR` | `training/corpora/fleurs-en` | FLEURS en_us wavs, written by step 2 |
| `KARNA_CACHE` | `training/cache` | decoded eval audio and the generated fairseq2 asset cards |

**The Khmer corpus is a manual download.** DDD is public at [Digital-Divide-Data/khmer-speech-dataset](https://huggingface.co/datasets/Digital-Divide-Data/khmer-speech-dataset) (CC BY-SA 4.0, 450,396 utterances), but the scripts don't fetch it. Training reads it through a shard index of our own (the DDD rows re-sharded into 4,423 parquet files), so `ASR_ROOT` must already hold:

```
data/dataset/train.tsv                 DDD training index: shard_path, row_index, transcript, duration, speaker_id, source
data/dataset/train/*.parquet           DDD shards: columns audio.bytes, transcript
data/fleurs_train/*.parquet            FLEURS-km train shards, same schema
manifests/val_indomain.jsonl           DDD test set (held out, reporting only)
manifests/train_combined.json          {"exclude_keys": [...]} rows never trained on
manifests/test_fleurs_test.jsonl       FLEURS-km test
manifests/dev_fleurs.jsonl             FLEURS-km validation
```

`scripts/01_prepare_data.py` documents each output file at its top. DDD rows recorded at 48 kHz are resampled to 16 kHz when they are read.

### Extra Khmer corpora (prepared; no released model is trained on them yet)

Six more Khmer corpora are downloaded, checked, cleaned and normalised by `training/prepare_extra.sh` (`scripts/09_prepare_extra.py`, code in `karna_train/extra_*.py` and `khnorm.py`). They go to `EXTRA_DATA_DIR/<name>/`. Verify needs a Python with onnxruntime (`INFER_PY`).

| Dataset | Licence |
| --- | --- |
| [NTQAI/nxkmer-tts-450](https://huggingface.co/datasets/NTQAI/nxkmer-tts-450) | CC BY 4.0 (auto-gated: accept the terms with your HF account first) |
| [rinabuoy/khm-asr-open](https://huggingface.co/datasets/rinabuoy/khm-asr-open) | none declared |
| [seanghay/khmer_grkpp_speech](https://huggingface.co/datasets/seanghay/khmer_grkpp_speech) | research only (the uploader doesn't own it) |
| [sengtha/iany-khmer-voice](https://huggingface.co/datasets/sengtha/iany-khmer-voice) | CC BY-SA 4.0 |
| [seanghay/km-speech-corpus](https://huggingface.co/datasets/seanghay/km-speech-corpus) | CC BY 4.0 |
| [OpenSLR 42](https://openslr.org/42/) | CC BY-SA 4.0 |

Each step is re-runnable on its own:

1. `download` fetches the dataset at a pinned revision and checks sizes and sha256. NTQAI's 60 GB of 48 kHz shards are resampled to 16 kHz one by one as they land.
2. `audit` is read-only. For every row it measures:
   - audio: decode, rate, clipping, silence, level, rough SNR, duplicates
   - text: Unicode form, characters outside the vocabulary, punctuation, digits, spacing, repeats
3. `clean` writes 16 kHz FLAC shards in the DDD schema and records every row's fate in `rows.parquet`:
   - targets are normalised by `khnorm.normalize_target`, to DDD's conventions, measured by `--reference`
   - edge silence over 0.5 s is cut to 0.3 s
4. `verify` decodes every kept clip with karna-large and excludes:
   - clips with CER above 0.6
   - clips with an odd speaking rate and CER above 0.3
5. `manifests` builds the hold-outs, removes eval overlap and duplicates, and writes the train manifests to `data/extra/`.
6. `report` writes `data/extra/extra_report.md`, which has to be reviewed before the data is used.

Target conventions (`khnorm.py`):
- Phrase-break spaces, as in DDD: word-segmented corpora such as OpenSLR 42 get their Khmer–Khmer spaces removed.
- Khmer digits.
- No punctuation and no `ៗ`. Neither is in the vocabulary; DDD's targets drop them too.
- Latin in lower case.
- Lossless Khmer repairs only:
  - split vowels
  - doubled signs
  - deprecated code points
  - the legacy `ុ` written for muusikatoan or triisap (`សុី` → `ស៊ី`)
- Any other unwritable sequence, spoken symbols (`%`, `៛`) and annotation tags drop the row.

Two of the corpora are our real-world test proxies: km-speech-corpus is `kmcorpus` and OpenSLR 42 is `slr42`. The exact clips `scripts/realworld_eval.py` samples are never trained on. Every corpus also gets a dev set (for tuning and early stopping) and a test set (reporting only), held out from every training manifest, the other corpora's included:

| Corpus | dev | test | Split by |
| --- | --- | --- | --- |
| km-speech-corpus | `kmcorpus_vid_dev` | `kmcorpus_vid_test` | whole videos |
| OpenSLR 42 | `slr42_spk_dev` (2 speakers) | `slr42_spk_test` (2 speakers) | speaker |
| iany-khmer-voice | `iany_dev` (6 speakers, 84 clips) | `iany_test` (8 speakers, 166 clips) | speaker **and** prompt: all 78 speakers read the same 86 prompts, so 24 prompts are held out too. Held-out speakers' other readings are dropped. Training keeps 64 speakers × 62 prompts (2.9 h). |
| nxkmer-tts-450 | `nxkmer_dev` | `nxkmer_test` | the dataset's own splits |
| khm-asr-open | `khmasr_dev` (16 blocks of 50 train clips) | `khmasr_test` (its test split) | contiguous blocks: no speaker labels |
| khmer-grkpp-speech | `grkpp_dev` | `grkpp_test` | contiguous blocks of 20, about 10 % each: one long recording per run of clips |

## 3. Running one stage

```bash
cd training && source scripts/env.sh
scripts/run_stage.sh configs/base/stage2_prune_s80.yaml [--set optim.max_steps=50 ...]
"$PY" scripts/03_evaluate.py runs/base/stage3_recover/latest.pt --name my_eval [--sets ddd_test libri_test_clean]
"$PY" scripts/07_time_inference.py            # inference time of each teacher and Karna model -> runs/eval/inference_time.json
```

`scripts/env.sh` reads `local.env` and picks the interpreter: the repo's `.venv` if present, else `python3`. It also puts `training/` and the repo root on `PYTHONPATH`.

**karna-base v2 and karna-large v2 (the released models).** `configs/base_v2/` is the base chain with a full-pass Stage 1 (about 62k steps), 960 h of LibriSpeech and a longer Stage 3 ([DESIGN.md](DESIGN.md) §4). `configs/large_v2/` is the same v2 chain for the 1B: the full-pass Stage 1, then the v1 1B prune / 2b / recovery settings with the v2 changes (6k-step sparsity ramp, 24k-step Stage 3). Both need train-other-500:

```bash
SUBSETS=train-other-500 scripts/00_get_assets.sh 300m      # or scripts/fetch_parallel.sh on a capped line
"$PY" scripts/01_prepare_data.py --only libri \
    --libri-subsets train-clean-100,train-clean-360,train-other-500 --libri-out data/libri_train_960.jsonl
scripts/run_chain.sh base_v2                                # -> runs/base_v2/, runs/eval/base_v2{,_teacher}.json
scripts/run_chain.sh large_v2                               # the 1B: Stage 1 ~88 h, then ~2 more days on an RTX 3060
```

**Ablations.** The configs that reproduce the ablations in [RESULTS.md](RESULTS.md) are in `configs/experiments/`:
- `a_prune_from_stock`: no Stage 1;
- `large_b1_ctc`: Stage 3 with CTC only;
- `large_b2_kd8k`: Stage 3 with KD for 8k steps.

## 4. Checkpoints and resuming

Rerun the same command to continue from `<run_dir>/latest.pt`.

- **When it saves.** `latest.pt` is written:
  - every `save.every_steps` steps or `save.every_minutes` minutes, whichever comes first;
  - on SIGINT/SIGTERM, after the current step;
  - after a crash outside the optimizer step;
  - at the end of the stage.
- **What it holds.**
  - fp32 master weights and AdamW moments, which can be stored in bf16 with `save.moments_dtype`;
  - gates and Lagrange multipliers;
  - the step counter, from which the LR and sparsity schedules follow;
  - data progress (the epoch and the finished data units);
  - Python, NumPy, torch and CUDA RNG states;
  - the config and the git commit.
- **How it writes.** Each save goes to a temp file that is then renamed, so a crash mid-save never loses the previous checkpoint. If the disk can't hold the temp file, the save is skipped with a warning.
- **One checkpoint per run.** The configs set `save.best: false`, so each run keeps only `latest.pt`. Evals still run every `eval.every_steps` and are logged to `metrics.jsonl`.
- **Supervision.** `scripts/run_stage.sh` relaunches the trainer after a crash, up to 5 times in a row.
  - To stop it cleanly, run `kill -TERM <its pid>`.
  - Exit codes: 0 = done, 3 = stopped, anything else = crash.
- **Refusing a bad resume.** A resume is refused if the stage, init, teacher, seed, pruning units, precision, target sparsity, distillation layers, language mix or KD weight changed.
- **Data position.** Progress is tracked per *unit*: one DDD parquet shard, or one chunk of 100 LibriSpeech utterances. A resumed epoch skips finished units. A crash can repeat at most the tail of a few units, and never skips one.

## 5. Outputs

```
training/runs/
├── large/ base/
│   ├── stage1_finetune/      DONE, metrics.jsonl, teacher.pt
│   ├── stage2_prune_s80/     latest.pt (gated), pruned.pt + pruned.json (per-layer architecture)
│   ├── stage2b_distill/      latest.pt
│   ├── stage3_recover/       latest.pt  <- the released model
│   └── release/              karna-<size>/, teacher/ (PyTorch), onnx/karna-<size>/ (ONNX)
├── experiments/              the ablation runs
├── eval/<name>.json          test-set scores, parameters, GMAC/s, real-time factor
└── logs/                     <size>_<stage>.log, chain_<size>.log
```

Training logs go to `runs/logs/<size>_<stage>.log` and metrics to `<run_dir>/metrics.jsonl`.

## 6. Precision modes

`model.precision` in a config is one of:

| Mode | Use |
| --- | --- |
| `amp` | fp32 weights with bf16 autocast. The 300M stages and every pruned-model stage use it. |
| `offload` | bf16 weights and gradients on the GPU; fp32 master weights and AdamW moments in host memory, updated there each step (`karna_train/offload.py`). The 1B stages use it. |

Stage 2 freezes the CNN feature extractor, since its channels aren't pruned, and uses gradient checkpointing. All gates are sampled once per forward pass, outside the checkpointed region, so the recompute during backward sees the same masks (`tests/test_model.py`).

## Exporting to ONNX

The `karna` package runs ONNX model folders, not PyTorch weights. `training/export.sh` turns a release
folder, a checkpoint or a published model into one, then runs it **through the package's own code** and
compares the text with PyTorch. It fails below 99% identical transcripts:

```bash
CHECK=path/to/audio_folder training/export.sh runs/base/release/karna-base     # -> runs/base/release/onnx/karna-base/
KARNA_BUNDLES=runs/base/release/onnx karna transcribe speech.wav --model karna-base
```

The folder holds `model.onnx` (audio and lengths in, per-frame best token and frame counts out),
`vocab.json` and `netra-model.json` (the settings the runtime reads, and a sha256 per file). It is
uploaded as `onnx/` in the model's Hugging Face repo ([RELEASING.md](RELEASING.md)).
