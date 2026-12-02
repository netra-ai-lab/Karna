"""Check, clean and normalise the extra Khmer corpora (the steps after ``extra_data.download``).

    audit    read-only: per-row audio and text measurements -> <root>/audit/rows.parquet, audit.json,
             samples/ (30 rows to listen to and read)
    clean    the rules in khnorm.py plus audio rules -> <root>/v1/*.parquet (16 kHz FLAC, the
             DDD shard schema: audio, transcript, ...) and <root>/v1/rows.parquet (every row's fate)

Every row keeps an ``id`` (``<file>:<row>``) and a ``source_id`` (the original clip name), so a
decision can always be traced back to the published file.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import re
import random
from collections import Counter
from collections.abc import Iterator
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .extra_data import SAMPLE_RATE, SOURCES, root

FRAME = 320                    # 20 ms, the model's frame
ABS_FLOOR = 5e-4               # the endpointer's floor (karna/streaming.py)
MIN_S, MAX_S = 1.0, 25.0       # training clip lengths (karna_train/data.py)


@dataclass
class Row:
    id: str            # <file>:<row>
    split: str         # train / validation / test as published
    audio: bytes | None
    text: str | None
    speaker: str | None
    source_id: str     # the original clip name
    meta_duration: float | None = None


# --------------------------------------------------------------------------- readers


def _split_of(name: str) -> str:
    stem = Path(name).name
    for s in ("validation", "test", "train"):
        if stem.startswith(s):
            return s
    return "train"


def _parquet_rows(files: list[Path], base: Path, text_col: str, *, speaker_col: str | None = None,
                  dur_col: str | None = None) -> Iterator[Row]:
    import pyarrow.parquet as pq

    for f in files:
        pf = pq.ParquetFile(f)
        cols = [c for c in ("audio", text_col, speaker_col, dur_col) if c]
        i = 0
        for batch in pf.iter_batches(batch_size=128, columns=cols):
            d = batch.to_pydict()
            for j in range(batch.num_rows):
                a = d["audio"][j] or {}
                rel = str(f.relative_to(base))
                yield Row(f"{rel}:{i}", _split_of(f.name), a.get("bytes"), d[text_col][j],
                          d[speaker_col][j] if speaker_col else None, a.get("path") or f"{rel}:{i}",
                          d[dur_col][j] if dur_col else None)
                i += 1


def iter_rows(name: str) -> Iterator[Row]:
    r = root(name)
    if name == "nxkmer-tts-450":
        base = r / "raw16k"
        yield from _parquet_rows(sorted(base.glob("data/*.parquet")), base, "text", speaker_col="speaker",
                                 dur_col="duration_seconds")
    elif name in ("khm-asr-open", "khmer-grkpp-speech", "km-speech-corpus"):
        base = r / "raw"
        col = {"khm-asr-open": "sentence", "khmer-grkpp-speech": "transcription",
               "km-speech-corpus": "transcription"}[name]
        yield from _parquet_rows(sorted(base.glob("data/*.parquet")), base, col)
    elif name == "iany-khmer-voice":
        base = r / "raw"
        with open(base / "metadata.csv", newline="", encoding="utf-8") as f:
            for i, m in enumerate(csv.DictReader(f)):
                p = base / m["file_name"]
                yield Row(f"metadata.csv:{i}", "train", p.read_bytes() if p.is_file() else None, m["sentence"],
                          m["speaker"], m["file_name"],
                          float(m["duration_ms"]) / 1000 if m.get("duration_ms") else None)
    elif name == "slr42":
        yield from _slr42_rows(r)
    else:
        raise KeyError(name)


def _slr42_rows(r: Path) -> Iterator[Row]:
    ex = r / "raw" / "extracted"
    tsv = sorted(ex.rglob("line_index.tsv")) if ex.is_dir() else []
    if tsv:
        wavs = {p.stem: p for p in tsv[0].parent.rglob("*.wav")}
        for i, line in enumerate(tsv[0].read_text(encoding="utf-8").splitlines()):
            if not line.strip():
                continue
            clip, text = line.split("\t", 1)
            clip = clip.strip()
            p = wavs.get(clip)
            yield Row(f"line_index.tsv:{i}", "train", p.read_bytes() if p else None, text, clip.rsplit("_", 1)[0],
                      f"{clip}.wav")
        return
    # the copy already on disk (khmer-asr-corpus/v1/test/slr42, 16 kHz FLAC), used until the zip lands
    from . import ASR_ROOT

    import pyarrow.parquet as pq

    f = ASR_ROOT / "data/dataset/test/slr42/test-00000-of-00001.parquet"
    t = pq.read_table(f)
    for i, (a, text) in enumerate(zip(t.column("audio").to_pylist(), t.column("transcript").to_pylist())):
        clip = Path(a["path"]).stem
        yield Row(f"ondisk:{i}", "train", a["bytes"], text, clip.rsplit("_", 1)[0], a["path"])


# --------------------------------------------------------------------------- audio measurements


def decode_16k(raw: bytes) -> tuple[np.ndarray, int, int]:
    """Mono float32 at 16 kHz, plus the source rate and channel count."""
    import soundfile as sf
    import soxr

    audio, sr = sf.read(io.BytesIO(raw), dtype="float32", always_2d=True)
    ch = audio.shape[1]
    x = audio.mean(axis=1)
    if sr != SAMPLE_RATE:
        x = soxr.resample(x, sr, SAMPLE_RATE, quality="VHQ").astype(np.float32)
    return np.ascontiguousarray(x, dtype=np.float32), int(sr), int(ch)


def pcm_sha1(x: np.ndarray) -> str:
    """Hash of the 16-bit PCM, so the same recording matches across FLAC / WAV encodings."""
    q = np.clip(np.round(x * 32768), -32768, 32767).astype("<i2")
    return hashlib.sha1(q.tobytes()).hexdigest()


def speech_bounds(x: np.ndarray) -> tuple[int, int, np.ndarray]:
    """First and last 20 ms frame above the silence threshold (frame index), and the frame RMS.

    The threshold is 35 dB under the clip's 95th-percentile frame, and never below ABS_FLOOR."""
    n = len(x) // FRAME
    if n == 0:
        return 0, -1, np.zeros(0, np.float32)
    rms = np.sqrt(np.mean(x[: n * FRAME].reshape(n, FRAME) ** 2, axis=1) + 1e-12)
    thr = max(ABS_FLOOR, float(np.percentile(rms, 95)) * 10 ** (-35 / 20))
    on = np.flatnonzero(rms > thr)
    if on.size == 0:
        return 0, -1, rms
    return int(on[0]), int(on[-1]), rms


def audio_stats(raw: bytes | None) -> dict:
    if not raw:
        return {"decode_error": "missing"}
    try:
        x, sr, ch = decode_16k(raw)
    except Exception as e:  # noqa: BLE001 - a bad file is a finding, not a crash
        return {"decode_error": f"{type(e).__name__}: {e}"[:200]}
    n = len(x)
    first, last, rms = speech_bounds(x)
    p95 = float(np.percentile(rms, 95)) if rms.size else 0.0
    p10 = float(np.percentile(rms, 10)) if rms.size else 0.0
    return {
        "decode_error": None, "sr": sr, "channels": ch, "duration": n / SAMPLE_RATE,
        "peak": float(np.abs(x).max()) if n else 0.0,
        "clip_frac": float(np.mean(np.abs(x) >= 0.99)) if n else 0.0,
        "rms": float(np.sqrt(np.mean(x ** 2))) if n else 0.0,
        "dc": float(np.mean(x)) if n else 0.0,
        "lead_sil": first * FRAME / SAMPLE_RATE if last >= 0 else n / SAMPLE_RATE,
        "trail_sil": (len(rms) - 1 - last) * FRAME / SAMPLE_RATE if last >= 0 else n / SAMPLE_RATE,
        "snr_db": float(20 * np.log10((p95 + 1e-9) / (p10 + 1e-9))),
        "sha1": pcm_sha1(x),
    }


def _stats_chunk(items: list[bytes | None]) -> list[dict]:
    return [audio_stats(b) for b in items]


# --------------------------------------------------------------------------- text measurements

_KH = "ក-៿"


def text_features(raw: str | None) -> dict:
    import re
    import unicodedata

    t = unicodedata.normalize("NFC", raw or "")
    km = len(re.findall(f"[{_KH}]", t))
    return {
        "km_chars": km,
        "spaces": t.count(" "),
        "zero_width": len(re.findall("[​‌‍⁠﻿]", t)),
        "nfc_changed": t != (raw or ""),
        "latin": bool(re.search("[A-Za-z]", t)),
        "arabic_digits": bool(re.search("[0-9]", t)),
        "khmer_digits": bool(re.search("[០-៩]", t)),
    }


# --------------------------------------------------------------------------- audit


def audit(name: str, *, workers: int = 6, join_khmer: bool = False) -> dict:
    """Measure every row (nothing is changed) and write <root>/audit/."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    from karna.text import CharVocab

    from .khnorm import normalize_target

    vocab = CharVocab.default()
    out_dir = root(name) / "audit"
    out_dir.mkdir(parents=True, exist_ok=True)
    records: list[dict] = []
    oov_chars: Counter = Counter()
    punct: Counter = Counter()
    pending: list[Row] = []

    def flush(pool: ProcessPoolExecutor) -> None:
        chunks = [[r.audio for r in pending[i:i + 16]] for i in range(0, len(pending), 16)]
        stats = [s for part in pool.map(_stats_chunk, chunks) for s in part]
        for r, s in zip(pending, stats):
            tgt = normalize_target(r.text, vocab, join_khmer=join_khmer)
            rec = {"id": r.id, "split": r.split, "source_id": r.source_id, "speaker": r.speaker,
                   "raw_text": r.text or "", "meta_duration": r.meta_duration, **s, **text_features(r.text),
                   "target": tgt.text, "tags": tgt.tags, "drop": tgt.drop, "oov": tgt.oov}
            records.append(rec)
            for ch in (r.text or ""):
                if ch not in vocab.index and not ch.isspace():
                    oov_chars[ch] += 1
                if unicodedata_cat(ch).startswith("P") or ch in "។៕៖ៗ៘៙៚":
                    punct[ch] += 1
        pending.clear()

    with ProcessPoolExecutor(workers) as pool:
        for i, r in enumerate(iter_rows(name)):
            pending.append(r)
            if len(pending) >= 512:
                flush(pool)
                print(f"  {name}: {len(records)} rows audited", flush=True)
        flush(pool)

    rows = pa.Table.from_pylist(records)
    pq.write_table(rows, out_dir / "rows.parquet")
    summary = summarize(name, records, oov_chars, punct, vocab)
    (out_dir / "audit.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    _write_samples(name, records, out_dir)
    print(f"{name}: {len(records)} rows, {summary['hours']:.2f} h -> {out_dir}", flush=True)
    return summary


def unicodedata_cat(ch: str) -> str:
    import unicodedata

    return unicodedata.category(ch)


def _pct(values: list[float], qs=(1, 5, 50, 95, 99)) -> dict:
    if not values:
        return {}
    a = np.asarray(values, dtype=np.float64)
    return {f"p{q}": round(float(np.percentile(a, q)), 4) for q in qs} | {"mean": round(float(a.mean()), 4)}


def summarize(name: str, records: list[dict], oov_chars: Counter, punct: Counter, vocab) -> dict:
    ok = [r for r in records if not r.get("decode_error")]
    dur = [r["duration"] for r in ok]
    km_chars = sum(r["km_chars"] for r in records)
    sha = Counter(r["sha1"] for r in ok)
    text = Counter(r["raw_text"] for r in records)
    meta_mismatch = [r for r in ok if r.get("meta_duration") and abs(r["meta_duration"] - r["duration"]) > 0.05]
    cps = [len(r["target"].replace(" ", "")) / r["duration"] for r in ok if r["target"] and r["duration"] > 0]
    tag_counts = Counter(t for r in records for t in r["tags"])
    drop_counts = Counter(t for r in records for t in r["drop"])
    n = max(len(records), 1)
    return {
        "dataset": name, "source": SOURCES[name].url, "licence": SOURCES[name].licence,
        "rows": len(records), "hours": sum(dur) / 3600,
        "splits": dict(Counter(r["split"] for r in records)),
        "speakers": len({r["speaker"] for r in records if r["speaker"]}) or None,
        "audio": {
            "decode_errors": len(records) - len(ok),
            "decode_error_examples": [r["decode_error"] for r in records if r.get("decode_error")][:5],
            "sample_rates": dict(Counter(r["sr"] for r in ok)),
            "channels": dict(Counter(r["channels"] for r in ok)),
            "duration_s": _pct(dur),
            "under_1s": sum(d < MIN_S for d in dur), "over_25s": sum(d > MAX_S for d in dur),
            "hours_over_25s": sum(d for d in dur if d > MAX_S) / 3600,
            "meta_duration_mismatch": len(meta_mismatch),
            "clipped_over_1pct": sum(r["clip_frac"] > 0.01 for r in ok),
            "clipped_any": sum(r["clip_frac"] > 0 for r in ok),
            "near_silent": sum(r["rms"] < ABS_FLOOR for r in ok),
            "dc_over_0.01": sum(abs(r["dc"]) > 0.01 for r in ok),
            "lead_sil_over_1s": sum(r["lead_sil"] > 1 for r in ok),
            "trail_sil_over_1s": sum(r["trail_sil"] > 1 for r in ok),
            "rms_dbfs": _pct([20 * np.log10(r["rms"] + 1e-9) for r in ok]),
            "snr_db": _pct([r["snr_db"] for r in ok]),
            "duplicate_audio_rows": sum(c - 1 for c in sha.values() if c > 1),
        },
        "text": {
            "empty": sum(not r["raw_text"].strip() for r in records),
            "nfc_changed": sum(r["nfc_changed"] for r in records),
            "zero_width_rows": sum(r["zero_width"] > 0 for r in records),
            "spaces_per_khmer_char": round(sum(r["spaces"] for r in records) / max(km_chars, 1), 4),
            "rows_latin": round(sum(r["latin"] for r in records) / n, 4),
            "rows_arabic_digits": round(sum(r["arabic_digits"] for r in records) / n, 4),
            "rows_khmer_digits": round(sum(r["khmer_digits"] for r in records) / n, 4),
            "top_oov_chars": [[c, f"U+{ord(c):04X}", k] for c, k in oov_chars.most_common(20)],
            "punctuation": [[c, k] for c, k in punct.most_common(20)],
            "duplicate_text_rows": sum(c - 1 for c in text.values() if c > 1),
            "most_repeated_texts": [[t[:80], c] for t, c in text.most_common(5) if c > 1],
            "target_chars_per_s": _pct(cps),
        },
        "normalisation": {"tags": dict(tag_counts.most_common()), "drop_reasons": dict(drop_counts.most_common()),
                          "rows_dropped_by_text": sum(bool(r["drop"]) for r in records)},
    }


def _write_samples(name: str, records: list[dict], out_dir: Path, k: int = 30) -> None:
    """30 random rows as 16 kHz wavs plus their raw text and target, to listen to and read."""
    import soundfile as sf

    rng = random.Random(f"{name}-samples")
    pick = set(r["id"] for r in rng.sample(records, min(k, len(records))))
    sdir = out_dir / "samples"
    sdir.mkdir(exist_ok=True)
    lines = []
    for r in iter_rows(name):
        if r.id not in pick:
            continue
        rec = next(x for x in records if x["id"] == r.id)
        fn = f"{len(lines):02d}.wav"
        if r.audio:
            try:
                x, _, _ = decode_16k(r.audio)
                sf.write(sdir / fn, x, SAMPLE_RATE)
            except Exception:  # noqa: BLE001
                fn = None
        lines.append({"wav": fn, "id": r.id, "source_id": r.source_id, "duration": rec.get("duration"),
                      "raw_text": rec["raw_text"], "target": rec["target"], "tags": rec["tags"], "drop": rec["drop"]})
        if len(lines) == len(pick):
            break
    with open(sdir / "samples.jsonl", "w", encoding="utf-8") as f:
        for line in lines:
            f.write(json.dumps(line, ensure_ascii=False) + "\n")


# --------------------------------------------------------------------------- reference conventions


def reference(out: Path, *, sample: int = 20000) -> dict:
    """The text conventions of what Karna already trains on (DDD train, FLEURS-km train), measured the
    same way as the audit, so the new corpora can be normalised to match."""
    import pyarrow.parquet as pq

    from karna.text import CharVocab

    from . import ASR_ROOT
    from .khnorm import normalize_target

    vocab = CharVocab.default()
    csv.field_size_limit(1 << 24)
    with open(ASR_ROOT / "data/dataset/train.tsv", newline="", encoding="utf-8") as f:
        ddd = [r["transcript"] for r in csv.DictReader(f, delimiter="\t")]
    ddd = random.Random(0).sample(ddd, min(sample, len(ddd)))
    fleurs = pq.read_table(ASR_ROOT / "data/dataset/test/fleurs/train-00000-of-00001.parquet",
                           columns=["transcription"]).column("transcription").to_pylist()
    result = {}
    for label, texts in (("ddd_train", ddd), ("fleurs_km_train", fleurs)):
        feats = [text_features(t) for t in texts]
        km = sum(f["km_chars"] for f in feats)
        tgts = [normalize_target(t, vocab) for t in texts]
        punct = Counter(ch for t in texts for ch in t if unicodedata_cat(ch).startswith("P") or ch in "។៕៖ៗ៘៙៚")
        n = len(texts)
        result[label] = {
            "rows": n,
            "spaces_per_khmer_char": round(sum(f["spaces"] for f in feats) / max(km, 1), 4),
            "rows_latin": round(sum(f["latin"] for f in feats) / n, 4),
            "rows_arabic_digits": round(sum(f["arabic_digits"] for f in feats) / n, 4),
            "rows_khmer_digits": round(sum(f["khmer_digits"] for f in feats) / n, 4),
            "punctuation": [[c, k] for c, k in punct.most_common(15)],
            "khnorm_tags": dict(Counter(t for x in tgts for t in x.tags).most_common()),
            "khnorm_would_drop": dict(Counter(t for x in tgts for t in x.drop).most_common()),
        }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    return result


# --------------------------------------------------------------------------- clean

#: a dataset whose transcripts separate words (OpenSLR 42: 0.19 spaces per Khmer character, DDD 0.024)
#: has its Khmer-to-Khmer spaces removed, to match DDD's phrase-break spaces
JOIN_KHMER_ABOVE = 0.10
MAX_TEXT_COPIES = 5          # the same sentence at most 5 times per speaker (a TTS voice repeating a
                             # prompt). Different speakers reading one prompt are kept: crowd corpora
                             # (iany: 79 speakers on shared prompts) are worth exactly that variety.
TRIM_OVER, TRIM_TO = 0.5, 0.3  # leading / trailing silence over 0.5 s is cut to 0.3 s
MAX_CLIP_FRAC = 0.01
SHARD_SECONDS = 900          # ~0.25 h per shard, the size of a DDD training unit


def encode_clip(raw: bytes) -> tuple[bytes | None, float, str | None]:
    """Decode, trim long edge silence, encode as 16 kHz FLAC. (flac bytes, seconds, error)."""
    import soundfile as sf

    try:
        x, _, _ = decode_16k(raw)
    except Exception as e:  # noqa: BLE001
        return None, 0.0, f"{type(e).__name__}"
    first, last, _ = speech_bounds(x)
    if last >= 0:
        lead, trail = first * FRAME / SAMPLE_RATE, (len(x) // FRAME - 1 - last) * FRAME / SAMPLE_RATE
        a = int(max(0.0, lead - TRIM_TO) * SAMPLE_RATE) if lead > TRIM_OVER else 0
        b = len(x) - (int(max(0.0, trail - TRIM_TO) * SAMPLE_RATE) if trail > TRIM_OVER else 0)
        x = x[a:b]
    buf = io.BytesIO()
    sf.write(buf, np.clip(x, -1.0, 32767 / 32768), SAMPLE_RATE, format="FLAC", subtype="PCM_16")
    return buf.getvalue(), len(x) / SAMPLE_RATE, None


def _encode_chunk(items: list[bytes]) -> list[tuple[bytes | None, float, str | None]]:
    return [encode_clip(b) for b in items]


def clean(name: str, *, workers: int = 6) -> dict:
    """Apply the rules to every audited row and write <root>/v1/ (shards + rows.parquet + clean.json)."""
    import shutil

    import pyarrow as pa
    import pyarrow.parquet as pq

    from karna.text import CharVocab

    from .data import ctc_usable
    from .khnorm import normalize_target

    vocab = CharVocab.default()
    r = root(name)
    summary_in = json.loads((r / "audit" / "audit.json").read_text())
    audit_rows = {a["id"]: a for a in pq.read_table(r / "audit" / "rows.parquet").to_pylist()}
    join = summary_in["text"]["spaces_per_khmer_char"] > JOIN_KHMER_ABOVE
    out = r / "v1"
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)

    # pass 1: decisions that need no audio (text rules, audit measurements, duplicates)
    seen_audio: set[str] = set()
    text_copies: Counter = Counter()
    fate: dict[str, dict] = {}
    for rid, a in audit_rows.items():
        drop: list[str] = []
        tgt = normalize_target(a["raw_text"], vocab, join_khmer=join)
        drop += tgt.drop
        if a.get("decode_error"):
            drop.append("decode_error")
        else:
            if a["clip_frac"] > MAX_CLIP_FRAC:
                drop.append("clipped")
            if a["rms"] < ABS_FLOOR:
                drop.append("near_silent")
            if a["sha1"] in seen_audio:
                drop.append("duplicate_audio")
            seen_audio.add(a["sha1"])
        if not drop:
            key = (tgt.text, a["speaker"] or "")
            text_copies[key] += 1
            if text_copies[key] > MAX_TEXT_COPIES:
                drop.append("text_repeat_cap")
        fate[rid] = {"id": rid, "split": a["split"], "source_id": a["source_id"], "speaker": a["speaker"],
                     "raw_text": a["raw_text"], "target": tgt.text, "tags": tgt.tags, "drop": drop,
                     "sha1": a.get("sha1"), "shard": None, "row": None, "duration": None}

    # pass 2: audio of the rows still in: trim, length and CTC checks, shards
    shard_rows: list[dict] = []
    shard_secs = 0.0
    n_shards = 0

    def write_shard() -> None:
        nonlocal shard_rows, shard_secs, n_shards
        if not shard_rows:
            return
        path = out / f"{name}-{n_shards:05d}.parquet"
        for i, row in enumerate(shard_rows):
            fate[row["id"]]["shard"], fate[row["id"]]["row"] = path.name, i
        table = pa.table({
            "audio": [{"bytes": x["audio"], "path": x["source_id"]} for x in shard_rows],
            "transcript": [x["target"] for x in shard_rows],
            "raw_text": [x["raw_text"] for x in shard_rows],
            "duration": [x["duration"] for x in shard_rows],
            "speaker": [x["speaker"] for x in shard_rows],
            "source_id": [x["source_id"] for x in shard_rows],
            "id": [x["id"] for x in shard_rows],
            "split": [x["split"] for x in shard_rows],
            "tags": [x["tags"] for x in shard_rows],
        })
        pq.write_table(table, path, row_group_size=64)
        n_shards += 1
        shard_rows, shard_secs = [], 0.0

    pending: list[Row] = []

    def flush(pool: ProcessPoolExecutor) -> None:
        nonlocal shard_secs
        chunks = [[p.audio for p in pending[i:i + 16]] for i in range(0, len(pending), 16)]
        enc = [e for part in pool.map(_encode_chunk, chunks) for e in part]
        for p, (flac, secs, err) in zip(pending, enc):
            f = fate[p.id]
            if err:
                f["drop"].append("decode_error")
                continue
            f["duration"] = secs
            if secs < MIN_S:
                f["drop"].append("too_short")
            elif secs > MAX_S:
                f["drop"].append("too_long")
            elif not ctc_usable(int(secs * SAMPLE_RATE), len(vocab.encode(f["target"])[0])):
                f["drop"].append("ctc_unusable")
            if f["drop"]:
                continue
            shard_rows.append({**f, "audio": flac})
            shard_secs += secs
            if shard_secs >= SHARD_SECONDS:
                write_shard()
        pending.clear()

    with ProcessPoolExecutor(workers) as pool:
        done = 0
        for row in iter_rows(name):
            if fate[row.id]["drop"]:
                continue
            pending.append(row)
            if len(pending) >= 256:
                flush(pool)
                done += 256
                print(f"  {name}: {done} rows encoded, {n_shards} shards", flush=True)
        flush(pool)
        write_shard()

    rows = list(fate.values())
    pq.write_table(pa.Table.from_pylist(rows), out / "rows.parquet")
    kept = [x for x in rows if not x["drop"]]
    summary = {
        "dataset": name, "join_khmer_spaces": join, "max_text_copies": MAX_TEXT_COPIES,
        "rows_in": len(rows), "rows_kept": len(kept),
        "hours_kept": sum(x["duration"] for x in kept) / 3600,
        "shards": n_shards,
        "drop_reasons": dict(Counter(d for x in rows for d in x["drop"]).most_common()),
        "rows_dropped_by_first_reason": dict(Counter(x["drop"][0] for x in rows if x["drop"]).most_common()),
        "tags_kept": dict(Counter(t for x in kept for t in x["tags"]).most_common()),
        "speakers_kept": len({x["speaker"] for x in kept if x["speaker"]}) or None,
    }
    (out / "clean.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(summary, indent=1, ensure_ascii=False), flush=True)
    return summary


# --------------------------------------------------------------------------- verify


def levenshtein(a: str, b: str) -> int:
    """Edit distance, bit-parallel (Myers 1999 / Hyyrö 2003): one pass over ``b`` with big ints."""
    if not a:
        return len(b)
    if not b:
        return len(a)
    peq: dict[str, int] = {}
    for i, ch in enumerate(a):
        peq[ch] = peq.get(ch, 0) | (1 << i)
    m = len(a)
    mask = (1 << m) - 1
    high = 1 << (m - 1)
    pv, mv, score = mask, 0, m
    for ch in b:
        eq = peq.get(ch, 0)
        xv = eq | mv
        xh = (((eq & pv) + pv) ^ pv) | eq
        ph = mv | (~(xh | pv) & mask)
        mh = pv & xh
        if ph & high:
            score += 1
        elif mh & high:
            score -= 1
        ph = ((ph << 1) | 1) & mask
        mh = (mh << 1) & mask
        pv = mh | (~(xv | ph) & mask)
        mv = ph & xv
    return score


def cer(ref: str, hyp: str) -> float:
    r, h = ref.replace(" ", ""), hyp.replace(" ", "")
    return levenshtein(r, h) / max(len(r), 1)


FLAG_CER = 0.6
SUSPECT_CER = 0.3


def _decode_batched(asr, audio: list[np.ndarray], max_batch_seconds: float, language: str = "auto") -> list[str]:
    """Greedy text of every clip, in batches of similar length holding at most ``max_batch_seconds``
    of audio (ORT's GPU arena only grows: 16 clips of 12 s already need a 1.3 GB conv buffer for
    karna-large). A batch that still fails is retried one clip at a time."""
    order = sorted(range(len(audio)), key=lambda i: len(audio[i]))
    hyp: list[str | None] = [None] * len(audio)
    batch: list[int] = []

    def run(idx: list[int]) -> None:
        try:
            texts = asr.transcribe([audio[i] for i in idx], batch_size=len(idx), decoder="greedy",
                                   language=language)
        except RuntimeError:
            if len(idx) == 1:
                raise
            texts = [asr.transcribe(audio[i], decoder="greedy", language=language) for i in idx]
        for i, t in zip(idx, texts):
            hyp[i] = t

    for i in order:
        if batch and (len(batch) + 1) * len(audio[i]) / SAMPLE_RATE > max_batch_seconds:
            run(batch)
            batch = []
        batch.append(i)
    if batch:
        run(batch)
    return hyp  # type: ignore[return-value]


def verify(name: str, *, workers: int = 6, model: str = "karna-large", device: str = "cuda",
           max_batch_seconds: float = 100.0) -> dict:
    """Decode every kept clip with a released model (greedy, no LM) and store its CER against the
    target -> <root>/v1/verify.parquet. Targets without Latin letters are decoded with
    ``language="km"``: with ``auto``, karna-large writes some spontaneous Khmer in Latin letters
    ("iam y been a snim" for a correct ហើយម៉េចបាននៅស្ងៀម). On km-speech-corpus this changed few
    exclusions (3,738 -> 3,733): the model is weak on short spontaneous clips, so a high CER there
    doesn't prove a bad transcript. Excluded from the manifests: clips over FLAG_CER, and clips
    outside the dataset's 1st-99th percentile of characters per second with a CER over SUSPECT_CER."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    import karna
    from karna.audio import load_audio

    out = root(name) / "v1"
    asr = karna.load_model(model, device=device)
    recs = []
    shards = sorted(out.glob(f"{name}-*.parquet"))
    for k, shard in enumerate(shards):
        t = pq.read_table(shard, columns=["audio", "transcript", "id", "duration"])
        audio = [load_audio(a["bytes"], SAMPLE_RATE) for a in t.column("audio").to_pylist()]
        refs = t.column("transcript").to_pylist()
        latin = [bool(re.search("[a-z]", r)) for r in refs]
        hyp: list[str] = [""] * len(audio)
        for lang, use in (("km", [not x for x in latin]), ("auto", latin)):
            idx = [i for i, u in enumerate(use) if u]
            if idx:
                for i, h in zip(idx, _decode_batched(asr, [audio[i] for i in idx], max_batch_seconds, lang)):
                    hyp[i] = h
        for i, (rid, ref, dur) in enumerate(zip(t.column("id").to_pylist(), t.column("transcript").to_pylist(),
                                                t.column("duration").to_pylist())):
            recs.append({"id": rid, "shard": shard.name, "row": i, "duration": dur, "target": ref, "hyp": hyp[i],
                         "cer": cer(ref, hyp[i]), "cps": len(ref.replace(" ", "")) / max(dur, 1e-6)})
        if k % 20 == 0 or k == len(shards) - 1:
            print(f"  {name}: {k + 1}/{len(shards)} shards verified", flush=True)
    cps = np.array([r["cps"] for r in recs]) if recs else np.zeros(1)
    lo, hi = (float(np.percentile(cps, 1)), float(np.percentile(cps, 99))) if recs else (0.0, 0.0)
    for r in recs:
        flags = []
        if r["cer"] > FLAG_CER:
            flags.append("high_cer")
        if r["cps"] < lo or r["cps"] > hi:
            flags.append("cps_outlier")      # information only: 2 % of any dataset by construction
            if r["cer"] > SUSPECT_CER:
                flags.append("suspect")      # an odd speaking rate *and* a poor match: likely misaligned
        r["flags"] = flags
        r["exclude"] = "high_cer" in flags or "suspect" in flags
    pq.write_table(pa.Table.from_pylist(recs), out / "verify.parquet")
    c = np.array([r["cer"] for r in recs]) if recs else np.zeros(1)
    tot_err = sum(levenshtein(r["target"].replace(" ", ""), r["hyp"].replace(" ", "")) for r in recs)
    tot_ref = sum(len(r["target"].replace(" ", "")) for r in recs)
    summary = {
        "dataset": name, "model": model, "decoder": "greedy", "rows": len(recs),
        "corpus_cer": tot_err / max(tot_ref, 1),
        "row_cer": {f"p{q}": round(float(np.percentile(c, q)), 4) for q in (10, 25, 50, 75, 90, 95, 99)},
        "cps_bounds": [round(lo, 3), round(hi, 3)], "flag_cer": FLAG_CER,
        "flagged": {"high_cer": sum("high_cer" in r["flags"] for r in recs),
                    "cps_outlier": sum("cps_outlier" in r["flags"] for r in recs),
                    "suspect": sum("suspect" in r["flags"] for r in recs),
                    "excluded": sum(r["exclude"] for r in recs)},
        "hours_excluded": sum(r["duration"] for r in recs if r["exclude"]) / 3600,
    }
    (out / "verify.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(summary, indent=1), flush=True)
    return summary
