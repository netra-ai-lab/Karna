"""The extra Khmer corpora: where each one comes from, and its download.

Six datasets join DDD + FLEURS. Each has a folder ``EXTRA_DATA_DIR/<name>/``:

    raw/      the download as published (pinned revision), kept as is
    raw16k/   nxkmer-tts-450 only: its 48 kHz shards resampled to 16 kHz FLAC one by one, the
              48 kHz original deleted after its sha256 checked (60 GB; re-download by revision)
    v1/       checked, cleaned and normalised shards (scripts/09_prepare_extra.py)
    PROVENANCE.json   repo, revision, licence, file hashes, dates

``scripts/09_prepare_extra.py`` drives the steps; this module holds the registry and the
download, so tests and the trainer can import the registry without the CLI.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import shutil
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path

from . import EXTRA_DIR

SAMPLE_RATE = 16_000
# hf_xet stalled at 0 bytes on this connection (2026-11-29); plain HTTP ran at the line's ~3 MB/s
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")


@dataclass(frozen=True)
class Source:
    name: str
    licence: str
    url: str
    repo: str | None = None          # Hugging Face dataset id
    revision: str | None = None      # pinned commit
    zip_url: str | None = None       # OpenSLR
    mirrors: tuple[str, ...] = ()    # faster copies of zip_url, tried first
    zip_bytes: int | None = None
    per_shard_16k: bool = False      # convert each parquet to 16 kHz as it lands, then drop the original
    notes: str = ""
    extra: dict = field(default_factory=dict)


SOURCES: dict[str, Source] = {s.name: s for s in [
    Source("nxkmer-tts-450", "CC BY 4.0", "https://huggingface.co/datasets/NTQAI/nxkmer-tts-450",
           repo="NTQAI/nxkmer-tts-450", revision="2d18fa5b419b1ece9b14167a1e469a3c5ff4132e",
           per_shard_16k=True,
           notes="455.9 h, 101,716 recordings, 38 speakers, 48 kHz 16-bit studio TTS recordings. "
                 "Auto-gated (access accepted with the user's HF account)."),
    Source("khm-asr-open", "none declared (user accepted the risk, 2026-11-29)",
           "https://huggingface.co/datasets/rinabuoy/khm-asr-open",
           repo="rinabuoy/khm-asr-open", revision="b7e080977ab9a8c57c7be2a6a59421cb6b730718",
           notes="26,309 clips (train 25,538, test 771). No card; probably repackages open sets."),
    Source("khmer-grkpp-speech", "research only, uploader does not own it (user accepted the risk, 2026-11-29)",
           "https://huggingface.co/datasets/seanghay/khmer_grkpp_speech",
           repo="seanghay/khmer_grkpp_speech", revision="6bbc1d70f84a7fc251bd16ccd23c99e93cacd90d",
           notes="4.4 h, 533 forced-aligned clips (Khmer Speech of Phnom Penh Gendarmerie)."),
    Source("iany-khmer-voice", "CC BY-SA 4.0", "https://huggingface.co/datasets/sengtha/iany-khmer-voice",
           repo="sengtha/iany-khmer-voice", revision="63d87ce4893926d28b5100ebbe546458b3646c21",
           notes="5.3 h, 5,629 crowd-sourced read clips, 79 anonymous per-device speaker ids. "
                 "Contributors in CREDITS.md."),
    Source("km-speech-corpus", "CC BY 4.0", "https://huggingface.co/datasets/seanghay/km-speech-corpus",
           repo="seanghay/km-speech-corpus", revision="88709b3a5fffb4323cc560a49688ad67a15405c2",
           notes="10.4 h, 14,943 clips. The same corpus as the kmcorpus real-world test proxy "
                 "(khmer-asr-corpus/v1/test/kmcorpus)."),
    Source("slr42", "CC BY-SA 4.0", "https://openslr.org/42/",
           zip_url="https://openslr.org/resources/42/km_kh_male.zip", zip_bytes=866_086_951,
           mirrors=("https://openslr.trmal.net/resources/42/km_kh_male.zip",
                    "https://openslr.elda.org/resources/42/km_kh_male.zip"),
           notes="OpenSLR 42, Google's Khmer TTS recordings (male). The same corpus as the slr42 "
                 "real-world test proxy (khmer-asr-corpus/v1/test/slr42)."),
]}


def root(name: str) -> Path:
    return EXTRA_DIR / name


def sha256_file(path: Path, chunk: int = 1 << 22) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(chunk):
            h.update(b)
    return h.hexdigest()


def _provenance(name: str) -> dict:
    p = root(name) / "PROVENANCE.json"
    return json.loads(p.read_text()) if p.is_file() else {}


def _write_provenance(name: str, **update) -> None:
    src = SOURCES[name]
    prov = _provenance(name)
    prov.update({"name": name, "url": src.url, "repo": src.repo, "revision": src.revision,
                 "zip_url": src.zip_url, "licence": src.licence, "notes": src.notes})
    prov.update(update)
    p = root(name) / "PROVENANCE.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(prov, indent=2, ensure_ascii=False) + "\n")
    tmp.replace(p)


# --------------------------------------------------------------------------- download


def _hub_files(src: Source) -> list[tuple[str, int, str | None]]:
    """(path, size, lfs sha256) of every file in the dataset repo at the pinned revision."""
    from huggingface_hub import HfApi

    info = HfApi().dataset_info(src.repo, revision=src.revision, files_metadata=True)
    return [(f.rfilename, f.size or 0, f.lfs.sha256 if f.lfs else None) for f in info.siblings]


def download(name: str, *, workers: int = 4) -> None:
    src = SOURCES[name]
    if src.zip_url:
        return _download_zip(name)
    if src.per_shard_16k:
        return _download_per_shard_16k(name, workers=workers)
    from huggingface_hub import snapshot_download

    raw = root(name) / "raw"
    t0 = time.time()
    snapshot_download(src.repo, repo_type="dataset", revision=src.revision, local_dir=raw, max_workers=workers)
    files = _verify(raw, _hub_files(src))
    _write_provenance(name, downloaded=time.strftime("%Y-%m-%d"), files=files)
    print(f"{name}: {len(files)} files verified in {time.time() - t0:.0f} s", flush=True)


def _verify(raw: Path, expected: list[tuple[str, int, str | None]]) -> dict:
    """Size of every file and sha256 of every LFS file against the Hub; returns {path: sha256}."""
    out, bad = {}, []
    for rel, size, sha in expected:
        p = raw / rel
        if not p.is_file() or p.stat().st_size != size:
            bad.append(f"{rel}: size {p.stat().st_size if p.is_file() else 'missing'} != {size}")
            continue
        if sha:
            got = sha256_file(p)
            if got != sha:
                bad.append(f"{rel}: sha256 {got} != {sha}")
                continue
            out[rel] = sha
    if bad:
        raise SystemExit("verification failed:\n  " + "\n  ".join(bad))
    return out


def _download_zip(name: str) -> None:
    src = SOURCES[name]
    raw = root(name) / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    zp = raw / Path(src.zip_url).name
    # openslr.org itself gave 85 KB/s here and mirrors stall, so a transfer slower than 100 KB/s
    # for 30 s is dropped and resumed (-C -) from the next mirror, for a few rounds
    for url in [*src.mirrors, src.zip_url] * 4:
        if zp.is_file() and zp.stat().st_size == src.zip_bytes:
            break
        print(f"  {url} (have {zp.stat().st_size if zp.is_file() else 0} bytes)", flush=True)
        subprocess.run(["curl", "-L", "--fail", "-sS", "-C", "-", "--speed-limit", "100000", "--speed-time", "30",
                        "-o", str(zp), url], check=False)
    if zp.stat().st_size != src.zip_bytes:
        raise SystemExit(f"{zp}: {zp.stat().st_size} bytes, expected {src.zip_bytes}")
    out = raw / "extracted"
    if not (out / ".done").is_file():
        shutil.rmtree(out, ignore_errors=True)
        subprocess.run(["unzip", "-q", "-o", str(zp), "-d", str(out)], check=True)
        (out / ".done").touch()
    _write_provenance(name, downloaded=time.strftime("%Y-%m-%d"), files={zp.name: sha256_file(zp)})
    print(f"{name}: {zp.name} ({zp.stat().st_size / 2**20:.0f} MB) extracted to {out}", flush=True)


# -- nxkmer-tts-450: 60 GB at 48 kHz, so each shard is resampled to 16 kHz as soon as it lands


def _sha256sums(raw: Path, src: Source) -> dict[str, str]:
    from huggingface_hub import hf_hub_download

    p = hf_hub_download(src.repo, "SHA256SUMS", repo_type="dataset", revision=src.revision, local_dir=raw)
    sums = {}
    for line in Path(p).read_text().splitlines():
        if line.strip():
            digest, path = line.split(maxsplit=1)
            sums[path.lstrip("*").strip()] = digest
    return sums


def resample_flac(raw_bytes: bytes) -> tuple[bytes, dict]:
    """Audio bytes (any rate) -> 16 kHz mono 16-bit FLAC bytes, plus what the source was."""
    import numpy as np
    import soundfile as sf
    import soxr

    audio, sr = sf.read(io.BytesIO(raw_bytes), dtype="float32", always_2d=True)
    info = {"src_sr": int(sr), "src_channels": int(audio.shape[1]), "src_frames": int(audio.shape[0]),
            "src_peak": float(np.abs(audio).max()) if audio.size else 0.0}
    x = audio.mean(axis=1)
    if sr != SAMPLE_RATE:
        x = soxr.resample(x, sr, SAMPLE_RATE, quality="VHQ")
    x = np.clip(x, -1.0, 32767 / 32768)
    buf = io.BytesIO()
    sf.write(buf, x, SAMPLE_RATE, format="FLAC", subtype="PCM_16")
    return buf.getvalue(), info


def _resample_rows(items: list[bytes]) -> list[tuple[bytes, dict]]:
    return [resample_flac(b) for b in items]


def convert_shard_16k(src_path: Path, dst_path: Path, *, workers: int = 6) -> dict:
    """One parquet shard with an ``audio`` {bytes, path} column -> the same shard at 16 kHz.

    Every other column is kept; ``src_sr``/``src_channels``/``src_frames``/``src_peak`` are added
    (the audit uses them) and ``duration`` is the 16 kHz duration."""
    from concurrent.futures import ProcessPoolExecutor

    import pyarrow as pa
    import pyarrow.parquet as pq

    table = pq.read_table(src_path)
    audio = table.column("audio").to_pylist()
    blobs = [a["bytes"] for a in audio]
    chunks = [blobs[i:i + 16] for i in range(0, len(blobs), 16)]
    with ProcessPoolExecutor(workers) as ex:
        results = [r for part in ex.map(_resample_rows, chunks) for r in part]
    new_audio = [{"bytes": b, "path": a.get("path")} for (b, _), a in zip(results, audio)]
    cols = {c: table.column(c) for c in table.column_names if c != "audio"}
    out = pa.table({"audio": pa.array(new_audio, type=table.schema.field("audio").type), **cols})
    for key in ("src_sr", "src_channels", "src_frames"):
        out = out.append_column(key, pa.array([r[1][key] for r in results], pa.int64()))
    out = out.append_column("src_peak", pa.array([r[1]["src_peak"] for r in results], pa.float32()))
    out = out.append_column("duration", pa.array(
        [r[1]["src_frames"] / r[1]["src_sr"] for r in results], pa.float64()))
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst_path.with_name(dst_path.name + ".tmp")
    pq.write_table(out, tmp, row_group_size=64)
    tmp.replace(dst_path)
    return {"rows": out.num_rows, "seconds": float(sum(r[1]["src_frames"] / r[1]["src_sr"] for r in results)),
            "src_rates": sorted({r[1]["src_sr"] for r in results})}


def _download_per_shard_16k(name: str, *, workers: int) -> None:
    from concurrent.futures import ThreadPoolExecutor

    from huggingface_hub import hf_hub_download

    src = SOURCES[name]
    raw, out = root(name) / "raw", root(name) / "raw16k"
    raw.mkdir(parents=True, exist_ok=True)
    sums = _sha256sums(raw, src)
    files = _hub_files(src)
    for rel, size, sha in files:      # the small files (card, CSVs, stats) are kept as published
        if not rel.endswith(".parquet") and not (raw / rel).is_file():
            hf_hub_download(src.repo, rel, repo_type="dataset", revision=src.revision, local_dir=raw)
    shards = sorted(rel for rel, _, _ in files if rel.endswith(".parquet"))
    lfs = {rel: sha for rel, _, sha in files}
    log_path = root(name) / "raw16k.jsonl"
    done = set()
    if log_path.is_file():
        done = {json.loads(line)["shard"] for line in log_path.read_text().splitlines() if line.strip()}
    todo = [s for s in shards if s not in done]
    print(f"{name}: {len(shards)} shards, {len(done)} done, {len(todo)} to go", flush=True)

    def fetch(rel: str) -> Path:
        return Path(hf_hub_download(src.repo, rel, repo_type="dataset", revision=src.revision, local_dir=raw))

    t0 = time.time()
    # downloads run two ahead of the conversion, so the 48 kHz peak on disk stays ~1 GB
    with ThreadPoolExecutor(2) as pool:
        futures = {rel: pool.submit(fetch, rel) for rel in todo[:2]}
        for i, rel in enumerate(todo):
            if i + 2 < len(todo):
                futures[todo[i + 2]] = pool.submit(fetch, todo[i + 2])
            path = futures.pop(rel).result()
            digest = sha256_file(path)
            want = sums.get(rel) or lfs.get(rel)
            if digest != want:
                raise SystemExit(f"{rel}: sha256 {digest} != {want}")
            stats = convert_shard_16k(path, out / rel, workers=workers)
            path.unlink()
            with open(log_path, "a") as f:
                f.write(json.dumps({"shard": rel, "sha256": digest, **stats}) + "\n")
            el = time.time() - t0
            print(f"  [{i + 1}/{len(todo)}] {rel}: {stats['rows']} rows, {stats['seconds'] / 3600:.2f} h, "
                  f"rates {stats['src_rates']}; {el / 60:.0f} min elapsed, "
                  f"ETA {el / (i + 1) * (len(todo) - i - 1) / 60:.0f} min", flush=True)
    shutil.rmtree(raw / ".cache", ignore_errors=True)
    _write_provenance(name, downloaded=time.strftime("%Y-%m-%d"),
                      files={rel: sums.get(rel) or lfs.get(rel) for rel in shards},
                      raw16k="48 kHz parquet shards resampled to 16 kHz mono FLAC (soxr VHQ) one by one; "
                             "the originals were sha256-checked against SHA256SUMS and deleted")
