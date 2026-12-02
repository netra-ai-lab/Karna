"""Hold-outs, de-duplication and the training manifests of the extra Khmer corpora.

Runs once over all six datasets after ``clean`` and ``verify`` (scripts/09_prepare_extra.py
--step manifests). Writes to ``training/data/extra/``:

    <name>_train.jsonl    {shard, row, text, lang, duration, speaker, source_id}; shard is relative
                          to EXTRA_DATA_DIR
    <name>_units.json     {shard: [rows]}, the training-unit index (as data/ddd_units.json)
    <set>.jsonl           the new held-out dev / test sets (same rows)
    eval_index.parquet    every eval clip: set, key, source_id, sha1 of the 16 kHz PCM, text key, duration
    manifests.json        what went where, and why (every count in the report)

Held out (never trained on):
    realworld_eval's own samples: slr42_dev + slr42_test (800 clips) and kmcorpus + kmcorpus_dev
        (1,000 clips), matched by clip name; realworld_eval keeps reading them from khmer-asr-corpus
    iany_dev / iany_test: 6 / 8 speakers reading 24 of the 86 prompts (unseen speakers, phones and
        laptops, and unseen sentences: all 78 speakers read the same prompts, so a speaker split
        alone made every prompt an eval sentence and removed every training row). The held-out
        speakers' other readings are dropped (holdout_cross); everyone else's readings of the 24
        prompts go by the eval-text rule.
    kmcorpus_vid_dev / kmcorpus_vid_test: whole videos (realworld's kmcorpus samples touch 154 of
        the 161 videos, so those clips have seen speakers once kmcorpus is trained on)
    slr42_spk_test: 2 of the 16 speakers
    nxkmer_dev / nxkmer_test, khmasr_test: the published validation / test splits

A training row is dropped when its audio (PCM sha1) or its sentence (text key, 15+ characters) is
in any eval set, and when it repeats a clip already kept from another dataset or from DDD /
FLEURS train (same PCM, or same sentence within 0.1 s).
"""

from __future__ import annotations

import csv
import hashlib
import importlib.util
import json
from collections import Counter, defaultdict
from pathlib import Path

from . import ASR_ROOT, PROJECT_ROOT
from .extra_clean import decode_16k, pcm_sha1
from .extra_data import root
from .khnorm import text_key

OUT = PROJECT_ROOT / "data" / "extra"
REPO = PROJECT_ROOT.parent
#: the order datasets are kept in when the same clip is in two of them: the original publications
#: first, the repackaged khm-asr-open last
IANY_PROMPTS = 24  # of the 86 prompts every iany speaker reads
PRIORITY = ("km-speech-corpus", "slr42", "iany-khmer-voice", "khmer-grkpp-speech", "nxkmer-tts-450", "khm-asr-open")
MIN_TEXT_KEY = 15
DUR_TOL = 0.1


def _h(s: str) -> str:
    return hashlib.sha1(s.encode()).hexdigest()


def _realworld():
    spec = importlib.util.spec_from_file_location("realworld_eval", REPO / "scripts" / "realworld_eval.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def realworld_samples() -> dict[str, list[dict]]:
    """The exact rows scripts/realworld_eval.py reads for slr42 and kmcorpus (its own sampling code)."""
    rw = _realworld()
    out = {}
    rows = rw._rows("test_slr42.jsonl")
    for name in ("slr42_dev", "slr42_test"):
        half = [r for r in rows if (int(hashlib.sha1(f"{r['row_index']}".encode()).hexdigest(), 16) % 2 == 0)
                == (name == "slr42_dev")]
        out[name] = rw._sample(half, rw.SIZES["slr42"], name)
    rows = rw._rows("test_kmcorpus.jsonl")
    test = rw._sample(rows, rw.SIZES["kmcorpus"], "kmcorpus")
    used = {(r["shard_path"], r["row_index"]) for r in test}
    out["kmcorpus"] = test
    out["kmcorpus_dev"] = rw._sample([r for r in rows if (r["shard_path"], r["row_index"]) not in used], 400,
                                     "kmcorpus_dev")
    out["cv_km"] = rw._rows("test_cv26_km.jsonl")
    return out


# --------------------------------------------------------------------------- eval index


def _index_parquet_rows(set_name: str, rows: list[tuple[str, int, str]]) -> list[dict]:
    """(shard relative to ASR_ROOT, row, text) -> index records, decoding the audio once per shard."""
    import pyarrow.parquet as pq

    by_shard = defaultdict(list)
    for shard, row, text in rows:
        by_shard[shard].append((row, text))
    out = []
    for shard, items in by_shard.items():
        col = pq.read_table(ASR_ROOT / shard, columns=["audio"]).column("audio")
        for row, text in items:
            a = col[row].as_py()
            x, _, _ = decode_16k(a["bytes"])
            out.append({"set": set_name, "key": f"{shard}:{row}", "source_id": Path(a.get("path") or "").name,
                        "sha1": pcm_sha1(x), "text_key": text_key(text), "duration": len(x) / 16000})
    return out


def build_eval_index(path: Path = OUT / "eval_index.parquet") -> list[dict]:
    """Every clip of the existing eval sets, plus FLEURS-km train (an existing training set, for the
    cross-corpus duplicate check). Cached; delete the file to rebuild."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    if path.is_file():
        return pq.read_table(path).to_pylist()
    recs: list[dict] = []
    data = PROJECT_ROOT / "data"
    for set_name, manifest in (("fleurs_km_dev", "fleurs_km_dev.jsonl"), ("fleurs_km_test", "fleurs_km_test.jsonl"),
                               ("ddd_dev", "ddd_dev.jsonl"), ("ddd_test", "ddd_test.jsonl")):
        rows = [json.loads(line) for line in open(data / manifest, encoding="utf-8")]
        recs += _index_parquet_rows(set_name, [(r["shard"], int(r["row"]), r["text"]) for r in rows])
        print(f"  eval index: {set_name} {len(rows)}", flush=True)
    for set_name, rows in realworld_samples().items():
        recs += _index_parquet_rows(set_name, [(r["shard_path"], int(r["row_index"]), r["transcript"]) for r in rows])
        print(f"  eval index: {set_name} {len(rows)}", flush=True)
    units = json.load(open(data / "fleurs_km_units.json"))
    import pyarrow.parquet as pq2

    fl = []
    for shard, idx in units.items():
        texts = pq2.read_table(ASR_ROOT / shard, columns=["transcript"]).column("transcript").to_pylist() \
            if "transcript" in pq2.read_schema(ASR_ROOT / shard).names else \
            pq2.read_table(ASR_ROOT / shard, columns=["transcription"]).column("transcription").to_pylist()
        fl += [(shard, i, texts[i]) for i in idx]
    recs += _index_parquet_rows("fleurs_km_train", fl)
    print(f"  eval index: fleurs_km_train {len(fl)}", flush=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(recs), path)
    return recs


def ddd_train_keys() -> dict[str, list[float]]:
    """{text key: [durations]} of DDD train (train.tsv), for the cross-corpus duplicate check."""
    csv.field_size_limit(1 << 24)
    out: dict[str, list[float]] = defaultdict(list)
    with open(ASR_ROOT / "data/dataset/train.tsv", newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            k = text_key(r["transcript"])
            if len(k) >= MIN_TEXT_KEY:
                out[k].append(float(r["duration"] or 0))
    return out


# --------------------------------------------------------------------------- hold-outs


def _by_hash(items, salt: str) -> list:
    return sorted(items, key=lambda x: _h(f"{salt}:{x}"))


def _blocks(rows: list[dict], salt: str, size: int, sets: tuple[tuple[str, int], ...],
            skip: set[str] = frozenset()) -> dict[str, str]:
    """Hold out contiguous blocks of ``size`` rows in source order, chosen by hash: for corpora without
    speaker labels whose neighbouring clips come from one recording, so a random clip split would put
    the same speaker and session on both sides. ``sets``: (set name, number of blocks), in order."""
    order = [r for r in rows if r["id"] not in skip]
    blocks = [order[i:i + size] for i in range(0, len(order), size)]
    chosen = _by_hash(range(len(blocks)), salt)
    out, k = {}, 0
    for set_name, n in sets:
        for b in chosen[k:k + n]:
            out.update({r["id"]: set_name for r in blocks[b]})
        k += n
    return out


def assign_holdouts(name: str, rows: list[dict], rw_names: dict[str, set[str]]) -> dict[str, str]:
    """{row id: held-out set} for one dataset (rows without an entry are training candidates)."""
    out: dict[str, str] = {}
    if name == "slr42":
        for r in rows:
            for s in ("slr42_dev", "slr42_test"):
                if Path(r["source_id"]).name in rw_names[s]:
                    out[r["id"]] = f"realworld:{s}"
        # 16 speakers: 2 unseen for test, 2 for dev (never the one reading 30 % of the corpus)
        sizes = Counter(r["speaker"] for r in rows)
        spk = _by_hash(sorted(sizes), "slr42_spk")
        test = set(spk[:2])
        dev = set([x for x in spk[2:] if x != sizes.most_common(1)[0][0]][:2])
        for r in rows:
            if r["id"] in out:
                continue
            if r["speaker"] in test:
                out[r["id"]] = "slr42_spk_test"
            elif r["speaker"] in dev:
                out[r["id"]] = "slr42_spk_dev"
    elif name == "km-speech-corpus":
        for r in rows:
            for s in ("kmcorpus", "kmcorpus_dev"):
                if Path(r["source_id"]).name in rw_names[s]:
                    out[r["id"]] = f"realworld:{s}"
        video = lambda r: Path(r["source_id"]).stem.rsplit("-", 1)[0]  # noqa: E731
        sizes = Counter(video(r) for r in rows if not r["drop"])
        biggest = sizes.most_common(1)[0][0] if sizes else None
        n_test = n_dev = 0
        test_v, dev_v = set(), set()
        for v in _by_hash(sorted(sizes), "kmcorpus_vid"):
            if v == biggest:
                continue
            if n_test < 600:
                test_v.add(v)
                n_test += sizes[v]
            elif n_dev < 400:
                dev_v.add(v)
                n_dev += sizes[v]
        for r in rows:
            if r["id"] in out:
                continue
            if video(r) in test_v:
                out[r["id"]] = "kmcorpus_vid_test"
            elif video(r) in dev_v:
                out[r["id"]] = "kmcorpus_vid_dev"
    elif name == "iany-khmer-voice":
        spk = _by_hash(sorted({r["speaker"] for r in rows if r["speaker"]}), "iany")
        dev, test = set(spk[:6]), set(spk[6:14])
        prompts = set(_by_hash(sorted({text_key(r["raw_text"]) for r in rows}), "iany_prompt")[:IANY_PROMPTS])
        for r in rows:
            if r["speaker"] not in dev | test:
                continue
            if text_key(r["raw_text"]) not in prompts:
                out[r["id"]] = "excluded:holdout_cross"
            else:
                out[r["id"]] = "iany_dev" if r["speaker"] in dev else "iany_test"
    elif name == "nxkmer-tts-450":
        for r in rows:
            if r["split"] in ("validation", "test"):
                out[r["id"]] = "nxkmer_dev" if r["split"] == "validation" else "nxkmer_test"
    elif name == "khm-asr-open":
        for r in rows:
            if r["split"] == "test":
                out[r["id"]] = "khmasr_test"
        # no validation split and no speakers: 16 blocks of 50 train clips (about 1 h)
        train = [r for r in rows if r["split"] != "test"]
        out.update(_blocks(train, "khmasr_dev", 50, (("khmasr_dev", 16),)))
    elif name == "khmer-grkpp-speech":
        # 533 forced-aligned clips of about 30 s, one split, no speakers: blocks of 20 in source order
        usable = [r for r in rows if not r["drop"]]
        n = max(1, round(0.1 * len(usable) / 20))
        out.update(_blocks(usable, "grkpp", 20, (("grkpp_test", n), ("grkpp_dev", n))))
    return out


# --------------------------------------------------------------------------- manifests


def _load(name: str) -> list[dict]:
    """The rows of one dataset with what audit, clean and verify said about them."""
    import pyarrow.parquet as pq

    r = root(name)
    audit = {a["id"]: a for a in pq.read_table(r / "audit/rows.parquet",
                                                columns=["id", "sha1", "duration"]).to_pylist()}
    rows = pq.read_table(r / "v1/rows.parquet").to_pylist()
    ver = {}
    if (r / "v1/verify.parquet").is_file():
        ver = {v["id"]: v for v in pq.read_table(r / "v1/verify.parquet",
                                                  columns=["id", "cer", "flags", "hyp", "target"]).to_pylist()}
    for row in rows:
        a = audit.get(row["id"], {})
        row["sha1"] = a.get("sha1")
        row["orig_duration"] = a.get("duration")
        v = ver.get(row["id"])
        row["cer"] = v["cer"] if v else None
        if not row["drop"] and v is None:
            row["drop"] = ["not_verified"]
        elif v and not row["drop"]:
            bad = (["misaligned"] if misaligned(v["target"], v["hyp"]) else []) + \
                  [f for f in v["flags"] if f == "suspect"]
            if bad:
                row["drop"] = bad
    return rows


#: Exclusion rule (2026-11-29, user: start training without a separate review; the recommendation
#: shown to them): a clip is dropped only when its text and audio clearly don't match -- karna-large
#: outputs nothing, or text under a third / over three times the target's length -- or when an odd
#: speaking rate meets CER > 0.3 (``suspect``). A plain CER cut-off (0.6) removed 27 % of
#: km-speech-corpus and 18 % of khm-asr-open, mostly short spontaneous clips with correct
#: references that the model simply gets wrong: the data the next model most needs. ``high_cer``
#: stays in verify.parquet as information.
def misaligned(target: str, hyp: str) -> bool:
    t, h = len((target or "").replace(" ", "")), len((hyp or "").replace(" ", ""))
    return h == 0 or not (1 / 3 <= (h + 1) / (t + 1) <= 3)


def build(names: list[str] | None = None) -> dict:
    names = [n for n in PRIORITY if names is None or n in names]
    missing = [n for n in names if not (root(n) / "v1/rows.parquet").is_file()]
    if missing:
        raise SystemExit(f"not cleaned yet: {', '.join(missing)}")
    OUT.mkdir(parents=True, exist_ok=True)
    print("eval index ...", flush=True)
    index = build_eval_index()
    rw = realworld_samples()
    rw_names = {s: {Path(x["source_id"]).name for x in index if x["set"] == s} for s in rw}

    data = {n: _load(n) for n in names}
    hold = {n: assign_holdouts(n, data[n], rw_names) for n in names}

    # every eval clip: the existing sets plus the new held-out rows of every dataset
    eval_sha = defaultdict(set)
    eval_text = defaultdict(set)
    for x in index:
        if x["set"] == "fleurs_km_train":
            continue
        eval_sha[x["sha1"]].add(x["set"])
        if len(x["text_key"]) >= MIN_TEXT_KEY:
            eval_text[x["text_key"]].add(x["set"])
    for n in names:
        for r in data[n]:
            s = hold[n].get(r["id"])
            if s and not s.startswith("excluded:"):
                if r["sha1"]:
                    eval_sha[r["sha1"]].add(s)
                k = text_key(r["raw_text"])
                if len(k) >= MIN_TEXT_KEY:
                    eval_text[k].add(s)

    # existing training clips, for the duplicate check
    seen_sha = {x["sha1"]: "fleurs_km_train" for x in index if x["set"] == "fleurs_km_train"}
    seen_text: dict[str, list[tuple[float, str]]] = defaultdict(list)
    for x in index:
        if x["set"] == "fleurs_km_train" and len(x["text_key"]) >= MIN_TEXT_KEY:
            seen_text[x["text_key"]].append((x["duration"], "fleurs_km_train", None))
    print("DDD train keys ...", flush=True)
    for k, durs in ddd_train_keys().items():
        seen_text[k] += [(d, "ddd_train", None) for d in durs]

    overlap: dict[str, Counter] = {n: Counter() for n in names}
    summary: dict[str, dict] = {}
    held_rows: dict[str, list[tuple[str, dict]]] = defaultdict(list)
    for n in names:
        fate = Counter()
        train = []
        for r in data[n]:
            s = hold[n].get(r["id"])
            if r["drop"]:
                fate[f"dropped:{r['drop'][0]}"] += 1
                continue
            if s and s.startswith("excluded:"):
                fate[f"dropped:{s.split(':', 1)[1]}"] += 1
                continue
            if s:
                fate[f"held_out:{s}"] += 1
                if not s.startswith("realworld:"):
                    held_rows[s].append((n, r))
                continue
            k = text_key(r["raw_text"])
            hit = eval_sha.get(r["sha1"]) or (eval_text.get(k) if len(k) >= MIN_TEXT_KEY else None)
            if hit:
                kind = "eval_audio" if r["sha1"] in eval_sha else "eval_text"
                fate[f"removed:{kind}"] += 1
                for e in hit:
                    overlap[n][f"{kind}:{e}"] += 1
                continue
            dup = seen_sha.get(r["sha1"])
            if not dup and len(k) >= MIN_TEXT_KEY:
                # a copy has the same sentence and length; two known, different speakers reading the
                # same prompt (iany: 78 speakers, 86 prompts) are not copies of each other
                dup = next((src for d, src, spk in seen_text.get(k, [])
                            if abs(d - (r["orig_duration"] or 0)) <= DUR_TOL
                            and not (spk and r["speaker"] and spk != r["speaker"])), None)
            if dup:
                fate["removed:duplicate"] += 1
                overlap[n][f"duplicate:{dup}"] += 1
                continue
            if r["sha1"]:
                seen_sha[r["sha1"]] = n
            if len(k) >= MIN_TEXT_KEY:
                seen_text[k].append((r["orig_duration"] or 0, n, r["speaker"]))
            train.append(r)
        _write_manifest(OUT / f"{n}_train.jsonl", n, train)
        units = defaultdict(list)
        for r in train:
            units[f"{n}/v1/{r['shard']}"].append(int(r["row"]))
        (OUT / f"{n}_units.json").write_text(json.dumps(units) + "\n")
        summary[n] = {"rows": len(data[n]), "train_rows": len(train),
                      "train_hours": round(sum(r["duration"] for r in train) / 3600, 3),
                      "train_speakers": len({r["speaker"] for r in train if r["speaker"]}) or None,
                      "fate": dict(fate.most_common()), "overlap": dict(overlap[n].most_common())}
        print(f"  {n}: {len(train)} train rows, {summary[n]['train_hours']} h", flush=True)

    held = {}
    for s, pairs in sorted(held_rows.items()):
        name, rows = pairs[0][0], [r for _, r in pairs]
        _write_manifest(OUT / f"{s}.jsonl", name, rows)
        held[s] = {"dataset": name, "rows": len(rows), "hours": round(sum(r["duration"] for r in rows) / 3600, 3),
                   "speakers": len({r["speaker"] for r in rows if r["speaker"]}) or None}
    result = {"datasets": summary, "held_out": held,
              "rules": {"min_text_key": MIN_TEXT_KEY, "duplicate_duration_tolerance_s": DUR_TOL,
                        "priority": list(PRIORITY)}}
    (OUT / "manifests.json").write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    return result


def _write_manifest(path: Path, name: str, rows: list[dict]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps({"shard": f"{name}/v1/{r['shard']}", "row": int(r["row"]), "text": r["target"],
                                "lang": "km", "duration": round(r["duration"], 3), "speaker": r["speaker"],
                                "source_id": r["source_id"], "id": f"{name}:{r['id']}"}, ensure_ascii=False) + "\n")
