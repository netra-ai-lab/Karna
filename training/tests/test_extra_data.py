"""The extra Khmer corpora: target normalisation rules, audio helpers, and the integrity of the
manifests in data/extra/ (those tests skip until scripts/09_prepare_extra.py --step manifests ran)."""

import io
import json
import random
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from karna.text import CharVocab
from karna_train import EXTRA_DIR, PROJECT_ROOT
from karna_train.extra_clean import encode_clip, levenshtein, pcm_sha1, speech_bounds
from karna_train.khnorm import normalize_target, text_key

V = CharVocab.default()
EXTRA = PROJECT_ROOT / "data" / "extra"


def n(text, **kw):
    return normalize_target(text, V, **kw)


# --------------------------------------------------------------------------- khnorm rules


@pytest.mark.parametrize("raw, want", [
    ("កេា", "កោ"),                      # e + aa typed as two vowels
    ("ហេី", "ហើ"),                      # e + ii
    ("ទឹកសុី", "ទឹកស៊ី"),                # legacy u for triisap
    ("ញុាំ", "ញ៉ាំ"),                      # legacy u for muusikatoan
    ("មុឺន", "ម៉ឺន"),
    ("ឣម្ចាស់", "អម្ចាស់"),               # deprecated independent vowel
    ("កាា", "កា"),                       # doubled sign
])
def test_lossless_khmer_repairs(raw, want):
    t = n(raw)
    assert t.text == want and not t.drop


def test_punctuation_and_marks_removed_like_the_vocabulary_filter():
    assert n("ផ្សេងៗនៅ។").text == "ផ្សេងនៅ"
    assert n("លោក (Robert Hooke) បាន​ដេញ").text == "លោក robert hooke បានដេញ"   # brackets, ZWSP, capitals


def test_digits_become_khmer_digits():
    t = n("ឆ្នាំ 2020")
    assert t.text == "ឆ្នាំ ២០២០" and "digits" in t.tags and "arabic_digits" in t.tags


def test_word_segmented_spaces_joined_only_between_khmer():
    assert n("ស្ពាន កំពង់ ចម្លង", join_khmer=True).text == "ស្ពានកំពង់ចម្លង"
    assert n("ក្រុមហ៊ុន virgin group របស់", join_khmer=True).text == "ក្រុមហ៊ុន virgin group របស់"
    assert n("ស្ពាន កំពង់").text == "ស្ពាន កំពង់"


@pytest.mark.parametrize("raw, reason", [
    ("តម្លៃ ៥០%", "spoken_symbol"),
    ("[noise] សួស្តី", "tag"),
    ("hello world", "no_khmer"),
    ("ក្ ា", "loose_coeng"),
    ("បន្ថែុម", "vowel_run"),
    ("", "empty"),
])
def test_unusable_rows_are_dropped_not_guessed(raw, reason):
    t = n(raw)
    assert reason in t.drop and t.text == ""


def test_normalisation_is_idempotent_and_inside_the_vocabulary():
    rng = random.Random(0)
    samples = ["ស្ពាន កំពង់ ចម្លង អ្នកលឿង នៅ ព្រៃវែង", "ផ្សេងៗនៅ ឆ្នាំ 2020។", "លោក (Robert Hooke) បាន​ដេញ​ថ្លៃ",
               "ទឹកសុីអ៉ីវ", "don't stop", "កូវីដ-១៩ \"covid\""]
    for s in samples:
        for join in (False, True):
            once = n(s, join_khmer=join)
            if once.drop:
                continue
            assert n(once.text, join_khmer=join).text == once.text
            ids, unk = V.encode(once.text)
            assert unk == 0 and V.decode(ids) == once.text
    assert rng  # deterministic


def test_text_key_ignores_spacing_punctuation_and_spelling_variants():
    assert text_key("ស្ពាន កំពង់ ចម្លង") == text_key("ស្ពានកំពង់ចម្លង។")
    assert text_key("សុី 2020") == text_key("ស៊ី២០២០")


# --------------------------------------------------------------------------- audio helpers


def test_levenshtein_matches_dynamic_programming():
    def dp(a, b):
        prev = list(range(len(b) + 1))
        for i, x in enumerate(a, 1):
            cur = [i] + [0] * len(b)
            for j, y in enumerate(b, 1):
                cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y))
            prev = cur
        return prev[-1]

    rng = random.Random(1)
    alphabet = "កខគabc ាិ"
    for _ in range(500):
        a = "".join(rng.choice(alphabet) for _ in range(rng.randint(0, 70)))
        b = "".join(rng.choice(alphabet) for _ in range(rng.randint(0, 70)))
        assert levenshtein(a, b) == dp(a, b)


def _wav(x, sr=16000):
    buf = io.BytesIO()
    sf.write(buf, x, sr, format="WAV", subtype="PCM_16")
    return buf.getvalue()


def test_edge_silence_trimmed_to_0_3_s_and_hash_stable_across_encodings():
    rng = np.random.default_rng(0)
    speech = (0.1 * rng.standard_normal(16000 * 2)).astype(np.float32)
    x = np.concatenate([np.zeros(16000 * 2, np.float32), speech, np.zeros(16000, np.float32)])
    flac, secs, err = encode_clip(_wav(x))
    assert err is None and abs(secs - 2.6) < 0.05
    y, sr = sf.read(io.BytesIO(flac), dtype="float32")
    assert sr == 16000
    first, last, _ = speech_bounds(y)
    assert abs(first * 320 / 16000 - 0.3) < 0.03
    # the same PCM in WAV and FLAC hashes the same
    q = np.round(speech * 32768).clip(-32768, 32767) / 32768
    buf = io.BytesIO()
    sf.write(buf, q, 16000, format="FLAC", subtype="PCM_16")
    a, _ = sf.read(io.BytesIO(_wav(q)), dtype="float32")
    b, _ = sf.read(io.BytesIO(buf.getvalue()), dtype="float32")
    assert pcm_sha1(a) == pcm_sha1(b)


# --------------------------------------------------------------------------- manifests

needs_manifests = pytest.mark.skipif(not (EXTRA / "manifests.json").is_file(),
                                     reason="run scripts/09_prepare_extra.py --step manifests first")


def _rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in open(path, encoding="utf-8")]


@needs_manifests
def test_no_training_row_overlaps_an_eval_set():
    import pyarrow.parquet as pq

    index = pq.read_table(EXTRA / "eval_index.parquet").to_pylist()
    eval_sha = {x["sha1"] for x in index if x["set"] != "fleurs_km_train"}
    eval_text = {x["text_key"] for x in index if x["set"] != "fleurs_km_train" and len(x["text_key"]) >= 15}
    held = {}
    for p in EXTRA.glob("*.jsonl"):
        if not p.name.endswith("_train.jsonl"):
            for r in _rows(p):
                held[r["id"]] = p.stem
                k = text_key(r["text"])
                if len(k) >= 15:
                    eval_text.add(k)
    audit_sha = {}
    for p in EXTRA.glob("*_train.jsonl"):
        name = p.name[: -len("_train.jsonl")]
        a = EXTRA_DIR / name / "audit" / "rows.parquet"
        audit_sha.update({f"{name}:{r['id']}": r["sha1"] for r in pq.read_table(a, columns=["id", "sha1"]).to_pylist()})
    for p in EXTRA.glob("*_train.jsonl"):
        for r in _rows(p):
            assert r["id"] not in held, (p.name, r["id"], held.get(r["id"]))
            assert audit_sha[r["id"]] not in eval_sha, (p.name, r["id"])
            k = text_key(r["text"])
            assert len(k) < 15 or k not in eval_text, (p.name, r["id"], r["text"])


@needs_manifests
def test_training_rows_are_usable():
    import pyarrow.parquet as pq

    from karna_train.data import ctc_usable

    rng = random.Random(0)
    for p in EXTRA.glob("*_train.jsonl"):
        rows = _rows(p)
        assert rows, p.name
        for r in rows:
            ids, unk = V.encode(r["text"])
            assert unk == 0 and ids, (p.name, r["id"])
            assert 1.0 <= r["duration"] <= 25.0
        for r in rng.sample(rows, min(20, len(rows))):       # decode a sample from the shards
            a = pq.read_table(EXTRA_DIR / r["shard"], columns=["audio", "transcript"]).slice(r["row"], 1).to_pylist()[0]
            x, sr = sf.read(io.BytesIO(a["audio"]["bytes"]), dtype="float32")
            assert sr == 16000 and x.ndim == 1 and a["transcript"] == r["text"]
            assert abs(len(x) / sr - r["duration"]) < 0.01
            assert ctc_usable(len(x), len(V.encode(r["text"])[0]))
