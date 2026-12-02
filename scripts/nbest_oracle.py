"""How much a second-pass rescorer could gain: the n-best oracle of CTC beam search + LM.

For each dev set of scripts/realworld_eval.py (cached log-probabilities, as scripts/tune_lm.py),
this runs the released beam search (the model's tuned settings and its karna-lm) and reports

    greedy      CER / WER of the per-frame argmax
    beam        the beam's best hypothesis (what Karna outputs with the LM)
    oracle@B    the best hypothesis in the final beam of size B, picked with the reference: the
                floor for any rescorer (an attention decoder, a bigger LM) that re-ranks the beam
    in_beam@B   share of utterances whose reference is in the beam exactly

    python scripts/nbest_oracle.py --model karna-large --beams 8 16 32
    python scripts/nbest_oracle.py --model karna-base --no-lm      # plain CTC n-best

Writes training/runs/eval/realworld/oracle-<model>[-nolm].json.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import realworld_eval as rw  # noqa: E402

import karna  # noqa: E402
from karna.inference.beam import beam_search_nbest  # noqa: E402
from karna.text import clean_khmer, normalize_text  # noqa: E402

_W: dict = {}


def levenshtein(a, b) -> int:
    """Edit distance of two sequences (bit-parallel, Myers / Hyyrö); words are mapped to symbols."""
    if not a:
        return len(b)
    if not b:
        return len(a)
    peq: dict = {}
    for i, ch in enumerate(a):
        peq[ch] = peq.get(ch, 0) | (1 << i)
    m = len(a)
    mask, high = (1 << m) - 1, 1 << (m - 1)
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


def errors(ref: str, hyp: str, lang: str) -> tuple[int, int]:
    """(errors, reference length): characters without spaces for Khmer, words for English."""
    if lang == "en":
        r, h = ref.split(), hyp.split()
        return levenshtein(r, h), len(r)
    r, h = ref.replace(" ", ""), hyp.replace(" ", "")
    return levenshtein(r, h), len(r)


def _decode(job):
    logp, opts = job
    rec = _W["rec"]
    opts = dict(opts)
    if "insertion_bonus_latin" in opts:
        latin = opts.pop("insertion_bonus_latin")
        opts["insertion_bonus"] = np.where(rec._khmer_cols, float(opts.get("insertion_bonus", 0.0)), latin)
    out = beam_search_nbest(logp, rec.lm if _W["use_lm"] else None, rec._lm_symbols if _W["use_lm"] else None, **opts)
    return [rec.vocab.decode([rec.alphabet_ids[c - 1] for c in cols]) for cols, *_ in out]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="karna-large")
    ap.add_argument("--sets", nargs="*", default=list(rw.DEV))
    ap.add_argument("--beams", type=int, nargs="*", default=[8, 16, 32])
    ap.add_argument("--no-lm", action="store_true", help="plain CTC beam search (no LM, no insertion bonus)")
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args()

    asr = karna.load_model(args.model, device="cpu")
    rec = asr.recognizer
    use_lm = not args.no_lm and rec.lm is not None
    base_opts = dict(rec.beam_options) if use_lm else {"lm_weight": 0.0, "insertion_bonus": 0.0}
    _W.update(rec=rec, use_lm=use_lm)

    def post(text: str, lang: str) -> str:
        return rec.vocab.filter(normalize_text(clean_khmer(text), lang))

    results = {"model": args.model, "lm": bool(use_lm), "beam_options": {k: v for k, v in base_opts.items()
                                                                      if k != "beam"}, "sets": {}}
    ctx = mp.get_context("fork")
    with ctx.Pool(args.workers) as pool:
        for name in args.sets:
            cache = rw.CACHE / "logp" / f"{args.model}-auto-{name.replace('@', '__')}.npz"
            if not cache.exists():
                print(f"{name}: no cached log-probabilities ({cache}); run scripts/tune_lm.py first", flush=True)
                continue
            with np.load(cache, allow_pickle=False) as z:
                off = z["offsets"]
                flat = z["logp"].astype(np.float32)
                logps = [flat[off[i]:off[i + 1]] for i in range(len(off) - 1)]
                greedy = json.loads(str(z["greedy"]))
            _, refs, langs = rw.get_set(name)
            refs = [rec.vocab.filter(normalize_text(r, lang)) for r, lang in zip(refs, langs)]
            n_ref = sum(errors(r, r, lang)[1] for r, lang in zip(refs, langs))
            g = sum(errors(r, post(h, lang), lang)[0] for r, h, lang in zip(refs, greedy, langs))
            row = {"clips": len(refs), "metric": "wer" if langs[0] == "en" else "cer", "greedy": g / n_ref}
            for beam in args.beams:
                t0 = time.perf_counter()
                nbests = pool.map(_decode, [(lp, {**base_opts, "beam": beam}) for lp in logps], chunksize=4)
                best = oracle = in_beam = 0
                for r, lang, hyps in zip(refs, langs, nbests):
                    errs = [errors(r, post(h, lang), lang)[0] for h in hyps]
                    best += errs[0]
                    oracle += min(errs)
                    in_beam += min(errs) == 0
                row[f"beam@{beam}"] = best / n_ref
                row[f"oracle@{beam}"] = oracle / n_ref
                row[f"in_beam@{beam}"] = in_beam / len(refs)
                row[f"seconds@{beam}"] = round(time.perf_counter() - t0, 1)
            results["sets"][name] = row
            print(f"{name:24s} " + "  ".join(f"{k} {v:.4f}" if isinstance(v, float) else f"{k} {v}"
                                             for k, v in row.items() if not k.startswith("seconds")), flush=True)
    out = rw.OUT / f"oracle-{args.model}{'-nolm' if args.no_lm else ''}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
