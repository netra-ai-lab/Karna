"""Does native streaming hold up over a long, continuous stream? (docs/research/karna-base-next.md)

One ``ChunkStreamer`` is fed an hour of speech with no endpointer and no reset: utterances from
``realworld_eval.make_stream`` (0.3-2 s gaps) back to back, 100 ms pushes. Measured:

- cost per chunk, by window of the stream (mean / p99 / max seconds, against the chunk's duration):
  flat if the state stays bounded, rising if it grows
- state held between chunks (key/value caches, MB), process RSS and CUDA memory, once per audio minute
- accuracy by window: every CTC frame goes to the utterance whose span it falls in (boundaries at the
  middle of each gap), CER of the joined utterances per window against the references

``--left`` bounds the attention context in frames (``none``: all of it, the state grows without
limit; use ``--minutes`` to keep that run short). ``--gain-step F`` multiplies the second half of the
audio by F, to see what the running normalisation does when the level changes mid-stream.

    python scripts/eval_longstream.py --ckpt training/runs/base_stream/stream_a/best.pt \\
        --stream fleurs_km@clean --n 330 --chunk 32 --left 128 --tag long-a200k-clean

Results: training/runs/eval/chunked/<tag>.json.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "training"), str(ROOT), str(ROOT / "scripts")]

import eval_chunked as ec  # noqa: E402
import realworld_eval as rw  # noqa: E402
from karna.inference.bias import language_bias  # noqa: E402
from karna.text import CharVocab, clean_khmer  # noqa: E402

RATE, HOP = ec.RATE, ec.HOP


def rss_mb() -> float:
    with open("/proc/self/statm") as f:
        return int(f.read().split()[1]) * 4096 / 1e6


def state_mb(eng) -> float:
    n = sum(t.numel() * t.element_size() for kv in eng.kv if kv is not None for t in kv)
    n += eng.pos_cache.numel() * eng.pos_cache.element_size()
    n += eng.normed.nbytes + sum(a.nbytes for a in eng.raw)
    return n / 1e6


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--stream", default="fleurs_km@clean")
    ap.add_argument("--n", type=int, default=330, help="utterances (about 10 s each)")
    ap.add_argument("--chunk", type=int, default=32, help="chunk in 20 ms frames")
    ap.add_argument("--left", default="128", help="left context in frames, or 'none'")
    ap.add_argument("--minutes", type=float, default=None, help="use only the first M minutes")
    ap.add_argument("--gain-step", type=float, default=None, help="multiply the second half by this")
    ap.add_argument("--norm-tau", type=float, default=None,
                    help="seconds of the decaying window for the input statistics (default: all samples so far)")
    ap.add_argument("--window-min", type=float, default=5.0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--push-ms", type=int, default=100)
    ap.add_argument("--tag", required=True)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    left = None if args.left == "none" else int(args.left)

    audio, refs, spans, lang = rw.make_stream(args.stream, args.n)
    if args.minutes:
        cut = int(args.minutes * 60 * RATE)
        k = sum(1 for _, e in spans if e <= cut)
        audio, refs, spans = audio[:cut], refs[:k], spans[:k]
    if args.gain_step:
        audio = audio.copy()
        audio[len(audio) // 2:] *= args.gain_step
    vocab = CharVocab.default()
    model = ec.load_model(args.ckpt, args.device)
    eng = ec.TimedStreamer(model, args.chunk, left, device=args.device, bias=language_bias(vocab.pieces, "auto"),
                          norm_tau_s=args.norm_tau)
    push = args.push_ms * RATE // 1000
    dur = len(audio) / RATE
    print(f"{args.stream}: {dur / 60:.1f} min, {len(refs)} utterances, chunk {args.chunk * 20} ms, "
          f"left {'all' if left is None else left * 20} ms, device {args.device}", flush=True)

    samples, next_min, peak_cuda = [], 60, 0.0
    if args.device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    t_start = time.perf_counter()
    for i in range(0, len(audio), push):
        eng.push(audio[i:i + push])
        if (i + push) / RATE >= next_min:
            row = {"audio_min": next_min / 60, "rss_mb": rss_mb(), "state_mb": state_mb(eng),
                   "wall_s": time.perf_counter() - t_start}
            if args.device == "cuda":
                row["cuda_mb"] = torch.cuda.max_memory_allocated() / 1e6
            samples.append(row)
            next_min += 60
            if len(samples) % 10 == 0:
                print(f"  {row['audio_min']:.0f} min: rss {row['rss_mb']:.0f} MB, state {row['state_mb']:.1f} MB, "
                      f"wall {row['wall_s']:.0f} s", flush=True)
    eng.finish()
    wall = time.perf_counter() - t_start

    # accuracy by window: frames -> utterances by the middle of each gap
    bounds = [0] + [int((spans[k - 1][1] + spans[k][0]) / 2 // HOP) for k in range(1, len(spans))] + [len(eng.ids)]
    hyps = [clean_khmer(vocab.greedy(eng.ids[bounds[k]:bounds[k + 1]])) for k in range(len(spans))]
    win = args.window_min * 60 * RATE
    windows = []
    for w in range(int(np.ceil(len(audio) / win))):
        idx = [k for k, (s, _) in enumerate(spans) if w * win <= s < (w + 1) * win]
        steps = [st["secs"] for st in eng.steps if w * win <= st["first"] * HOP < (w + 1) * win]
        if not idx or not steps:
            continue
        r = rw.score([refs[k] for k in idx], [hyps[k] for k in idx], [lang] * len(idx))
        windows.append({"from_min": w * args.window_min, "utterances": len(idx),
                        "cer": r["cer"], "wer": r.get("wer"),
                        "chunk_s_mean": float(np.mean(steps)), "chunk_s_p99": float(np.percentile(steps, 99)),
                        "chunk_s_max": float(np.max(steps))})
    total = rw.score(refs, hyps, [lang] * len(refs))
    secs = np.array([st["secs"] for st in eng.steps])
    res = {"args": vars(args), "audio_min": dur / 60, "utterances": len(refs), "overall": total,
           "chunk_ms": args.chunk * 20, "chunk_s_mean": float(secs.mean()), "chunk_s_p99": float(np.percentile(secs, 99)),
           "chunk_s_max": float(secs.max()), "compute_per_audio_s": float(secs.sum() / dur),
           "late_chunks": int((secs > args.chunk * 0.02).sum()), "wall_s": wall,
           "windows": windows, "samples": samples}
    ec.OUT.mkdir(parents=True, exist_ok=True)
    (ec.OUT / f"{args.tag}.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
    print(f"overall CER {total['cer']:.4f}" + (f" WER {total['wer']:.4f}" if "wer" in total else "")
          + f"; chunk {res['chunk_s_mean'] * 1000:.1f} ms mean, {res['chunk_s_p99'] * 1000:.1f} ms p99, "
          f"{res['chunk_s_max'] * 1000:.1f} ms max (budget {args.chunk * 20} ms), {res['late_chunks']} late; "
          f"compute {res['compute_per_audio_s']:.3f} s per audio s", flush=True)
    for w in windows:
        print(f"  from {w['from_min']:4.0f} min: CER {w['cer']:.4f}  chunk mean {w['chunk_s_mean'] * 1000:5.1f} ms "
              f"p99 {w['chunk_s_p99'] * 1000:5.1f} ms", flush=True)
    if samples:
        a, b = samples[0], samples[-1]
        print(f"memory at {a['audio_min']:.0f} -> {b['audio_min']:.0f} min: rss {a['rss_mb']:.0f} -> {b['rss_mb']:.0f} MB, "
              f"state {a['state_mb']:.1f} -> {b['state_mb']:.1f} MB", flush=True)


if __name__ == "__main__":
    main()
