"""Download, check, clean and normalise the extra Khmer corpora (karna_train/extra_data.py).

    .venv/bin/python scripts/09_prepare_extra.py --dataset NAME --step STEP
    .venv/bin/python scripts/09_prepare_extra.py --dataset all --step download

Steps, each re-runnable on its own:
    download   the published files at the pinned revision, size- and sha256-checked
               (nxkmer-tts-450: shard by shard to 16 kHz, see extra_data.py)
    audit      read-only measurements of every row -> <root>/audit/ (extra_clean.py)
    clean      khnorm targets + audio rules -> <root>/v1/ shards, rows.parquet, clean.json
    verify     karna-large greedy CER of every kept clip -> <root>/v1/verify.parquet (needs
               onnxruntime: run with an inference venv, e.g. venvs/karna-gpu)
    manifests  all datasets at once: hold-outs, de-duplication against every eval set and across
               corpora, training manifests -> data/extra/ (extra_manifests.py)
    report     everything above in one page to review -> data/extra/extra_report.md

    .venv/bin/python scripts/09_prepare_extra.py --reference
               the conventions of DDD and FLEURS-km train -> data/extra/reference.json
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from karna_train import PROJECT_ROOT, extra_clean, extra_data, extra_manifests, extra_report  # noqa: E402

STEPS = {"download": extra_data.download, "audit": extra_clean.audit, "clean": extra_clean.clean, "verify": extra_clean.verify}
OUT = PROJECT_ROOT / "data" / "extra"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", help=f"one of {', '.join(extra_data.SOURCES)}, or all")
    ap.add_argument("--step", choices=[*STEPS, "manifests", "report"])
    ap.add_argument("--reference", action="store_true", help="measure DDD / FLEURS-km train conventions")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--device", default="cuda", help="verify: cuda or cpu")
    args = ap.parse_args()
    if args.reference:
        import json

        print(json.dumps(extra_clean.reference(OUT / "reference.json"), indent=2, ensure_ascii=False))
        return
    if not (args.dataset and args.step):
        ap.error("--dataset and --step are required")
    names = list(extra_data.SOURCES) if args.dataset == "all" else args.dataset.split(",")
    if args.step == "report":
        print(extra_report.build())
        return
    if args.step == "manifests":
        import json

        print(json.dumps(extra_manifests.build(names), indent=1, ensure_ascii=False))
        return
    for name in names:
        if name not in extra_data.SOURCES:
            raise SystemExit(f"unknown dataset {name!r}")
        print(f"== {name}: {args.step}", flush=True)
        kw = {"device": args.device} if args.step == "verify" else {}
        STEPS[args.step](name, workers=args.workers, **kw)


if __name__ == "__main__":
    main()
