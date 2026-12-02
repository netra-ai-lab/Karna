"""Merge the grouped test-set sweeps (training/runs/eval/chunked/test-<name>-g*.json) into one table.

    python scripts/test_table.py            # markdown on stdout
"""
import glob, json, sys
from pathlib import Path

D = Path(__file__).resolve().parents[1] / "training/runs/eval/chunked"
NAMES = {"karna-base-1.3.0": "1.3.0", "a200k": "new"}
MODES = ["full", "160ms", "320ms", "640ms", "1280ms"]


def load(name):
    out = {}
    for f in sorted(glob.glob(str(D / f"test-{name}-g*.json"))):
        for mode, sets in json.load(open(f))["results"].items():
            for s, r in sets.items():
                out.setdefault(s, {})[mode] = r
    return out


def main():
    data = {n: load(n) for n in NAMES}
    sets = sorted(set().union(*[set(d) for d in data.values()]))
    print("| test set | metric | model | " + " | ".join(MODES) + " |\n|---|---|---|" + "---|" * len(MODES))
    for s in sets:
        for n, label in NAMES.items():
            r = data[n].get(s)
            if not r:
                continue
            m = "wer" if "wer" in next(iter(r.values())) else "cer"
            row = " | ".join(f"{r[k][m]:.3f}" if k in r else "-" for k in MODES)
            print(f"| {s} | {m.upper()} | {label} | {row} |")


main()
