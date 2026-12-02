#!/usr/bin/env bash
# Download, check, clean and normalise the extra Khmer corpora, then build their manifests and the
# review report (scripts/09_prepare_extra.py; docs/TRAINING.md "Extra Khmer corpora").
#
#   bash training/prepare_extra.sh                       # all six datasets, every step
#   bash training/prepare_extra.sh slr42 iany-khmer-voice
#   STEPS="clean verify" bash training/prepare_extra.sh km-speech-corpus
#   SKIP_MANIFESTS=1 bash training/prepare_extra.sh slr42   # per-dataset steps only
#
# verify decodes every clip with karna-large, so it runs with an inference interpreter that has
# onnxruntime (INFER_PY, e.g. in local.env; the training venv has none) on DEVICE (default cuda).
# Outputs: EXTRA_DATA_DIR/<name>/{raw,audit,v1}/, data/extra/ (manifests, extra_report.md).

set -euo pipefail
[[ "${1:-}" == -h || "${1:-}" == --help ]] && { sed -n '2,/^$/{s/^# \{0,1\}//;p}' "$0"; exit 0; }
cd "$(dirname "${BASH_SOURCE[0]}")"
. scripts/env.sh
INFER_PY="${INFER_PY:-$PY}"
STEPS="${STEPS:-download audit clean verify}"
DEVICE="${DEVICE:-cuda}"
names=("$@")
[[ ${#names[@]} -eq 0 ]] && names=(km-speech-corpus slr42 iany-khmer-voice khmer-grkpp-speech khm-asr-open nxkmer-tts-450)

for d in "${names[@]}"; do
  for s in $STEPS; do
    py="$PY"; extra=()
    if [[ "$s" == verify ]]; then
      # one karna-large session on the GPU at a time: two of them ran out of the 12 GB
      flock "${TMPDIR:-/tmp}/karna-verify.lock" "$INFER_PY" scripts/09_prepare_extra.py --dataset "$d" --step verify \
        --device "$DEVICE"
      continue
    fi
    "$py" scripts/09_prepare_extra.py --dataset "$d" --step "$s" --workers "${WORKERS:-6}" "${extra[@]}"
  done
done
if [[ -z "${SKIP_MANIFESTS:-}" ]]; then
  "$PY" scripts/09_prepare_extra.py --dataset all --step manifests
  "$PY" scripts/09_prepare_extra.py --step report
fi
