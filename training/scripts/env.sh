# Sourced by the shell scripts (from training/): local paths, interpreter, import path.
if [ -f local.env ]; then set -a; . ./local.env; set +a; fi
# the repo's .venv if there is one, else whatever python is first on PATH
if [ -z "${PY:-}" ]; then
    if [ -x ../.venv/bin/python ]; then PY=$(cd .. && pwd)/.venv/bin/python; else PY=python3; fi
fi
export PY
export PYTHONPATH="$PWD:$(cd .. && pwd)${PYTHONPATH:+:$PYTHONPATH}"   # karna_train (here) and karna (repo root)
# fewer glibc malloc arenas: the 6 DataLoader workers each hold 1.2-2.1 GB that rises and falls with the shard they read
export MALLOC_ARENA_MAX=${MALLOC_ARENA_MAX:-2}
# pyarrow allocates through its own jemalloc pool by default, which keeps freed pages; use malloc instead
export ARROW_DEFAULT_MEMORY_POOL=${ARROW_DEFAULT_MEMORY_POOL:-system}
