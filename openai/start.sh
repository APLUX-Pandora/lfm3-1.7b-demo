#!/bin/sh
# Starts the OpenAI-compatible server and the Web page:
#   sh openai/start.sh --model-file models/targets/pnpu/LFM3-1.7B-Q4_K_M.pnpu [--no-web] [--host H] [--port P] [--max-tokens N] [--max-concurrency N] [--context-length N|auto] [--kv-cache-type auto|q8_0|f16] [--load-threads N] [--no-async-init] [--api-key-file F] [--tls-cert C --tls-key K]
set -eu
DEMO_REPO=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
LFM3_PYTHON=${LFM3_PYTHON:-$DEMO_REPO/.venv/bin/python}
RUN_DIR=${LFM3_RUN_DIR:-$DEMO_REPO/run}
if [ ! -x "$LFM3_PYTHON" ]; then
  echo "Create the Demo environment first (see README: Install)." >&2
  exit 1
fi
cd "$DEMO_REPO"
exec "$LFM3_PYTHON" "$DEMO_REPO/openai/serve.py" --store-dir "$RUN_DIR" "$@"
