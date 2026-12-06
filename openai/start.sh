#!/bin/sh
# Starts the OpenAI-compatible server and the Web page:
#   sh openai/start.sh [--no-web] [--host H] [--port P] [--max-tokens N] [--max-concurrency N] [--async-init] [--api-key-file F] [--tls-cert C --tls-key K]
set -eu
DEMO_REPO=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
LFM3_PYTHON=${LFM3_PYTHON:-$DEMO_REPO/.venv/bin/python}
MODEL_DIR=${LFM3_MODEL_DIR:-$DEMO_REPO/models}
RUN_DIR=${LFM3_RUN_DIR:-$DEMO_REPO/run}
if [ ! -x "$LFM3_PYTHON" ]; then
  echo "Create the Demo environment first (see README: Install)." >&2
  exit 1
fi
cd "$DEMO_REPO"
exec "$LFM3_PYTHON" "$DEMO_REPO/openai/serve.py" --models "$MODEL_DIR" --store-dir "$RUN_DIR" "$@"
