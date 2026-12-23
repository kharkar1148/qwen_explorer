#!/bin/sh
set -eu

# Run an explicit command (for example qwen-download-model) as-is.
if [ "$#" -gt 0 ]; then
  exec "$@"
fi

exec qwen-explorer \
  --mode "${QWEN_MODE:-base}" \
  --host 0.0.0.0 \
  --port "${QWEN_PORT:-8000}"
