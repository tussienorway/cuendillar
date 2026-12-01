#!/usr/bin/env bash
# Cuendillar standalone launcher (zero external Python dependencies: system python3 + C99 SSE2 libcuendillar.so)
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export PYTHONPATH="$ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
export CUENDILLAR_LEXICON="${CUENDILLAR_LEXICON:-$ROOT/data/cuendillar_lex_no_en.bin}"
export CUENDILLAR_DATA_DIR="${CUENDILLAR_DATA_DIR:-$HOME/.cuendillar}"

if [[ "${1:-}" == "mcp" ]]; then
  shift
  exec python3 -m cuendillar.mcp_server "$@"
fi
exec python3 -m cuendillar.cli "$@"
