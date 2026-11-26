#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
PYTHON=${PYTHON:-python}

# Hydra reads defaults from generate_captions.yaml. Additional arguments are
# Hydra overrides, for example: run.smoke_test=true paths.out=./smoke-data
exec "$PYTHON" "$SCRIPT_DIR/generate_captions.py" "$@"
