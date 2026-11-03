#!/usr/bin/env bash
# Setup for a cloud session that runs experiments: the sandbox, Python dependencies and the data.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
command -v bwrap >/dev/null || { apt-get update -qq && apt-get install -y -qq bubblewrap; }
python3 -m pip install -q numpy onnxruntime tokenizers pytest
scripts/fetch_data.sh
