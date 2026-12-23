#!/usr/bin/env bash
# Download the embedding model and the LoCoMo dataset into data/ (gitignored). Idempotent.
# `fetch_data.sh locomo` takes the dataset alone, which is all scripts/viewer.py needs.
# Hashes are pinned so an upstream change fails loudly instead of silently moving benchmark numbers.
#
# all-MiniLM-L6-v2: https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2 (Apache-2.0)
# LoCoMo: https://github.com/snap-research/locomo (CC BY-NC 4.0, non-commercial); cite Maharana et al., ACL 2024

set -euo pipefail

DATA="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/data"
MINILM="https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/resolve/main"
LOCOMO="https://raw.githubusercontent.com/snap-research/locomo/main/data/locomo10.json"

fetch() { # fetch <url> <dest> <sha256>
    local url="$1" dest="$2" sha="$3" tmp
    if [[ -s "$dest" ]]; then
        echo "present: $dest"
    else
        mkdir -p "$(dirname "$dest")"
        tmp="$(mktemp "$dest.XXXXXX")"
        echo "downloading: $url"
        curl -fsSL --retry 3 --retry-delay 2 -o "$tmp" "$url" || { rm -f "$tmp"; return 1; }
        mv "$tmp" "$dest"
    fi
    echo "$sha  $dest" | sha256sum --check --quiet
}

if [[ "${1:-}" != locomo ]]; then
    fetch "$MINILM/onnx/model.onnx" "$DATA/all-minilm-l6-v2/model.onnx" 6fd5d72fe4589f189f8ebc006442dbb529bb7ce38f8082112682524616046452
    fetch "$MINILM/vocab.txt" "$DATA/all-minilm-l6-v2/vocab.txt" 07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3
fi
fetch "$LOCOMO" "$DATA/locomo/locomo10.json" 79fa87e90f04081343b8c8debecb80a9a6842b76a7aa537dc9fdf651ea698ff4
