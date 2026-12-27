#!/usr/bin/env bash
# Fetch + SHA256-verify the three dense 3.8-4B Q4_K_M baselines (network/disk only).
# Do not run during a GPU benchmark window; coordinate with codex first.
set -euo pipefail
MODELS=/home/kirakira/Documents/Codex/2026-12-27/can-y/outputs/TuringServe/models
fetch() { # dir file url size sha
  local dir=$1 file=$2 url=$3 size=$4 sha=$5
  mkdir -p "$MODELS/$dir"
  local dst="$MODELS/$dir/$file" part="$MODELS/$dir/$file.part"
  if [[ -f "$dst" ]] && [[ "$(stat -c %s "$dst")" == "$size" ]] && [[ "$(sha256sum "$dst" | awk '{print $1}')" == "$sha" ]]; then
    echo "SKIP verified $file"; return 0
  fi
  echo "GET $file ($size bytes)"
  curl -fL --retry 5 --retry-delay 5 -C - -o "$part" "$url"
  [[ "$(stat -c %s "$part")" == "$size" ]] || { echo "SIZE MISMATCH $file" >&2; return 1; }
  local got; got=$(sha256sum "$part" | awk '{print $1}')
  [[ "$got" == "$sha" ]] || { echo "SHA MISMATCH $file: got $got expected $sha" >&2; return 1; }
  mv "$part" "$dst"
  echo "VERIFIED $dir/$file size=$size sha256=$sha"
}
fetch Gemma-3-4B-it gemma-3-4b-it-Q4_K_M.gguf \
  https://huggingface.co/unsloth/gemma-3-4b-it-GGUF/resolve/main/gemma-3-4b-it-Q4_K_M.gguf \
  2489894016 04a43a22e8d2003deda5acc262f68ec1005fa76c735a9962a8c77042a74a7d19
fetch Qwen3-4B-Instruct-2507 Qwen3-4B-Instruct-2507-Q4_K_M.gguf \
  https://huggingface.co/unsloth/Qwen3-4B-Instruct-2507-GGUF/resolve/main/Qwen3-4B-Instruct-2507-Q4_K_M.gguf \
  2497281120 3605803b982cb64aead44f6c1b2ae36e3acdb41d8e46c8a94c6533bc4c67e597
fetch Phi-4-mini-instruct Phi-4-mini-instruct-Q4_K_M.gguf \
  https://huggingface.co/unsloth/Phi-4-mini-instruct-GGUF/resolve/main/Phi-4-mini-instruct-Q4_K_M.gguf \
  2491874272 88c00229914083cd112853aab84ed51b87bdf6b9ce42f532d8c85c7c63b1730a
