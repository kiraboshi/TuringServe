#!/usr/bin/env bash
# Fetch the newer dense baselines (Gemma 4 E2B/E4B Q4_K_M). Network/disk only;
# do not run GPU benchmarking. Multi-GB hashing is deferred while GPU_BENCH.lock
# exists; rerun this script later to verify missing hashes.
set -euo pipefail
if [[ "${ALLOW_NEWER_DOWNLOADS:-0}" != 1 ]]; then
  echo "PAUSED: Qwen4-only overnight focus (user 13:45 UTC). Newer-model downloads are stopped. Set ALLOW_NEWER_DOWNLOADS=1 only if kirakira re-opens this lane." >&2
  exit 2
fi
MODELS=/home/kirakira/Documents/Codex/2026-12-27/can-y/outputs/TuringServe/models
LOCK=/home/kirakira/Documents/deepseek-harness/default-workspace/fleet/GPU_BENCH.lock
hash_file() { sha256sum "$1" | awk '{print $1}'; }
fetch() { # dir file url size sha
  local dir=$1 file=$2 url=$3 size=$4 sha=$5
  mkdir -p "$MODELS/$dir"
  local dst="$MODELS/$dir/$file" part="$MODELS/$dir/$file.part"
  if [[ -f "$dst" ]]; then
    if [[ "$(stat -c %s "$dst")" != "$size" ]]; then
      echo "SIZE MISMATCH existing $file" >&2; return 1
    fi
    if [[ -e "$LOCK" || "${DEFER_HASH:-0}" == 1 ]]; then
      echo "PRESENT $dir/$file size=$size (hash pending)"; return 0
    fi
    local got; got=$(hash_file "$dst")
    [[ "$got" == "$sha" ]] || { echo "SHA MISMATCH $file: got $got expected $sha" >&2; return 1; }
    echo "SKIP verified $file"; return 0
  fi
  echo "GET $file ($size bytes)"
  curl -fL --retry 5 --retry-delay 5 -C - -o "$part" "$url"
  [[ "$(stat -c %s "$part")" == "$size" ]] || { echo "SIZE MISMATCH $file" >&2; return 1; }
  if [[ -e "$LOCK" || "${DEFER_HASH:-0}" == 1 ]]; then
    mv "$part" "$dst"
    echo "DOWNLOADED $dir/$file size=$size (hash deferred: window active)"
  else
    local got; got=$(hash_file "$part")
    [[ "$got" == "$sha" ]] || { echo "SHA MISMATCH $file: got $got expected $sha" >&2; return 1; }
    mv "$part" "$dst"
    echo "VERIFIED $dir/$file size=$size sha256=$sha"
  fi
}
fetch Gemma-4-E2B-it gemma-4-E2B-it-Q4_K_M.gguf \
  https://huggingface.co/unsloth/gemma-4-E2B-it-GGUF/resolve/main/gemma-4-E2B-it-Q4_K_M.gguf \
  3106738272 740185b21d22ceb83a11c3aa62ad5842ef32c70f6096d756bbee85a1e4ec34b8
fetch Gemma-4-E4B-it gemma-4-E4B-it-Q4_K_M.gguf \
  https://huggingface.co/unsloth/gemma-4-E4B-it-GGUF/resolve/main/gemma-4-E4B-it-Q4_K_M.gguf \
  4977171584 85a896a047553e842f25297ee5b031d64ff30147d9c4af17b1e4b394cd1fab87
