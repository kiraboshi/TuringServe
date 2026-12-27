#!/usr/bin/env bash
set -euo pipefail
root=$(cd -- "$(dirname -- "$0")/.." && pwd)
backend=${TURINGSERVE_BACKEND:-}
if [[ -z $backend ]]; then
    backend=cpu
    if [[ -x $root/build-cuda/bin/turing-serve ]] && nvidia-smi -L >/dev/null 2>&1; then
        backend=cuda
    fi
fi
case "$backend" in
    cpu) layers=0 ;;
    cuda) layers=999 ;;
    *) echo 'TURINGSERVE_BACKEND must be cpu or cuda.' >&2; exit 2 ;;
esac
exe="$root/build-$backend/bin/turing-serve"
[[ -x $exe ]] || { echo "Run scripts/build.sh $backend first." >&2; exit 1; }
model=${TURINGSERVE_MODEL:-}
if [[ $# -gt 0 && $1 != -* ]]; then
    model=$1
    shift
fi
if [[ -z $model && -f $root/model.local.txt ]]; then
    model=$(<"$root/model.local.txt")
    model=${model%$'\r'}
fi
[[ -f $model ]] || { echo 'Pass a GGUF path or set TURINGSERVE_MODEL.' >&2; exit 1; }
name=${model##*/}
ui=()
if [[ -f $root/webui/index.html ]]; then ui=(--path "$root/webui"); fi
exec "$exe" -m "$model" --host 127.0.0.1 --port 1235 --alias "${name%.*}" \
    -c 4096 -ngl "$layers" -fa on --jinja --reasoning off --metrics "${ui[@]}" "$@"
