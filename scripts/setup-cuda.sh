#!/usr/bin/env bash
# Minimal, user-local CUDA 12.8 Update 1 for GCC 14 on Debian 13 x86-64.
set -euo pipefail
[[ $(uname -sm) == 'Linux x86_64' ]] || { echo 'Requires Linux x86-64.' >&2; exit 1; }
prefix=${1:?Usage: scripts/setup-cuda.sh /new/path/to/cuda}
[[ ! -e $prefix && ! -L $prefix ]] || { echo "Already exists: $prefix" >&2; exit 1; }
mkdir -p -- "$(dirname -- "$prefix")"
stage=$(mktemp -d -- "$prefix.tmp.XXXXXXXX")
trap 'rm -rf -- "$stage"' EXIT
mkdir "$stage/toolkit"
while read -r component version digest; do
    url="https://developer.download.nvidia.com/compute/cuda/redist/$component/linux-x86_64/$component-linux-x86_64-$version-archive.tar.xz"
    curl --fail --location --retry 3 "$url" -o "$stage/package.tar.xz"
    (cd "$stage" && echo "$digest  package.tar.xz" | sha256sum -c -)
    tar -xJf "$stage/package.tar.xz" --strip-components=1 -C "$stage/toolkit"
done <<'PACKAGES'
cuda_nvcc 12.8.93 9961b3484b6b71314063709a4f9529654f96782ad39e72bf1e00f070db8210d3
cuda_cccl 12.8.90 0740e9e01e4f15e17c5ab8d68bba4f8ec0eb6b84edccba4ac45112d2d2174e4b
cuda_cudart 12.8.90 8d566b5fe745c46842dc16945cf36686227536decd2302c372be86da37faca68
libcublas 12.8.4.1 21718957c2cf000bacd69d36c95708a2319199e39e056f8b4f0f68e3b9f323bb
cuda_nvml_dev 12.8.90 d68109dcbf59691909c05b01213e5c3d19b4b27f7e7c18e42c6adc0a7f4f6f31
cuda_nvtx 12.8.90 7755524026d30e2c211d793392166517e379724d19eb9e8e352693f7d5fa0c95
PACKAGES

# glibc 2.41 declares these four functions noexcept. Only adjust the fresh
# private copy of CUDA 12.8, never system headers or another installation.
if (($(getconf GNU_LIBC_VERSION | cut -d. -f2) >= 41)); then
    sed -Ei '/^extern .* (sinpi|cospi)f?\((double|float) x\);$/s/;$/ noexcept;/' \
        "$stage/toolkit/include/crt/math_functions.h"
fi
ln -s lib "$stage/toolkit/lib64"
mv -T -- "$stage/toolkit" "$prefix"
"$prefix/bin/nvcc" --version
printf 'export CUDA_HOME=%q\n' "$(realpath -- "$prefix")"
