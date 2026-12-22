#!/bin/sh
set -eu
root=$(CDPATH='' cd "$(dirname "$0")" && pwd)
mkdir -p "$root/../../../target"
build=$(mktemp -d "$root/../../../target/tmnf-smoke.XXXXXXXX")
trap 'rm -rf "$build"' EXIT
export TMPDIR="$build"

# Build only the source-only CPU library. No game assets or captures required.
revision=eb6be045970e1f490aa02b92b2b39c560782503a
archive=${1:-"$build/source.tar.gz"}
if [ "$#" -eq 0 ]; then
    curl -fsSL "https://codeload.github.com/adonis-singh/TMNF-C/tar.gz/$revision" -o "$archive"
fi
digest=c047a87aec80d1481e717f2384db597b561a7d0181c717dfd15c2856505dc9ce
printf '%s  %s\n' "$digest" "$archive" | sha256sum -c -
tar -xzf "$archive" -C "$build"
src="$build/TMNF-C-$revision"
cmake -S "$src" -B "$build/native" -DCMAKE_BUILD_TYPE=Release -DTMNF_CUDA=OFF
cmake --build "$build/native" --target tmnf_physics --parallel 4
cc -std=c11 -Wall -Wextra -ffp-contract=off -I"$src/src" -c "$root/gravity.c" -o "$build/gravity.o"
rustc --edition 2024 --test "$root/gravity.rs" -o "$build/gravity" \
    -C link-arg="$build/gravity.o" -C link-arg="$build/native/libtmnf_physics.a" -C link-arg=-lm
"$build/gravity"
