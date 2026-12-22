#!/bin/sh
set -eu
root=$(CDPATH='' cd "$(dirname "$0")" && pwd)
mkdir -p "$root/../../../target"
build=$(mktemp -d "$root/../../../target/tmnf-smoke.XXXXXXXX")
trap 'rm -rf "$build"' EXIT
export TMPDIR="$build"

mode=--gravity
name=gravity
assets="$root/../../../local/a01"
if [ "${1:-}" = --a01 ] || [ "${1:-}" = --scene ] || [ "${1:-}" = --live ] || [ "${1:-}" = --transfer ]; then
    mode=$1
    shift
    name=a01
    files="game-mask.bin A01.tmnftrack A01.tmnfroute A01.tmnfvehicle"
    if [ "$mode" != --live ]; then
        files="$files ghost-0.txt ghost-1.txt ghost-2.txt ghost-3.txt"
    fi
    for file in $files; do
        if [ ! -s "$assets/$file" ]; then
            echo "Missing local/a01/$file. See README.md for A01 preparation." >&2
            exit 1
        fi
    done
fi
revision=eb6be045970e1f490aa02b92b2b39c560782503a
archive=${1:-"$build/source.tar.gz"}
if [ "$#" -eq 0 ]; then
    curl -fsSL "https://codeload.github.com/adonis-singh/TMNF-C/tar.gz/$revision" -o "$archive"
fi
digest=c047a87aec80d1481e717f2384db597b561a7d0181c717dfd15c2856505dc9ce
printf '%s  %s\n' "$digest" "$archive" | sha256sum -c -
tar -xzf "$archive" -C "$build"
src="$build/TMNF-C-$revision"
set -- -DCMAKE_BUILD_TYPE=Release -DTMNF_CUDA=OFF
if [ "$name" = a01 ]; then
    set -- "$@" -DTMNF_GAME_MASK="$assets/game-mask.bin"
fi
cmake -S "$src" -B "$build/native" "$@"
if [ "$mode" = --transfer ]; then
    export DOTNET_CLI_HOME="$build"
    export TMNF_BUILD_TRACK_CACHE="$src/third_party/build_track_cache"
    dotnet build -c Release "$src/tools/build_track/GbxDump" \
        --source https://nuget.gbx.tools/v3/index.json --source https://api.nuget.org/v3/index.json
    maps=$(awk '$1 != "a01" { print toupper($1) }' "$root/campaign.txt")
    for map in $maps; do
        python3 "$root/extract.py" "$map"
    done
    python3 "$root/transfer.py" "$src"
    cmake --build "$build/native" --target export_viewer_scene --parallel 4
    for map in $maps; do
        python3 "$root/scene.py" "$build/native/export_viewer_scene" "$map"
    done
fi
if [ "$mode" = --scene ]; then
    cmake --build "$build/native" --target export_viewer_scene --parallel 4
    python3 "$root/scene.py" "$build/native/export_viewer_scene"
    exit
fi
cmake --build "$build/native" --target tmnf_physics --parallel 4
if [ "$mode" = --live ] || [ "$mode" = --transfer ]; then
    python3 "$root/campaign.py" > "$build/campaign.inc"
    cc -I"$build" -std=c11 -Wall -Wextra -ffp-contract=off -DAPEX_LIVE -I"$src/src" \
        "$root/a01.c" "$build/native/libtmnf_physics.a" -lm -o "$assets/a01-live"
    if [ "$mode" = --transfer ]; then
        python3 "$root/check_transfer.py"
    fi
    exit
fi
cc -std=c11 -Wall -Wextra -ffp-contract=off -I"$src/src" -c "$root/$name.c" -o "$build/test.o"
rustc --edition 2024 --test "$root/$name.rs" -o "$build/test" \
    -C link-arg="$build/test.o" -C link-arg="$build/native/libtmnf_physics.a" -C link-arg=-lm
cd "$root/../../.."
"$build/test" --nocapture
if [ "$name" = a01 ]; then
    cp "$build/test" "$assets/a01-test"
fi
