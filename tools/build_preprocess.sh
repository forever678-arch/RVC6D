#!/usr/bin/env bash
set -euo pipefail
script_dir=$(cd -- "$(dirname -- "$0")" && pwd)
target="$script_dir/crop_center_u16.so"
artifact=$(mktemp "$script_dir/.crop_center_u16.XXXXXX.so")
trap 'rm -f -- "$artifact"' EXIT
"${CXX:-g++}" -std=c++17 -O3 -ffp-contract=off -fopenmp -fPIC -shared "$script_dir/crop_center_u16.cpp" -o "$artifact"
chmod 755 "$artifact"
mv -f -- "$artifact" "$target"
