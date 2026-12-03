#!/usr/bin/env bash
# Builds probe/oracle, the ARM program that loads libTGGAndroid.so under qemu-arm. It
# links against stand-ins for Android's libc and libdl (probe/stubs), so no Android
# files are needed to build it. CLANG and LLD may name the tools; else Nix provides them.
set -euo pipefail
cd -- "$(dirname -- "$0")"
clang="${CLANG:-$(nix build --no-link --print-out-paths nixpkgs#llvmPackages.clang-unwrapped)/bin/clang}"
lld="${LLD:-$(nix build --no-link --print-out-paths nixpkgs#lld)/bin/ld.lld}"
out="${OUT:-probe}"
target=(-target armv7a-linux-androideabi24)
cflags=("${target[@]}" -ffreestanding -Wall -Wextra -Werror)
tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT
for lib in libc libdl; do
    "$clang" "${target[@]}" -fPIC -ffreestanding -w -c "probe/stubs/$lib.c" -o "$tmp/$lib.o"
    "$lld" -shared --version-script probe/stubs/version.map -soname "$lib.so" \
        -o "$tmp/$lib.so" "$tmp/$lib.o"
done
"$clang" "${target[@]}" -c probe/start.S -o "$tmp/start.o"
for src in oracle search native_seat; do
    "$clang" "${cflags[@]}" -c "probe/$src.c" -o "$tmp/$src.o"
done
mkdir -p "$out"
"$lld" -pie -dynamic-linker /system/bin/linker -e _start -o "$out/oracle" \
    "$tmp/start.o" "$tmp/oracle.o" "$tmp/search.o" "$tmp/native_seat.o" -L"$tmp" -ldl -lc
