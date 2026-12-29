#!/usr/bin/env bash
# Offline build from the official, pinned Vulkan-Headers source archive.
set -euo pipefail
umask 077
if [[ $# != 2 ]]; then
    printf '%s\n' 'Usage: bash build.sh VULKAN_HEADERS_TGZ NEW_RELEASE_DIRECTORY' >&2
    exit 2
fi
src=$(cd "$(dirname "$0")" && pwd -P)
headers=$(realpath -e "$1")
out=$2
[[ -f "$headers" && ! -e "$out" && ! -L "$out" ]]
sha=8876aad926b2e72bdefddc34885472d5332e2d20aa3ed57313466f0bc982cf3f
[[ "$(sha256sum < "$headers")" == "$sha  -" ]]
mkdir -- "$out"
out=$(cd "$out" && pwd -P)
tmp=$(mktemp -d "$out/.build.XXXXXXXX")
trap 'rm -rf -- "$tmp"' EXIT
export TMPDIR="$tmp"
tar -xzf "$headers" --no-same-owner -C "$tmp" --strip-components=1 Vulkan-Headers-1.4.341/include
flags=(-std=c++17 -Wall -Wextra -Werror -O2 -fno-strict-aliasing -I"$tmp/include")
g++ "${flags[@]}" "$src/test.cpp" -l:libcrypto.so.3 -o "$tmp/test"
"$tmp/test"
g++ "${flags[@]}" -fPIC -fvisibility=hidden -fvisibility-inlines-hidden -fstack-protector-strong \
    -D_FORTIFY_SOURCE=2 -pthread -shared -Wl,-z,defs,-z,relro,-z,now \
    "$src/kit51.cpp" -l:libcrypto.so.3 -o "$out/kit51.so"
manifest=data/vulkan/implicit_layer.d/casr_kit51.json
mkdir -p "$out/${manifest%/*}"
cat > "$out/$manifest" <<'JSON'
{
  "file_format_version": "1.2.1",
  "layer": {
    "name": "VK_LAYER_CASR_kit51", "type": "GLOBAL",
    "api_version": "1.4.341", "implementation_version": "1",
    "description": "Leased Kit 107.3.3 allocation and compiler compatibility",
    "library_path": "../../../kit51.so",
    "enable_environment": {"CASR_KIT51_NATIVE_COMPAT": "1"},
    "disable_environment": {"CASR_DISABLE_KIT51_NATIVE_COMPAT": "1"}
  }
}
JSON
install -m 600 "$src/env.sh" "$out/env.sh"
(cd "$out" && sha256sum kit51.so "$manifest" env.sh > files.sha256 && sha256sum --check files.sha256)
