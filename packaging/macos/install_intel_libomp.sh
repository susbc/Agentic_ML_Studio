#!/usr/bin/env bash
set -euo pipefail

# Homebrew's libomp 22.1.8 Sonoma Intel bottle, used by the v3.0.1 build.
# Formula: Homebrew/homebrew-core@ddbdc91ebe6bfebc03d41998fb4e1f811326e90f
checksum=569a93ca1ac3c3674c56055baddd0f9697a95a32cc2f3c485da3d7c8a53711f4
bottle_dir="$(mktemp -d "${RUNNER_TEMP:?}/intel-libomp.XXXXXX")"
archive="$bottle_dir/libomp.tar.gz"

token=$(curl --fail --silent --show-error --retry 3 --max-time 60 \
    'https://ghcr.io/token?service=ghcr.io&scope=repository:homebrew/core/libomp:pull' |
    python3 -c 'import json, sys; print(json.load(sys.stdin)["token"])')
curl --fail --silent --show-error --location --retry 3 --max-time 120 \
    --oauth2-bearer "$token" --output "$archive" \
    "https://ghcr.io/v2/homebrew/core/libomp/blobs/sha256:$checksum"
printf '%s  %s\n' "$checksum" "$archive" | shasum -a 256 --check
tar -xzf "$archive" -C "$bottle_dir" libomp/22.1.8/lib/libomp.dylib libomp/22.1.8/LICENSE.TXT

library="$bottle_dir/libomp/22.1.8/lib/libomp.dylib"
lipo "$library" -verify_arch x86_64
test -s "$bottle_dir/libomp/22.1.8/LICENSE.TXT"
printf 'AGENTIC_DESKTOP_LIBOMP_PATH=%s\n' "$library" >> "${GITHUB_ENV:?}"
