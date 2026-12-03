#!/usr/bin/env bash
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
bundle="${1:?Pass the frozen macOS application bundle}"
arch="${2:?Pass x64 or arm64}"
output="${3:?Pass the package output directory}"
python_exec="${PYTHON:-python3}"
version="$(tr -d '\r\n' < "$root/VERSION")"
app_name='Agentic ML Studio.app'
case "$arch" in
    x64) machine=x86_64 ;;
    arm64) machine=arm64 ;;
    *) echo "Unsupported macOS architecture: $arch" >&2; exit 1 ;;
esac
test "$(uname -m)" = "$machine"
[[ "$version" =~ ^[0-9]+\.[0-9]+\.[0-9]+$ ]]

stage="$(mktemp -d)"
mount="$stage/mount"
mounted=false
cleanup() {
    if "$mounted"; then hdiutil detach "$mount" -quiet || hdiutil detach "$mount" -force -quiet || return; fi
    rm -r -- "$stage"
}
trap cleanup EXIT
mkdir -p "$stage/image" "$stage/installed" "$mount" "$output"
ditto "$bundle" "$stage/image/$app_name"
ln -s /Applications "$stage/image/Applications"
cp "$root/LICENSE" "$root/NOTICE" "$stage/image/"
dmg="$output/agentic-ml-studio-$version-macos-$arch.dmg"
hdiutil create -quiet -ov -format UDZO -fs HFS+ -volname 'Agentic ML Studio' -srcfolder "$stage/image" "$dmg"
hdiutil verify -quiet "$dmg"
hdiutil attach -quiet -readonly -nobrowse -mountpoint "$mount" "$dmg"
mounted=true
test "$(readlink "$mount/Applications")" = /Applications
ditto "$mount/$app_name" "$stage/installed/$app_name"
executable="$stage/installed/$app_name/Contents/MacOS/agentic-ml-studio"
lipo -verify_arch "$machine" "$executable"
"$python_exec" "$root/packaging/smoke.py" "$executable"
