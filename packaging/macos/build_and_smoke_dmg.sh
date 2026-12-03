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
staged_app="$stage/image/$app_name"
ditto "$bundle" "$staged_app"

# PyInstaller can select sklearn's older copy as the shared OpenMP runtime.
# Replace the resolved file after assembly so the bundle's existing aliases stay intact.
openmp="${AGENTIC_DESKTOP_LIBOMP_PATH:-$(brew --prefix libomp)/lib/libomp.dylib}"
lipo "$openmp" -verify_arch "$machine"
"$python_exec" - "$staged_app" "$openmp" <<'PY'
from pathlib import Path
import shutil
import sys

app = Path(sys.argv[1]).resolve(strict=True)
source = Path(sys.argv[2]).resolve(strict=True)
destination = (app / "Contents" / "Frameworks" / "libomp.dylib").resolve(strict=True)
if not destination.is_relative_to(app) or not destination.is_file():
    raise SystemExit("The packaged OpenMP runtime must resolve to a file inside the app bundle.")
shutil.copy2(source, destination)

license_file = source.parent.parent / "LICENSE.TXT"
if license_file.is_file():
    license_dest = (app / "Contents" / "Resources" / "third_party_licenses" / "libomp" / "LICENSE.TXT").resolve()
    if not license_dest.is_relative_to(app):
        raise SystemExit("The OpenMP license path must stay inside the app bundle.")
    license_dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(license_file, license_dest)
PY
ln -s /Applications "$stage/image/Applications"
cp "$root/LICENSE" "$root/NOTICE" "$stage/image/"
name="agentic-ml-studio-$version-macos-$arch.dmg"
dmg="$stage/$name"
"$python_exec" "$root/packaging/macos/create_disk_image.py" "$staged_app" "$dmg"
unset APPLE_DEVELOPER_ID_P12_BASE64 APPLE_DEVELOPER_ID_P12_PASSWORD
unset APPLE_NOTARY_KEY_BASE64 APPLE_NOTARY_KEY_ID APPLE_NOTARY_ISSUER_ID
hdiutil verify -quiet "$dmg"
hdiutil attach -quiet -readonly -nobrowse -mountpoint "$mount" "$dmg"
mounted=true
test "$(readlink "$mount/Applications")" = /Applications
ditto "$mount/$app_name" "$stage/installed/$app_name"
if [[ "${DESKTOP_SIGNING_REQUIRED:-false}" == true ]]; then
    codesign --verify --deep --strict "$stage/installed/$app_name"
fi
executable="$stage/installed/$app_name/Contents/MacOS/agentic-ml-studio"
lipo "$executable" -verify_arch "$machine"
"$python_exec" "$root/packaging/smoke.py" "$executable"
hdiutil detach "$mount" -quiet
mounted=false
mv -f -- "$dmg" "$output/$name"
