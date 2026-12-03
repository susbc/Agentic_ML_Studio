#!/usr/bin/env bash
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
bundle="${1:?Pass the frozen Linux bundle directory}"
architecture="${2:?Pass x64 or arm64}"
output="${3:?Pass the package output directory}"
version="$(tr -d '\r\n' < "$root/VERSION")"
case "$architecture" in
    x64) deb_arch=amd64 ;;
    arm64) deb_arch=arm64 ;;
    *) echo "Unsupported Linux architecture: $architecture" >&2; exit 1 ;;
esac
test "$(dpkg --print-architecture)" = "$deb_arch"
test -x "$bundle/agentic-ml-studio"
test -d "$bundle/_internal"
[[ "$version" =~ ^[0-9]+\.[0-9]+\.[0-9]+$ ]]

stage="$(mktemp -d)"
trap 'rm -r -- "$stage"' EXIT
chmod 0755 "$stage"
mkdir -p "$stage/DEBIAN" "$stage/opt/agentic-ml-studio" "$stage/usr/bin" \
    "$stage/usr/share/doc/agentic-ml-studio" "$stage/usr/share/applications" \
    "$stage/usr/share/pixmaps" "$output"
cp -a "$bundle/." "$stage/opt/agentic-ml-studio/"
ln -s /opt/agentic-ml-studio/agentic-ml-studio "$stage/usr/bin/agentic-ml-studio"
install -m 0644 "$root/LICENSE" "$stage/usr/share/doc/agentic-ml-studio/copyright"
install -m 0644 "$root/NOTICE" "$stage/usr/share/doc/agentic-ml-studio/NOTICE"
install -m 0644 "$root/packaging/linux/agentic-ml-studio.desktop" "$stage/usr/share/applications/agentic-ml-studio.desktop"
install -m 0644 "$root/frontend/src/assets/brand-logo.png" "$stage/usr/share/pixmaps/agentic-ml-studio.png"

cat > "$stage/DEBIAN/control" <<EOF
Package: agentic-ml-studio
Version: $version
Section: science
Priority: optional
Architecture: $deb_arch
Maintainer: susbc <susbc@users.noreply.github.com>
Homepage: https://github.com/susbc/Machine_Learning_Project
Depends: libc6 (>= 2.28), libgcc-s1 | libgcc1, libstdc++6, libgomp1, xdg-utils
Description: Desktop workbench for tabular machine learning
 Agentic ML Studio provides training, evaluation, prediction and MCP tools.
EOF
dpkg-deb -Zxz --root-owner-group --build "$stage" "$output/agentic-ml-studio-$version-linux-$architecture.deb"
