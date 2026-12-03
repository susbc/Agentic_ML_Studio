#!/usr/bin/env bash
set -euo pipefail

assets_directory="${1:?expected the installer directory}"
tag="${2:?expected the release tag}"
version="${tag#v}"
owner="${GITHUB_REPOSITORY%%/*}"
package="ghcr.io/${owner,,}/agentic-ml-studio-installers:${version}"

cd "$assets_directory"
sha256sum --check SHA256SUMS.txt

registry_config="$(mktemp)"
trap 'rm -f "$registry_config"' EXIT
printf '{"auths":{}}\n' > "$registry_config"
printf '%s' "$GH_TOKEN" |
    oras login ghcr.io --registry-config "$registry_config" --username "$GITHUB_ACTOR" --password-stdin

oras push "$package" \
    --registry-config "$registry_config" \
    --artifact-type application/vnd.agentic-ml-studio.installers.v1 \
    --annotation "org.opencontainers.image.source=$GITHUB_SERVER_URL/$GITHUB_REPOSITORY" \
    --annotation "org.opencontainers.image.revision=$GITHUB_SHA" \
    --annotation "org.opencontainers.image.description=Agentic ML Studio desktop installers" \
    --annotation "org.opencontainers.image.licenses=Apache-2.0" \
    --annotation "org.opencontainers.image.version=$version" \
    agentic-ml-studio-"$version"-windows-x64.exe \
    agentic-ml-studio-"$version"-linux-{x64,arm64}.deb \
    agentic-ml-studio-"$version"-macos-{x64,arm64}.dmg \
    SHA256SUMS.txt

oras manifest fetch "$package" --registry-config "$registry_config" --descriptor
