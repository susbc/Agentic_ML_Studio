#!/usr/bin/env bash
# Docker Hub is an optional mirror of the already verified GHCR index.
set +x
set -euo pipefail

# Only docker login may receive credentials. Each token goes to its own stdin.
export -n DOCKERHUB_USERNAME DOCKERHUB_TOKEN GH_TOKEN GITHUB_ACTOR

skip() {
    printf '%s\n' "${2:-}$1"
    if [[ -n ${GITHUB_STEP_SUMMARY:-} ]]; then
        printf '%s\n' "$1" >> "$GITHUB_STEP_SUMMARY"
    fi
    exit 0
}

warn() {
    skip "Docker Hub mirror incomplete. $1 GHCR publication is unaffected." '::warning::'
}

if [[ ! ${DOCKERHUB_USERNAME:-} =~ [^[:space:]] || ! ${DOCKERHUB_TOKEN:-} =~ [^[:space:]] ]]; then
    skip "Docker Hub credentials are incomplete. Published to GHCR only."
fi
if [[ ! ${GITHUB_ACTOR:-} =~ [^[:space:]] || ! ${GH_TOKEN:-} =~ [^[:space:]] ]]; then
    warn "GHCR read credentials are missing."
fi

# Leave the runner's existing Docker configuration untouched.
DOCKER_CONFIG=$(mktemp -d) || warn "Could not create a temporary Docker configuration."
export DOCKER_CONFIG
trap 'rm -rf -- "$DOCKER_CONFIG"' EXIT

printf '%s\n' "$DOCKERHUB_TOKEN" | docker login docker.io --username "$DOCKERHUB_USERNAME" --password-stdin >/dev/null 2>&1 ||
    warn "Docker Hub login failed."
printf '%s\n' "$GH_TOKEN" | docker login ghcr.io --username "$GITHUB_ACTOR" --password-stdin >/dev/null 2>&1 ||
    warn "GHCR login failed."
unset DOCKERHUB_TOKEN GH_TOKEN

if ! command -v skopeo >/dev/null; then
    sudo apt-get update && sudo apt-get install -y skopeo || warn "Could not install skopeo."
fi
python3 -m scripts.docker_registry mirror || warn "Image synchronization failed."
