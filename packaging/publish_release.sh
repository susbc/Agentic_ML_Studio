#!/usr/bin/env bash
set -euo pipefail

tag="${1:?Release tag required}"
commit="${2:?Tested commit required}"
assets="${3:?Asset directory required}"
[[ "$tag" =~ ^v[0-9]+\.[0-9]+\.[0-9]+$ ]]
[[ "$commit" == "$(git rev-parse HEAD)" ]]
(cd "$assets" && sha256sum --check SHA256SUMS.txt)

if git ls-remote --exit-code --tags origin "refs/tags/$tag" >/dev/null; then
    git fetch --no-tags origin "refs/tags/$tag"
    [[ "$(git rev-parse 'FETCH_HEAD^{commit}')" == "$commit" ]] || {
        echo "Existing tag $tag does not identify the tested commit $commit." >&2
        exit 1
    }
else
    result=$?
    [[ "$result" == 2 ]]
    git push origin "$commit:refs/tags/$tag"
fi

release_state="$(gh api "repos/$GITHUB_REPOSITORY/releases" --paginate \
    --jq ".[] | select(.tag_name == \"$tag\") | .draft")"
if [[ "$release_state" == false ]]; then
    echo "Release $tag is already published; existing public assets were preserved." >&2
    exit 1
fi
if [[ -z "$release_state" ]]; then
    gh release create "$tag" --verify-tag --draft --title "Agentic ML Studio $tag" --generate-notes
fi
gh release upload "$tag" "$assets"/* --clobber
release_id="$(gh api "repos/$GITHUB_REPOSITORY/releases" --paginate \
    --jq ".[] | select(.tag_name == \"$tag\") | .id")"
[[ "$release_id" =~ ^[0-9]+$ ]]
gh api "repos/$GITHUB_REPOSITORY/releases/$release_id" |
    python3 packaging/release_checksums.py "$assets" --verify-draft
gh release edit "$tag" --draft=false
