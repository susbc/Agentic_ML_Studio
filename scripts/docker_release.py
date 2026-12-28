"""Resolve the build source once for all runners, including manual release backfills."""

import os
import re
import subprocess


RELEASE = re.compile(r"v(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)")


def git(*args):
    return subprocess.check_output(["git", *args], text=True).strip()


def newest_in_series(version, tags=None):
    series = version.rsplit(".", 1)[0]
    if tags is None:
        tags = git("tag", "--list", f"v{series}.*").splitlines()
    patches = [
        int(tag.rsplit(".", 1)[1]) for tag in tags if tag.startswith(f"v{series}.") and RELEASE.fullmatch(tag)
    ]
    return bool(patches) and max(patches) == int(version.rsplit(".", 1)[1])


def current_tags(revision, version, release, tags):
    """Recheck the remote under the publication lock, even when rerunning an old event."""
    series = version.rsplit(".", 1)[0]
    ref = f"refs/tags/{release}" if release else os.environ["GITHUB_REF"]
    pattern = f"refs/tags/v{series}.*" if release else ref
    lines = git("ls-remote", "--exit-code", "origin", pattern).splitlines()
    refs = {name: sha for sha, name in (line.split() for line in lines)}
    # Annotated tags expose the commit separately from the tag object.
    if refs.get(ref + "^{}", refs.get(ref)) != revision:
        raise ValueError(f"Source ref {ref} changed during the build")
    if not release:
        return sorted(tags, key=lambda t: t.startswith("sha-"))
    if release != f"v{version}":
        raise ValueError("Release tag does not match VERSION")
    # Always write a canonical version first, so interrupted runs can reuse it.
    result = [version, release, f"sha-{revision[:7]}"]
    if series in tags and newest_in_series(version, (r.removeprefix("refs/tags/") for r in refs)):
        result.append(series)
    return result


def plan(event, ref, repository, default_branch, release_tag=""):
    backfill = bool(release_tag)
    if backfill:
        if event != "workflow_dispatch" or ref != f"refs/heads/{default_branch}":
            raise ValueError("Run release backfills from the default branch")
        ref = f"refs/tags/{release_tag}"

    release = ref.removeprefix("refs/tags/") if ref.startswith("refs/tags/") else None
    if release is not None and not RELEASE.fullmatch(release):
        raise ValueError("Expected an existing vX.Y.Z release tag")

    # Resolve annotated tags to their commits. Pushes and PRs must use the checked-out event SHA.
    revision = git("rev-parse", "--verify", f"{ref if backfill else 'HEAD'}^{{commit}}")
    version = git("show", f"{revision}:VERSION")
    if not RELEASE.fullmatch(f"v{version}"):
        raise ValueError("Invalid VERSION")

    tags = [f"sha-{revision[:7]}"]
    if release is not None:
        if release != f"v{version}":
            raise ValueError("Release tag does not match VERSION")
        tags.extend([version, release])
        if newest_in_series(version):
            tags.append(version.rsplit(".", 1)[0])
    elif event == "pull_request":
        tags.append(f"pr-{ref.split('/')[2]}")
    else:
        # A manually selected branch must not impersonate a version or a SHA tag.
        if ref not in {f"refs/heads/{default_branch}", "refs/heads/develop"}:
            raise ValueError("Only the default branch and develop publish branch images")
        branch = ref.removeprefix("refs/heads/")
        tags.append(branch)
        if branch == default_branch:
            tags.append("latest")

    return {
        "image": f"ghcr.io/{repository.lower()}",
        "revision": revision,
        "version": version,
        "release": release or "",
        "tags": " ".join(tags),
    }


if __name__ == "__main__":
    result = plan(
        os.environ["GITHUB_EVENT_NAME"],
        os.environ["GITHUB_REF"],
        os.environ["GITHUB_REPOSITORY"],
        os.environ["DEFAULT_BRANCH"],
        os.environ.get("RELEASE_TAG", ""),
    )
    with open(os.environ["GITHUB_OUTPUT"], "a", encoding="utf-8") as output:
        for name, value in result.items():
            print(f"{name}={value}", file=output)
