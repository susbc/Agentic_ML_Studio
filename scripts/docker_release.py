"""Resolve the build source once for all runners, including manual release backfills."""

import os
import re
import subprocess


RELEASE = re.compile(r"v(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)")


def git(*args):
    return subprocess.check_output(["git", *args], text=True).strip()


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
        series = version.rsplit(".", 1)[0]
        # Replaying an older patch must not move a newer series tag backwards.
        versions = git("tag", "--list", f"v{series}.*", "--sort=-version:refname").splitlines()
        if next((tag for tag in versions if RELEASE.fullmatch(tag)), None) == release:
            tags.append(series)
    elif event == "pull_request":
        tags.append(f"pr-{ref.split('/')[2]}")
    else:
        branch = ref.removeprefix("refs/heads/")
        tags.append(re.sub(r"[^\w.-]+", "-", branch, flags=re.ASCII).lstrip(".-")[:128])
        if branch == default_branch:
            tags.append("latest")

    return {
        "image": f"ghcr.io/{repository.lower()}",
        "revision": revision,
        "version": version,
        "tags": " ".join(tags),
    }


if __name__ == "__main__":
    result = plan(os.environ["GITHUB_EVENT_NAME"], os.environ["GITHUB_REF"],
                  os.environ["GITHUB_REPOSITORY"], os.environ["DEFAULT_BRANCH"],
                  os.environ.get("RELEASE_TAG", ""))
    with open(os.environ["GITHUB_OUTPUT"], "a", encoding="utf-8") as output:
        for name, value in result.items():
            print(f"{name}={value}", file=output)
