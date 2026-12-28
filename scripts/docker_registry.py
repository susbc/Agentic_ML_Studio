"""Publish verified OCI indexes and replay missing tags without replacing a release."""

import json
import os
from pathlib import Path
import re
import subprocess
import sys

from scripts.docker_release import RELEASE, current_tags


def digest(value):
    if not isinstance(value, str) or not re.fullmatch(r"sha256:[0-9a-f]{64}", value):
        raise ValueError(f"Invalid manifest digest: {value!r}")
    return value


def tools(*args):
    return subprocess.check_output(
        ["docker", "buildx", "imagetools", *args], stderr=subprocess.PIPE, text=True
    )


def lookup(image, tag):
    ref = f"{image}:{tag}"
    try:
        manifest = tools("inspect", ref, "--format", "{{json .Manifest}}")
    except subprocess.CalledProcessError as exc:
        # Only a definitive missing manifest allows creation. Never treat login,
        # transport or CLI failures as an empty registry.
        if exc.stderr.strip() == f"ERROR: {ref}: not found":
            return None
        raise RuntimeError(f"Cannot inspect {ref}: {exc.stderr.strip()}") from exc
    return digest(json.loads(manifest)["digest"])


def identity(image, index, arch=None):
    configs = json.loads(tools("inspect", f"{image}@{digest(index)}", "--format", "{{json .Image}}"))
    expected = {f"linux/{arch}"} if arch else {"linux/amd64", "linux/arm64"}
    if arch and "architecture" in configs:
        configs = {f"linux/{arch}": configs}
    if set(configs) != expected or any(
        f"{config['os']}/{config['architecture']}" != platform for platform, config in configs.items()
    ):
        raise ValueError(f"Unexpected platforms for {image}@{index}")
    labels = [config["config"]["Labels"] for config in configs.values()]
    revisions = {
        (item["org.opencontainers.image.revision"], item["org.opencontainers.image.version"])
        for item in labels
    }
    if len(revisions) != 1:
        raise ValueError(f"Inconsistent platform labels on {image}@{index}")
    return revisions.pop()


def release_index(image, revision, version):
    """Either version spelling can survive a partial publication."""
    found = {lookup(image, tag) for tag in (version, f"v{version}")} - {None}
    if not found:
        return None
    if len(found) != 1:
        raise ValueError(f"Conflicting release tags for {image}:{version}")
    index = found.pop()
    if identity(image, index) != (revision, version):
        raise ValueError(f"Release {image}:{version} has a different source or version")
    return index


def allow_alias(image, tag, current, version, *, mirror=False):
    if not current:
        return True
    if tag.startswith("sha-"):
        return False  # The seven-character prefix can be shared by unrelated builds.
    if tag == version.rsplit(".", 1)[0]:
        # A backfill can repair a missing alias, but never move an existing one.
        if not mirror and os.environ["GITHUB_EVENT_NAME"] != "push":
            return False
        _, old = identity(image, current)
        return (
            bool(RELEASE.fullmatch(f"v{old}"))
            and old.rsplit(".", 1)[0] == tag
            and int(old.split(".")[-1]) < int(version.split(".")[-1])
        )
    return True


def build_index(image, folder, revision, version):
    refs = []
    for arch in ("amd64", "arm64"):
        value = digest((folder / f"{arch}.digest").read_text().strip())
        refs.append(f"{image}@{value}")
    # Check the candidate *before* publishing any tag. Attestations have unknown platforms.
    candidate = json.loads(tools("create", "--dry-run", *refs))
    manifests = [m for m in candidate["manifests"] if m["platform"]["os"] != "unknown"]
    platforms = [(m["platform"]["os"], m["platform"]["architecture"]) for m in manifests]
    if sorted(platforms) != [("linux", "amd64"), ("linux", "arm64")]:
        raise ValueError("Expected both Linux architectures")
    for manifest in manifests:
        if identity(image, manifest["digest"], manifest["platform"]["architecture"]) != (revision, version):
            raise ValueError("Build artifacts do not match source")
    return refs


def publish(image, revision, version, release, tags, existing, folder):
    """Recheck both the source and release aliases under the GHCR publication lock."""
    tags = current_tags(revision, version, release, tags)
    index = None
    if release:
        index = release_index(image, revision, version)
        if existing and existing != index:
            raise ValueError("The release changed after the initial check")

    refs = [f"{image}@{index}"] if index else build_index(image, folder, revision, version)
    published = []
    for tag in tags:
        current = lookup(image, tag)
        if current is None or current != index:
            if current and tag in (version, release):
                raise ValueError(f"Refusing to replace {image}:{tag}")
            if not allow_alias(image, tag, current, version):
                print(f"::warning::Preserved existing {image}:{tag}")
                continue
            tools("create", "-t", f"{image}:{tag}", *refs)
            actual = digest(lookup(image, tag))
            if index is None:
                index = actual
                refs = [f"{image}@{index}"]
                if identity(image, index) != (revision, version):
                    raise ValueError("Published image does not match source")
            elif actual != index:
                raise ValueError(f"Unexpected digest for {image}:{tag}")
        published.append(tag)

    # Never send unverified or deliberately preserved aliases to the optional mirror.
    if not published or any(lookup(image, tag) != index for tag in published):
        raise ValueError("GHCR tags changed during publication")
    return digest(index), published


def mirror(image, version, release, tags, index):
    """Copy from the verified digest. Retries skip already synchronized tags."""
    hub = "docker.io/" + image.removeprefix("ghcr.io/")
    auth = Path(os.environ.get("DOCKER_CONFIG", Path.home() / ".docker")) / "config.json"
    source = f"docker://{image}@{digest(index)}"
    if release:
        for tag in (version, release):
            if lookup(hub, tag) not in (None, index):
                raise ValueError(f"Refusing to replace {hub}:{tag}")
    failures = []
    for tag in tags:
        try:
            current = lookup(hub, tag)
            if current == index:
                continue
            if current and tag in (version, release):
                raise ValueError("Conflicting version tag")
            if not allow_alias(hub, tag, current, version, mirror=True):
                print(f"::warning::Preserved existing {hub}:{tag}")
                continue
            if lookup(image, tag) != index:
                raise ValueError("GHCR tag no longer points at this digest")
            subprocess.run(
                [
                    "skopeo",
                    "copy",
                    "--all",
                    "--preserve-digests",
                    "--authfile",
                    str(auth),
                    source,
                    f"docker://{hub}:{tag}",
                ],
                check=True,
            )
            if lookup(hub, tag) != index:
                raise ValueError("Unexpected destination digest")
        except (OSError, subprocess.CalledProcessError, RuntimeError, ValueError, KeyError) as exc:
            print(f"::warning::Docker Hub mirror failed for {tag}: {exc}")
            failures.append(tag)
    if failures:
        raise RuntimeError(f"Unmirrored tags: {', '.join(failures)}")


def main(command):
    env = os.environ
    image, version, release = env["IMAGE"], env["VERSION"], env["RELEASE"]
    if command == "mirror":
        mirror(image, version, release, env["TAGS"].split(), env["DIGEST"])
        return
    if command == "lookup":
        result = {"existing": release_index(image, env["REVISION"], version) or ""}
    elif command == "publish":
        index, tags = publish(
            image,
            env["REVISION"],
            version,
            release,
            env["TAGS"].split(),
            env["EXISTING"],
            Path(env["RUNNER_TEMP"]),
        )
        print(f"{image}@{index} ({' '.join(tags)})", file=sys.stdout)
        with open(env["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as summary:
            print(f"{image}@{index} ({' '.join(tags)})", file=summary)
        result = {"digest": index, "tags": " ".join(tags)}
    else:
        raise ValueError(command)
    with open(env["GITHUB_OUTPUT"], "a", encoding="utf-8") as output:
        for name, value in result.items():
            print(f"{name}={value}", file=output)


if __name__ == "__main__":
    main(sys.argv[1])
