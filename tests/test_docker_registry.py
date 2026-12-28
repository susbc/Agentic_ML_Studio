"""Local registry doubles exercise the publication code without credentials or writes."""

import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from scripts import docker_registry as registry


IMAGE = "ghcr.io/owner/studio"
HUB = "docker.io/owner/studio"
SHA = "a" * 40
SHORT = "sha-" + SHA[:7]
VERSION = "3.0.3"
TAG = "v" + VERSION
INDEX = "sha256:" + "1" * 64
OTHER = "sha256:" + "2" * 64
TAGS = [SHORT, VERSION, TAG, "3.0"]


def labels(version=VERSION, revision=SHA):
    return {
        f"linux/{arch}": {
            "os": "linux",
            "architecture": arch,
            "config": {
                "Labels": {
                    "org.opencontainers.image.revision": revision,
                    "org.opencontainers.image.version": version,
                }
            },
        }
        for arch in ("amd64", "arm64")
    }


class RegistryTest(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        for arch, value in (("amd64", "a"), ("arm64", "b")):
            (self.folder / f"{arch}.digest").write_text("sha256:" + value * 64)
        self.refs = {}
        self.configs = {
            INDEX: labels(),
            OTHER: labels("3.0.2", "b" * 40),
            "sha256:" + "a" * 64: labels()["linux/amd64"],
            "sha256:" + "b" * 64: labels()["linux/arm64"],
        }
        self.platforms = ["amd64", "arm64"]
        self.writes = []
        self.fail = set()
        self.stub(patch.dict(os.environ, GITHUB_EVENT_NAME="workflow_dispatch", GITHUB_REF="refs/heads/main"))
        self.remote = self.stub(patch("scripts.docker_release.git", return_value=f"{SHA} refs/tags/{TAG}"))
        self.stub(patch.object(registry, "tools", side_effect=self.buildx))
        self.stub(patch.object(subprocess, "run", side_effect=self.copy))
        self.stub(patch("builtins.print"))

    def stub(self, stub):
        mock = stub.start()
        self.addCleanup(stub.stop)
        return mock

    def buildx(self, action, ref, *args):
        if action == "inspect":
            if "@" in ref:
                return json.dumps(self.configs[ref.split("@")[1]])
            value = self.refs.get(ref)
            if not value:
                raise subprocess.CalledProcessError(1, [], stderr=f"ERROR: {ref}: not found\n")
            return json.dumps({"digest": value})
        self.assertEqual(action, "create")
        if ref == "--dry-run":
            self.assertEqual(len(args), 2)
            return json.dumps(
                {
                    "manifests": [
                        {"platform": {"os": "linux", "architecture": arch}, "digest": arg.split("@")[1]}
                        for arch, arg in zip(self.platforms, args)
                    ]
                }
            )
        self.assertEqual(ref, "-t")
        target, *sources = args
        if len(sources) == 1:
            self.assertEqual(sources, [f"{IMAGE}@{INDEX}"])
        self.write(target)

    def write(self, ref):
        self.writes.append(ref)
        if ref in self.fail:
            raise subprocess.CalledProcessError(1, ["copy"])
        self.refs[ref] = INDEX

    def copy(self, cmd, check):
        self.assertTrue(check)
        self.assertEqual(cmd[:4], ["skopeo", "copy", "--all", "--preserve-digests"])
        self.assertEqual(cmd[-2], f"docker://{IMAGE}@{INDEX}")
        self.write(cmd[-1].removeprefix("docker://"))

    def publish(self, existing=""):
        return registry.publish(IMAGE, SHA, VERSION, TAG, TAGS.copy(), existing, self.folder)

    def mirror(self):
        registry.mirror(IMAGE, VERSION, TAG, TAGS, INDEX)

    def test_repeat_and_concurrent_publication_reuse_the_original_index(self):
        self.assertEqual(self.publish()[0], INDEX)
        self.writes.clear()
        for file in self.folder.iterdir():
            file.unlink()
        # A second run may have prepared its build before the first run committed.
        for existing in ("", INDEX):
            index, published = self.publish(existing)
            self.assertEqual(index, INDEX)
            self.assertCountEqual(published, TAGS)
        self.assertEqual(self.writes, [])

    def test_interrupted_publish_only_repairs_missing_aliases(self):
        self.fail.add(f"{IMAGE}:{TAG}")
        with self.assertRaises(subprocess.CalledProcessError):
            self.publish()
        self.assertEqual(self.refs, {f"{IMAGE}:{VERSION}": INDEX})
        self.fail.clear()
        self.writes.clear()
        self.publish(INDEX)
        self.assertCountEqual(self.writes, [f"{IMAGE}:{t}" for t in (TAG, SHORT, "3.0")])

    def test_existing_tag_conflicts_fail_before_writing(self):
        for refs in ({VERSION: INDEX, TAG: OTHER}, {VERSION: OTHER}, {TAG: OTHER}):
            with self.subTest(refs=refs), self.assertRaises(ValueError):
                self.refs = {f"{IMAGE}:{t}": value for t, value in refs.items()}
                self.publish()
        self.assertEqual(self.writes, [])

    def test_previously_verified_release_disappearing_never_triggers_recreation(self):
        with self.assertRaises(ValueError):
            self.publish(INDEX)
        self.assertEqual(self.writes, [])

    def test_index_changed_after_prepare_even_with_matching_labels(self):
        self.configs[OTHER] = labels()
        self.refs[f"{IMAGE}:{TAG}"] = OTHER
        with self.assertRaisesRegex(ValueError, "changed after"):
            self.publish(INDEX)
        self.assertEqual(self.writes, [])

    def test_source_tag_moved_after_prepare(self):
        self.remote.return_value = f"{'c' * 40} refs/tags/{TAG}"
        with self.assertRaises(ValueError):
            self.publish()
        self.assertEqual(self.writes, [])

    def test_old_branch_rerun_cannot_roll_latest_back(self):
        self.remote.return_value = f"{'b' * 40} refs/heads/main"
        with self.assertRaisesRegex(ValueError, "changed during"):
            registry.publish(IMAGE, SHA, VERSION, "", [SHORT, "main", "latest"], "", self.folder)
        self.assertEqual(self.writes, [])

    def test_wrong_build_source_or_architecture_is_rejected_before_writing(self):
        for wrong in (labels(revision="c" * 40)["linux/arm64"], labels()["linux/amd64"]):
            self.configs["sha256:" + "b" * 64] = wrong
            with self.assertRaises(ValueError):
                self.publish()
        self.assertEqual(self.writes, [])

    def test_reject_incomplete_or_mixed_architectures(self):
        self.refs[f"{IMAGE}:{TAG}"] = INDEX
        for configs in (
            {"linux/amd64": labels()["linux/amd64"]},
            labels("3.0.4"),
            {**labels(), "linux/arm64": labels(revision="b" * 40)["linux/arm64"]},
        ):
            self.configs[INDEX] = configs
            with self.assertRaises(ValueError):
                self.publish()
        self.refs.clear()
        self.platforms = ["amd64", "amd64"]
        with self.assertRaises(ValueError):
            self.publish()
        self.assertEqual(self.writes, [])

    def test_query_failure_does_not_mean_absent(self):
        for reason in ("unauthorized", "connection timeout", "proxy: not found", "permission denied"):
            with self.subTest(reason=reason), self.assertRaises(RuntimeError):
                registry.tools.side_effect = subprocess.CalledProcessError(1, [], stderr=reason)
                self.publish()
        self.assertEqual(self.writes, [])

    def test_backfill_preserves_series_and_short_sha_collisions(self):
        for tag in (SHORT, "3.0"):
            self.refs[f"{IMAGE}:{tag}"] = OTHER
        _, published = self.publish()
        self.assertCountEqual(published, [VERSION, TAG])
        self.assertCountEqual(self.writes, [f"{IMAGE}:{tag}" for tag in (VERSION, TAG)])

    def test_newer_git_tag_arriving_during_build_suppresses_series(self):
        self.remote.return_value += f"\n{'b' * 40} refs/tags/v3.0.10"
        os.environ["GITHUB_EVENT_NAME"] = "push"
        self.assertNotIn("3.0", self.publish()[1])
        self.assertNotIn(f"{IMAGE}:3.0", self.refs)

    def test_push_advances_only_an_older_series(self):
        os.environ["GITHUB_EVENT_NAME"] = "push"
        series = f"{IMAGE}:3.0"
        self.refs[series] = OTHER
        self.assertIn("3.0", self.publish()[1])
        self.assertEqual(self.refs[series], INDEX)
        self.refs[series] = OTHER
        self.configs[OTHER] = labels("3.0.10", "b" * 40)
        self.assertNotIn("3.0", self.publish()[1])
        self.assertEqual(self.refs[series], OTHER)

    def test_branch_still_publishes_main_and_latest(self):
        self.remote.return_value = f"{SHA} refs/heads/main"
        self.refs[f"{IMAGE}:latest"] = OTHER
        _, published = registry.publish(IMAGE, SHA, VERSION, "", [SHORT, "main", "latest"], "", self.folder)
        self.assertCountEqual(published, [SHORT, "main", "latest"])
        self.assertEqual(self.refs[f"{IMAGE}:latest"], INDEX)

    def test_failed_hub_copy_is_retried_without_rewriting_successful_tags(self):
        self.publish()
        self.writes.clear()
        failed = f"{HUB}:{VERSION}"
        self.fail.add(failed)
        with self.assertRaisesRegex(RuntimeError, "Unmirrored"):
            self.mirror()
        self.assertCountEqual(self.writes, [f"{HUB}:{tag}" for tag in TAGS])
        self.writes.clear()
        self.fail.clear()
        self.mirror()
        self.mirror()
        self.assertEqual(self.writes, [failed])

    def test_hub_conflicting_version_never_overwritten(self):
        self.publish()
        self.writes.clear()
        self.refs[f"{HUB}:{TAG}"] = OTHER
        with self.assertRaises(ValueError):
            self.mirror()
        self.assertEqual(self.writes, [])

    def test_hub_lookup_failure_is_not_a_missing_tag(self):
        registry.tools.side_effect = subprocess.CalledProcessError(1, [], stderr="access denied")
        with self.assertRaisesRegex(RuntimeError, "Cannot inspect"):
            self.mirror()
        self.assertEqual(self.writes, [])

    def test_hub_retry_repairs_an_older_series_but_preserves_a_newer_one(self):
        self.publish()
        self.refs[f"{HUB}:3.0"] = OTHER
        self.mirror()
        self.assertEqual(self.refs[f"{HUB}:3.0"], INDEX)
        self.refs[f"{HUB}:3.0"] = OTHER
        self.configs[OTHER] = labels("3.0.10")
        self.mirror()
        self.assertEqual(self.refs[f"{HUB}:3.0"], OTHER)

    def test_delayed_hub_job_does_not_roll_back_a_moved_ghcr_tag(self):
        self.refs[f"{IMAGE}:latest"] = OTHER
        with self.assertRaisesRegex(RuntimeError, "Unmirrored"):
            registry.mirror(IMAGE, VERSION, "", ["latest"], INDEX)
        self.assertEqual(self.writes, [])
