"""Exercise tag/branch selection against real commits, including annotated releases."""

from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from scripts.docker_release import current_tags, plan


class DockerReleaseTest(TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

        def git(*args):
            return subprocess.check_output(
                ["git", "-c", "user.name=Test", "-c", "user.email=test@example.invalid", *args],
                cwd=self.root, text=True,
            ).strip()

        self.git = git
        stub = patch("scripts.docker_release.git", git)
        stub.start()
        self.addCleanup(stub.stop)
        git("init", "-q", "-b", "main")
        self.commit("3.0.3")
        self.source = git("rev-parse", "HEAD")
        git("tag", "-a", "v3.0.3", "-m", "release")

    def commit(self, version):
        (self.root / "VERSION").write_text(version + "\n")
        self.git("add", "VERSION")
        self.git("commit", "--no-gpg-sign", "-qm", version)

    def resolve(self, tag="", event="workflow_dispatch", ref="refs/heads/main"):
        return plan(event, ref, "Owner/Mixed_Case", "main", tag)

    def test_republish_uses_exact_tag_source_without_branch_or_latest(self):
        self.commit("3.1.0")
        result = self.resolve("v3.0.3")
        self.assertEqual(result["image"], "ghcr.io/owner/mixed_case")
        self.assertEqual(result["revision"], self.source)
        self.assertEqual(result["version"], "3.0.3")
        self.assertEqual(result["tags"].split(), [f"sha-{self.source[:7]}", "3.0.3", "v3.0.3", "3.0"])

    def test_older_patch_does_not_move_series_alias(self):
        self.commit("3.0.10")
        self.git("tag", "v3.0.10")
        self.assertNotIn("3.0", self.resolve("v3.0.3")["tags"].split())

    def test_version_mismatch_is_rejected(self):
        self.git("tag", "v3.0.4")
        with self.assertRaisesRegex(ValueError, "VERSION"):
            self.resolve("v3.0.4")

    def test_annotated_remote_tag_and_series_are_checked_again_before_push(self):
        self.git("remote", "add", "origin", str(self.root))
        original = self.resolve("v3.0.3")["tags"].split()
        self.assertCountEqual(current_tags(self.source, "3.0.3", "v3.0.3", original), original)
        self.commit("3.0.4")
        self.git("tag", "v3.0.4")
        self.assertNotIn("3.0", current_tags(self.source, "3.0.3", "v3.0.3", original))

    def test_manual_branch_names_cannot_overwrite_release_or_rolling_aliases(self):
        for name in ("latest", "3.0", "3.0.3", "v3.0.3", "sha-abcdefg", "main/feature"):
            with self.subTest(name=name), self.assertRaises(ValueError):
                self.resolve(ref=f"refs/heads/{name}")

    def test_only_release_tags_from_default_branch(self):
        for tag in ("main", "v3.0.3^", "v3.0.3\ntags=latest", "v3.0.x"):
            with self.subTest(tag=tag), self.assertRaises(ValueError):
                self.resolve(tag)
        with self.assertRaises(ValueError):
            self.resolve("v3.0.3", ref="refs/heads/develop")
        with self.assertRaises(ValueError):
            self.resolve("v3.0.3", event="pull_request")

    def test_branch_and_pr_tags_are_not_release_tags(self):
        for event, ref, expected in [
            ("push", "refs/heads/main", ["main", "latest"]),
            ("push", "refs/heads/develop", ["develop"]),
            ("pull_request", "refs/pull/9/merge", ["pr-9"]),
            ("push", "refs/tags/v3.0.3", ["3.0.3", "v3.0.3", "3.0"]),
        ]:
            with self.subTest(ref=ref):
                self.assertEqual(self.resolve(event=event, ref=ref)["tags"].split()[1:], expected)
