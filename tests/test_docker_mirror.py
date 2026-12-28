"""Run the optional mirror with only local stand-ins for external commands."""

import os
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless


MIRROR = Path(__file__).resolve().parents[1] / "scripts/docker_mirror.sh"
LOGIN = ["docker.io", "ghcr.io"]
COPY = "python3 -m scripts.docker_registry mirror"


@skipUnless(os.name == "posix" and Path("/bin/bash").exists(), "Docker Hub job runs on a Bash runner")
class DockerMirrorTest(TestCase):
    def mirror(self, *, username="hub-user", token="hub-token", fail="", installed=True):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            commands = root / "bin"
            commands.mkdir()
            for tool in ("mktemp", "rm"):
                (commands / tool).symlink_to(shutil.which(tool))
            fake = commands / "fake"
            fake.write_text(r"""#!/bin/bash
set -eu
cmd=${0##*/}
if [[ -n ${DOCKERHUB_USERNAME+x}${DOCKERHUB_TOKEN+x}${GH_TOKEN+x} ]]; then
    echo "leaked environment" >> calls
    exit 1
fi
if [[ "$cmd" == docker ]]; then
    IFS= read -r password
    case "$*" in
        "login docker.io --username hub-user --password-stdin") [[ $password == hub-token ]] ;;
        "login ghcr.io --username ci-user --password-stdin") [[ $password == gh-token ]] ;;
        *) exit 1 ;;
    esac
    echo "$password" >&2
    cmd=$2
else
    cmd="$cmd $*"
fi
echo "$cmd" >> calls
[[ "$cmd" != "$FAIL" ]]
""")
            fake.chmod(0o700)
            for name in ("docker", "sudo", "python3", "skopeo"):
                if name != "skopeo" or installed:
                    (commands / name).symlink_to(fake)
            env = {
                "PATH": str(commands),
                "TMPDIR": tmp,
                "HOME": tmp,
                "FAIL": fail,
                "GITHUB_STEP_SUMMARY": str(root / "summary"),
                "GH_TOKEN": "gh-token",
                "GITHUB_ACTOR": "ci-user",
            }
            if username is not None:
                env["DOCKERHUB_USERNAME"] = username
            if token is not None:
                env["DOCKERHUB_TOKEN"] = token
            calls = root / "calls"
            calls.touch()
            result = subprocess.run(
                ["/bin/bash", MIRROR],
                check=True,
                cwd=tmp,
                env=env,
                text=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
            )
            summary = root / "summary"
            message = summary.read_text() if summary.exists() else ""
            for secret in ("hub-token", "gh-token", "hub-user"):
                self.assertNotIn(secret, result.stdout + message + calls.read_text())
            if fail:
                self.assertIn("::warning::", result.stdout)
                self.assertIn("GHCR publication is unaffected", message)
            else:
                self.assertNotIn("::warning::", result.stdout)
            return calls.read_text().splitlines()

    def test_partial_or_blank_credentials_do_nothing(self):
        for user, token in [(None, None), ("user", None), (None, "token"), (" ", "token"), ("user", "\t")]:
            with self.subTest(user=user, token=token):
                self.assertEqual(self.mirror(username=user, token=token, installed=False), [])

    def test_login_failure_stops_before_install_or_copy(self):
        for i, registry in enumerate(LOGIN):
            with self.subTest(registry=registry):
                self.assertEqual(self.mirror(fail=registry, installed=False), LOGIN[: i + 1])

    def test_install_only_when_missing_and_stop_on_failure(self):
        install = ["sudo apt-get update", "sudo apt-get install -y skopeo"]
        for i, command in enumerate(install):
            with self.subTest(command=command):
                self.assertEqual(self.mirror(fail=command, installed=False), LOGIN + install[: i + 1])
        self.assertEqual(self.mirror(installed=False), LOGIN + install + [COPY])

    def test_copy_only_after_both_logins_and_failure_is_nonblocking(self):
        self.assertEqual(self.mirror(), LOGIN + [COPY])
        self.assertEqual(self.mirror(fail=COPY), LOGIN + [COPY])
