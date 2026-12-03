"""Build an ad-hoc validation image or a Developer ID notarized distribution."""

import base64
from contextlib import contextmanager
import json
import os
from pathlib import Path
import re
import secrets
import signal
import subprocess
import sys
import tempfile


SECRET_NAMES = (
    "APPLE_DEVELOPER_ID_P12_BASE64",
    "APPLE_DEVELOPER_ID_P12_PASSWORD",
    "APPLE_NOTARY_KEY_BASE64",
    "APPLE_NOTARY_KEY_ID",
    "APPLE_NOTARY_ISSUER_ID",
)
THIN_MAGIC = {b"\xfe\xed\xfa\xce", b"\xce\xfa\xed\xfe", b"\xfe\xed\xfa\xcf", b"\xcf\xfa\xed\xfe"}
FAT_MAGIC = {b"\xca\xfe\xba\xbe", b"\xbe\xba\xfe\xca", b"\xca\xfe\xba\xbf", b"\xbf\xba\xfe\xca"}
NESTED_BUNDLES = {".app", ".appex", ".bundle", ".plugin", ".xpc"}


class SigningError(RuntimeError):
    """A failure that can be reported without including private arguments."""


def security(operation, *arguments):
    result = subprocess.run(
        ["/usr/bin/security", operation, *arguments], capture_output=True, text=True
    )
    if result.returncode:
        raise SigningError(f"Keychain operation `{operation}` failed (exit {result.returncode}).")
    return result.stdout


def write_private_file(path, value, name):
    try:
        decoded = base64.b64decode("".join(value.split()), validate=True)
    except ValueError as exc:
        raise SigningError(f"{name} must be valid base64.") from exc
    with os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb") as file:
        file.write(decoded)


@contextmanager
def signing_credentials(workdir, settings):
    missing = [name for name in SECRET_NAMES if not settings[name].strip()]
    if missing:
        raise SigningError("Developer ID signing requires " + ", ".join(missing) + ".")

    with tempfile.TemporaryDirectory(prefix="signing-", dir=workdir) as private_dir:
        private = Path(private_dir)
        cert = private / "developer.p12"
        key = private / "notary.p8"
        keychain = private / "release.keychain-db"
        write_private_file(cert, settings["APPLE_DEVELOPER_ID_P12_BASE64"], SECRET_NAMES[0])
        write_private_file(key, settings["APPLE_NOTARY_KEY_BASE64"], SECRET_NAMES[2])
        password = secrets.token_urlsafe(32)
        try:
            security("create-keychain", "-p", password, keychain)
            security("set-keychain-settings", "-lut", "3600", keychain)
            security("unlock-keychain", "-p", password, keychain)
            security(
                "import", cert, "-f", "pkcs12", "-P", settings["APPLE_DEVELOPER_ID_P12_PASSWORD"],
                "-k", keychain, "-T", "/usr/bin/codesign", "-x",
            )
            cert.unlink()
            security(
                "set-key-partition-list", "-S", "apple-tool:,apple:,codesign:", "-s",
                "-k", password, keychain,
            )
            identities = re.findall(
                r'^\s*\d+\)\s+([A-Fa-f0-9]{40})\s+"Developer ID Application:',
                security("find-identity", "-v", "-p", "codesigning", keychain),
                flags=re.MULTILINE,
            )
            if len(identities) != 1:
                raise SigningError("The PKCS#12 must contain one valid Developer ID Application identity.")
            yield (
                identities[0], keychain,
                ["--key", key, "--key-id", settings["APPLE_NOTARY_KEY_ID"],
                 "--issuer", settings["APPLE_NOTARY_ISSUER_ID"]],
            )
        finally:
            if keychain.exists():
                security("delete-keychain", keychain)


def is_macho(path):
    with path.open("rb") as file:
        magic = file.read(4)
    if magic in THIN_MAGIC:
        return True
    if magic in FAT_MAGIC:
        # Java class files also start with CAFEBABE.
        return subprocess.check_output(["/usr/bin/file", "-b", path], text=True).startswith("Mach-O")
    return False


def sign_app(app, signing_options):
    native = []
    bundles = []
    for directory, directories, files in os.walk(app, followlinks=False):
        parent = Path(directory)
        directories[:] = sorted(name for name in directories if not (parent / name).is_symlink())
        for name in directories:
            path = parent / name
            versions = path / "Versions"
            if path.suffix == ".framework" and versions.is_symlink():
                raise SigningError(f"Unexpected symlink in framework layout: {versions}")
            if path.suffix == ".framework" and versions.is_dir():
                for version in sorted(versions.iterdir()):
                    if version.is_dir() and not version.is_symlink():
                        bundles.append((path, ["--bundle-version", version.name]))
            elif path.suffix == ".framework" or (
                path.suffix in NESTED_BUNDLES and (path / "Contents" / "Info.plist").is_file()
            ):
                bundles.append((path, []))
        for name in sorted(files):
            path = parent / name
            if not path.is_symlink() and path.is_file() and is_macho(path):
                native.append(path)
    command = ["/usr/bin/codesign", *signing_options, "--options", "runtime"]
    for path in native:
        subprocess.run([*command, path], check=True)
    for path, options in sorted(bundles, key=lambda item: len(item[0].parts), reverse=True):
        subprocess.run([*command, *options, path], check=True)
    subprocess.run([*command, app], check=True)
    subprocess.run(["/usr/bin/codesign", "--verify", "--deep", "--strict", app], check=True)


def create_image(app, image):
    subprocess.run(
        ["/usr/bin/hdiutil", "create", "-quiet", "-format", "UDZO", "-fs", "HFS+",
         "-volname", "Agentic ML Studio", "-srcfolder", app.parent, image],
        check=True,
    )


def notarize_image(image, authentication):
    result = subprocess.run(
        ["/usr/bin/xcrun", "notarytool", "submit", image, *authentication,
         "--wait", "--timeout", "30m", "--output-format", "json"],
        capture_output=True, text=True,
    )
    try:
        details = json.loads(result.stdout)
    except ValueError as exc:
        raise SigningError(f"Apple notarization did not return a result (exit {result.returncode}).") from exc
    submission = details.get("id") if isinstance(details, dict) else None
    if result.returncode or not isinstance(details, dict) or details.get("status") != "Accepted":
        if isinstance(submission, str) and re.fullmatch(r"[A-Fa-f0-9-]{36}", submission):
            log = subprocess.run(
                ["/usr/bin/xcrun", "notarytool", "log", submission, *authentication],
                capture_output=True, text=True,
            )
            if log.returncode == 0:
                try:
                    issues = json.loads(log.stdout).get("issues") or []
                except (ValueError, AttributeError):
                    issues = []
                for issue in issues:
                    if isinstance(issue, dict):
                        print(f"{issue.get('path', '')} {issue.get('message', '')}", file=sys.stderr)
        raise SigningError("Apple did not accept the macOS disk image for notarization.")
    subprocess.run(["/usr/bin/xcrun", "stapler", "staple", "-q", image], check=True)
    subprocess.run(["/usr/bin/xcrun", "stapler", "validate", "-q", image], check=True)


def main(app, image):
    required = os.getenv("DESKTOP_SIGNING_REQUIRED", "false") or "false"
    settings = {name: os.environ.pop(name, "") for name in SECRET_NAMES}
    if required == "false":
        subprocess.run(
            ["/usr/bin/codesign", "--force", "--deep", "--sign", "-", "--all-architectures",
             "--timestamp=none", app],
            check=True,
        )
        create_image(app, image)
    elif required == "true":
        with signing_credentials(image.parent, settings) as (identity, keychain, authentication):
            options = ["--force", "--sign", identity, "--keychain", keychain, "--timestamp"]
            sign_app(app, options)
            create_image(app, image)
            subprocess.run(
                ["/usr/bin/codesign", *options, "--identifier",
                 "com.susuancode.agentic-ml-studio.disk-image", image],
                check=True,
            )
            subprocess.run(["/usr/bin/codesign", "--verify", "--strict", image], check=True)
            notarize_image(image, authentication)
            subprocess.run(["/usr/bin/codesign", "--verify", "--strict", image], check=True)
    else:
        raise SigningError("DESKTOP_SIGNING_REQUIRED must be true or false.")


def terminate(signum, _frame):
    raise SystemExit(128 + signum)


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, terminate)
    try:
        main(Path(sys.argv[1]), Path(sys.argv[2]))
    except SigningError as exc:
        raise SystemExit(str(exc)) from None
    except subprocess.CalledProcessError as exc:
        raise SystemExit(f"macOS packaging command failed (exit {exc.returncode}).") from None
