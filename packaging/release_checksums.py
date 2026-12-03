"""Generate release checksums and verify the uploaded draft against them."""

import argparse
from hashlib import file_digest
import json
from pathlib import Path
import sys


def main(directory: Path) -> None:
    root = Path(__file__).resolve().parents[1]
    version = (root / "VERSION").read_text(encoding="utf-8").strip()
    suffixes = (
        "windows-x64.exe",
        "linux-x64.deb",
        "linux-arm64.deb",
        "macos-x64.dmg",
        "macos-arm64.dmg",
    )
    expected = {f"agentic-ml-studio-{version}-{suffix}" for suffix in suffixes}
    actual = {
        asset.name for asset in directory.iterdir() if asset.name != "SHA256SUMS.txt"
    }
    if actual != expected:
        raise SystemExit(
            f"Release assets mismatch; missing: {sorted(expected - actual)}, unexpected: {sorted(actual - expected)}"
        )
    checksum_rows = []
    for name in sorted(expected):
        path = directory / name
        if not path.is_file() or path.stat().st_size == 0:
            raise SystemExit(f"Missing or empty release asset: {name}")
        with path.open("rb") as file:
            checksum_rows.append(f"{file_digest(file, 'sha256').hexdigest()}  {name}\n")
    (directory / "SHA256SUMS.txt").write_text("".join(checksum_rows), encoding="utf-8")


def verify_draft(directory: Path) -> None:
    draft = json.load(sys.stdin)
    if draft["draft"] is not True:
        raise SystemExit("Release asset verification requires a draft.")

    manifest = directory / "SHA256SUMS.txt"
    expected = {}
    for row in manifest.read_text(encoding="utf-8").splitlines():
        digest, name = row.split("  ", maxsplit=1)
        expected[name] = f"sha256:{digest}"
    with manifest.open("rb") as file:
        expected[manifest.name] = f"sha256:{file_digest(file, 'sha256').hexdigest()}"

    assets = draft["assets"]
    actual = {
        asset["name"]: asset.get("digest")
        for asset in assets
        if asset["state"] == "uploaded"
    }
    if len(actual) != len(assets) or actual != expected:
        raise SystemExit("Draft assets do not match the verified release checksums.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--verify-draft", action="store_true")
    args = parser.parse_args()
    if args.verify_draft:
        verify_draft(args.directory)
    else:
        main(args.directory)
