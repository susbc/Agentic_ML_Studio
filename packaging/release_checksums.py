"""Verify all expected native packages and generate SHA256SUMS.txt."""

from hashlib import file_digest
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


if __name__ == "__main__":
    main(Path(sys.argv[1]))
