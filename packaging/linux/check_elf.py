"""Check the target machine and required glibc versions of every bundled ELF."""

import argparse
from pathlib import Path
import re
import subprocess

MACHINES = {"x64": 62, "arm64": 183}
VERSION = re.compile(r"\bName:\s+GLIBC_(\d+(?:\.\d+)+)\b")


def check_bundle(bundle: Path, arch: str) -> None:
    checked = 0
    latest = (0,)
    issues = []
    for path in sorted(bundle.rglob("*")):
        if not path.is_file() or path.is_symlink():
            continue
        with path.open("rb") as binary:
            header = binary.read(20)
        if not header.startswith(b"\x7fELF"):
            continue
        checked += 1
        if (
            len(header) != 20
            or header[4:6] != b"\x02\x01"
            or int.from_bytes(header[18:20], "little") != MACHINES[arch]
        ):
            issues.append(f"{path.relative_to(bundle)}: unexpected ELF target")
        report = subprocess.check_output(
            ["readelf", "--version-info", "--wide", str(path)], text=True
        )
        needs = report.partition("Version needs section")[2]
        versions = [
            tuple(map(int, version.split("."))) for version in VERSION.findall(needs)
        ]
        if versions:
            required = max(versions)
            latest = max(latest, required)
            if required > (2, 28):
                issues.append(
                    f"{path.relative_to(bundle)}: needs GLIBC_{'.'.join(map(str, required))}"
                )
        if "Name: GLIBC_PRIVATE" in needs:
            issues.append(
                f"{path.relative_to(bundle)}: requires a private glibc symbol"
            )
    if issues:
        raise SystemExit("\n".join(issues))
    if not checked:
        raise SystemExit(f"No ELF binaries found in {bundle}")
    print(
        f"Checked {checked} {arch} ELFs; maximum required glibc version is {'.'.join(map(str, latest))}"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("arch", choices=MACHINES)
    args = parser.parse_args()
    check_bundle(args.bundle, args.arch)
