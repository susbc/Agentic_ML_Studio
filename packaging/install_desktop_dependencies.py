"""Install the pinned runtime subset consumed by the frozen Vue workbench."""

from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
# The desktop spec excludes Streamlit and the experimental knowledge modules.
EXCLUDED = {
    "streamlit",
    "altair",
    "neo4j",
    "faiss-cpu",
    "sentence-transformers",
    "sqlfluff",
    "pytest",
    "pytest-cov",
    "pytest-timeout",
    "bandit",
    "pip-audit",
}


def main() -> None:
    selected = []
    for line in (ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        name, _, version = line.partition("==")
        if name.split("[", 1)[0].strip().lower() not in EXCLUDED:
            # The Linux CPU wheel exposes the same Python package and avoids a CUDA runtime.
            if sys.platform == "linux" and name == "xgboost":
                line = f"xgboost-cpu=={version}"
            selected.append(line)

    with tempfile.TemporaryDirectory() as workdir:
        runtime = Path(workdir) / "desktop-runtime.txt"
        runtime.write_text("\n".join(selected) + "\n", encoding="utf-8")
        subprocess.run(
            [
                sys.executable,
                "-m",
                "pip",
                "install",
                "--only-binary=:all:",
                "-r",
                str(runtime),
                "-r",
                str(ROOT / "requirements-build.txt"),
            ],
            check=True,
        )
        subprocess.run([sys.executable, "-m", "pip", "check"], check=True)


if __name__ == "__main__":
    main()
