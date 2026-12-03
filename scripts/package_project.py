"""Сборка архива для передачи проекта."""

from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "smz_experiment.zip"
FOLDERS = ("src/motion_blur", "tests", "configs", "docs", "notebooks", "splits", "validation", "scripts")
FILES = (
    "README.md", "pyproject.toml", "requirements.txt", ".gitignore", ".gitattributes",
    ".github/workflows/windows-check.yml",
)
DOCUMENTS = (
    "Саватеев_методика_после_замечаний.docx", "Эксперимент_протокол_и_реализация.docx",
)


def main() -> None:
    paths = [ROOT / name for name in FILES]
    paths.extend(ROOT / name for name in DOCUMENTS if (ROOT / name).is_file())
    for folder in FOLDERS:
        paths.extend(p for p in (ROOT / folder).rglob("*")
                     if p.is_file() and "__pycache__" not in p.parts
                     and p.suffix != ".cache" and p.name != "MESSAGE_TO_TEACHER.md"
                     and not p.name.startswith(".") and not p.is_relative_to(ROOT / "docs/archive"))
    with ZipFile(OUTPUT, "w", compression=ZIP_DEFLATED) as archive:
        for path in sorted(set(paths)):
            archive.write(path, path.relative_to(ROOT))
    with ZipFile(OUTPUT) as archive:
        assert archive.testzip() is None
        assert "src/motion_blur/cli.py" in archive.namelist()
        assert not any(name.startswith((".venv/", "artifacts/", "data/", "weights/")) for name in archive.namelist())
        print(f"{OUTPUT}: {len(archive.namelist())} files, {OUTPUT.stat().st_size:,} bytes")


if __name__ == "__main__":
    main()
