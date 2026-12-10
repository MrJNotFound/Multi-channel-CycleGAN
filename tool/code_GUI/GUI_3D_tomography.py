"""Compatibility entry point for the original GUI script and module name."""

from pathlib import Path
import sys

if not __package__:
    package_dir = Path(__file__).resolve().parent
    sys.path.insert(0, str(package_dir.parent))
    __package__ = package_dir.name

from .ui.main_window import MainWindow, main


if __name__ == "__main__":
    raise SystemExit(main())
