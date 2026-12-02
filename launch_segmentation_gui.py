"""Launch the combined segmentation window, including by double-click on Windows."""

from pathlib import Path
import subprocess
import sys


def launch(initial_tab="viewer"):
    if sys.platform == "win32" and sys.prefix == sys.base_prefix:
        name = "pythonw.exe" if Path(sys.executable).stem.lower() == "pythonw" else "python.exe"
        interpreter = Path(__file__).resolve().parent / ".venv" / "Scripts" / name
        if interpreter.is_file():
            sys.exit(subprocess.call([str(interpreter), str(Path(sys.argv[0]).resolve()), *sys.argv[1:]]))

    from gui.segmentation_app import main
    main(initial_tab)


if __name__ == "__main__":
    launch()
