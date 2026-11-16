"""Command-line entry point: ``python stereogen.py {install,doctor,run} ...``."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "StereoGenRig" / "Content" / "Python"))

from stereogen_rig.cli import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
