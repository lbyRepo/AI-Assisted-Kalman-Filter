"""Make src/ and verification/scripts importable for verification tests."""
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
for p in (ROOT / "src", ROOT / "verification" / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
