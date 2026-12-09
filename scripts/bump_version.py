#!/usr/bin/env python3
"""Set the package version everywhere it is hardcoded.

Usage:
    python scripts/bump_version.py X.Y.Z [--dry-run]

Updates:
  - ``__version__`` in opensoundscape/__init__.py (the single source of truth;
    pyproject.toml and docs/conf.py read it from there)
  - the ``opensoundscape==X.Y.Z`` pins in the Colab install cells of
    docs/tutorials/*.ipynb

Files are edited as text (not re-serialized as JSON) so notebook formatting is
preserved. Does not touch uv.lock, CHANGELOG.md, or anything else.
"""

import argparse
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
INIT = ROOT / "opensoundscape" / "__init__.py"
NOTEBOOKS = sorted((ROOT / "docs" / "tutorials").glob("*.ipynb"))

VERSION_RE = r"\d+\.\d+\.\d+(?:(?:a|b|rc)\d+|\.post\d+|\.dev\d+)?"
INIT_PATTERN = re.compile(r'(__version__\s*=\s*")[^"]+(")')
# matches opensoundscape==0.13.3 inside plain or JSON-escaped (\") strings
PIN_PATTERN = re.compile(r"(opensoundscape==)" + VERSION_RE)


def update_file(path, pattern, replacement, dry_run):
    """Apply regex substitution to file; return number of replacements"""
    text = path.read_text(encoding="utf-8")
    new_text, n = pattern.subn(replacement, text)
    if n and new_text != text and not dry_run:
        path.write_text(new_text, encoding="utf-8")
    return n if new_text != text else 0


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("version", help="new version, e.g. 0.14.0 (no leading 'v')")
    parser.add_argument("--dry-run", action="store_true", help="report only")
    args = parser.parse_args()

    if not re.fullmatch(VERSION_RE, args.version):
        sys.exit(f"Invalid version {args.version!r}; expected e.g. 0.14.0 or 0.14.0rc1")

    verb = "Would update" if args.dry_run else "Updated"

    if not INIT_PATTERN.search(INIT.read_text(encoding="utf-8")):
        sys.exit(f"Could not find __version__ in {INIT}")
    update_file(INIT, INIT_PATTERN, rf"\g<1>{args.version}\g<2>", args.dry_run)
    print(f"{verb} {INIT.relative_to(ROOT)}")

    for nb in NOTEBOOKS:
        n = update_file(nb, PIN_PATTERN, rf"\g<1>{args.version}", args.dry_run)
        if n:
            print(f"{verb} {nb.relative_to(ROOT)} ({n} pin{'s' * (n != 1)})")

    print(
        "\nRemaining manual steps: update CHANGELOG.md, run `uv lock`, "
        "re-run tutorials (see docs/installation/contributors.md)."
    )


if __name__ == "__main__":
    main()
