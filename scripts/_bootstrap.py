"""Self-locating sys.path fixer. Imported by every script in scripts/.

The zip's outer folder is also named `substrate`, so Windows extraction can
leave the *package* at either of these spots:

    <proj>/substrate/__init__.py                 (flat, intended)
    <proj>/substrate/substrate/__init__.py       (double-nested, common)

Instead of assuming, we walk up from here and from the CWD, and put whichever
parent actually contains the package onto sys.path. Exits with a readable
message if it can't find it at all.
"""
import os
import sys


def _candidates():
    seen = set()
    for start in (os.path.dirname(os.path.abspath(__file__)), os.getcwd()):
        d = os.path.abspath(start)
        for _ in range(6):
            if d not in seen:
                seen.add(d)
                yield d
            parent = os.path.dirname(d)
            if parent == d:
                break
            d = parent


def _fix() -> bool:
    for d in _candidates():
        # flat layout: <d>/substrate is the package
        if os.path.isfile(os.path.join(d, "substrate", "__init__.py")):
            if d not in sys.path:
                sys.path.insert(0, d)
            return True
        # double-nested: <d>/substrate/substrate is the package
        if os.path.isfile(os.path.join(d, "substrate", "substrate", "__init__.py")):
            p = os.path.join(d, "substrate")
            if p not in sys.path:
                sys.path.insert(0, p)
            return True
    return False


if not _fix():
    sys.stderr.write(
        "ERROR: could not locate the 'substrate' package from: "
        + os.getcwd() + "\n"
        "Expected one of:\n"
        "  <proj>\\substrate\\__init__.py\n"
        "  <proj>\\substrate\\substrate\\__init__.py\n"
        "Re-extract substrate.zip so the folder that contains __init__.py,\n"
        "config.py, model.py ... sits at <proj>\\substrate\\\n")
    sys.exit(2)
