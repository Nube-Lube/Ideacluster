"""--resume for the interactive scripts: re-run with last time's flags.

Every successful argument parse saves the command line to
<repo>/.last_run/<script>.json (with the working directory it was given in).
`--resume` loads it; any other flags passed alongside are appended after the
saved ones, so they override (argparse keeps the last value):

    python scripts/chat.py --resume                       # exactly as last time
    python scripts/chat.py --resume --temperature 0.3     # same, one change

On/off flags (--hide-think, --selftest) can be added this way but not removed;
run without --resume to drop one.
"""
from __future__ import annotations

import json
import os
import shlex
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
STATE_DIR = os.path.join(ROOT, ".last_run")


def parse_with_resume(ap, script: str):
    ap.add_argument("--resume", action="store_true",
                    help="re-run with the flags from the last run of this script "
                         "(flags given alongside override them)")
    argv = sys.argv[1:]
    state = os.path.join(STATE_DIR, f"{script}.json")
    if "--resume" in argv:
        try:
            with open(state, encoding="utf-8") as f:
                saved = json.load(f)
        except (OSError, json.JSONDecodeError):
            sys.exit(f"[resume] no previous run of {script}.py recorded "
                     f"({os.path.relpath(state)}); run it once with flags first")
        extra = [a for a in argv if a != "--resume"]
        argv = list(saved["argv"]) + extra
        # Relative paths (configs/..., ckpts/...) were given relative to that cwd.
        cwd = saved.get("cwd")
        if cwd and os.path.isdir(cwd) and os.path.abspath(cwd) != os.getcwd():
            os.chdir(cwd)
            print(f"[resume] cd {cwd}")
        print(f"[resume] python scripts/{script}.py {shlex.join(argv)}")
    args = ap.parse_args(argv)
    try:
        os.makedirs(STATE_DIR, exist_ok=True)
        tmp = state + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump({"argv": argv, "cwd": os.getcwd()}, f, indent=1)
        os.replace(tmp, state)
    except OSError as e:                 # read-only checkout etc.: not fatal
        print(f"[resume] could not record this run's flags: {e}")
    return args
