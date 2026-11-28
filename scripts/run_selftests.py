# -*- coding: utf-8 -*-
"""Run the available self-tests from the repository root.

Default: core model + Q sweep + probe.  Use --all to also try the
Howe/MPT/Alpha/Doak3M/Suite self-tests (some may need proprietary/large data).
"""
import argparse
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

CORE = [
    ("Model core", ["Model/model_core.py", "--selftest"]),
    ("Model GUI", ["Model/model_gui.py", "--selftest"]),
    ("Q sweep core", ["Model/q_sweep_core.py"]),
    ("Q sweep GUI", ["Model/q_sweep_gui.py", "--selftest"]),
    ("Claire figures", ["Model/claire_figs.py", "--selftest"]),
    ("Depth maps", ["Model/depth_maps.py", "--selftest"]),
    ("Claire DU", ["Model/claire_DU.py", "--selftest"]),
]

EXTRA = [
    ("MPT 2D", ["MPT/mpt_gui.py", "--selftest"]),
    ("MPT 3D", ["MPT/mpt3d_gui.py", "--selftest"]),
    ("Alpha", ["Alpha/alpha_gui.py", "--selftest"]),
    ("Doak3M", ["Doak3M/doak_gui.py", "--selftest"]),
    ("Suite", ["Suite/suite_app.py", "--selftest"]),
]


def run(name, args):
    cmd = [sys.executable] + args
    print("\n== %s ==" % name)
    print("  " + " ".join(cmd))
    try:
        p = subprocess.run(cmd, cwd=ROOT, capture_output=True,
                           timeout=300)
    except Exception as e:
        print("  FAIL (%s)" % e)
        return False
    raw = (p.stdout or b"") + (p.stderr or b"")
    out = raw.decode("utf-8", errors="replace")
    tail = "\n".join(out.strip().splitlines()[-12:])
    print("  " + (tail.replace("\n", "\n  ") if tail else "(no output)"))
    ok = p.returncode == 0
    print("  %s (exit %d)" % ("PASS" if ok else "FAIL", p.returncode))
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--all", action="store_true",
                    help="also run Howe/MPT/Alpha/Doak3M/Suite tests")
    args = ap.parse_args()
    checks = CORE + (EXTRA if args.all else [])
    results = []
    for name, argv in checks:
        results.append((name, run(name, argv)))
    print("\n" + "=" * 60)
    for name, ok in results:
        print("  %-18s %s" % (name, "PASS" if ok else "FAIL"))
    bad = [n for n, ok in results if not ok]
    if bad:
        print("\nFailed: " + ", ".join(bad))
        return 1
    print("\nAll selected self-tests passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
