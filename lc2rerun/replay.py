"""Gate R0 replay: recompute every manifest cell from the stored artifacts with its legacy rule and print PASS/FAIL.

    cd ~/ws_xloc/lc2pp/rerun_20261017
    CUDA_VISIBLE_DEVICES= nice -n 19 python3 -m lc2rerun.replay [--manifest PATH] [--only REGEX] [--json OUT]
                                                                 [--root name=path ...] [-q]

Outcomes per entry:
  PASS / FAIL   reproducible and reproducible_legacy_rule entries (FAIL blocks the gate; a missing artifact or a
                reader/rule error is a FAIL as well, so deleted files are noticed)
  INFO          not_reproducible entries that still name an artifact and a rule: the value the file gives is
                printed next to the manuscript value; never blocks
  SKIP          not_reproducible entries without an artifact, and not_in_scope entries
Comparison: an int in `expected` must equal the rounded value; a float must equal it after rounding to the
entry's decimals (format(x, '.{d}f'), i.e. how the values were printed); '--' expects None (nothing returned);
'any' is reported only. Exit code 0 when nothing blocks, 4 (EXIT_GATE) otherwise.

The logic lives in evaluate/legacy.py (run_manifest, compare), so the R0 gate binding covers it; regress/gates.py
(run_gate('R0')) calls legacy.run_manifest() and writes the report with save_atomic. This wrapper writes nothing
unless --json is given.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Optional, Sequence

from lc2rerun import api as A
from lc2rerun.evaluate.legacy import (BLOCKING, MANIFEST, compare, compute_entry, roots_from_cfg,  # noqa: F401
                                      run_entry, run_manifest)


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description='Gate R0: replay stored artifacts with legacy rules')
    ap.add_argument('--manifest', type=Path, default=MANIFEST)
    ap.add_argument('--only', default=None, help='regex on entry ids')
    ap.add_argument('--json', type=Path, default=None, help='write the full report here')
    ap.add_argument('--root', action='append', default=[], help='override a manifest root: name=path')
    ap.add_argument('-q', '--quiet', action='store_true')
    a = ap.parse_args(argv)
    roots = dict(kv.split('=', 1) for kv in a.root)
    rep = run_manifest(a.manifest, roots, a.only, verbose=not a.quiet)
    if a.json:
        a.json.parent.mkdir(parents=True, exist_ok=True)
        tmp = a.json.with_name(a.json.name + '.tmp')
        tmp.write_text(json.dumps(rep, indent=1, default=str))
        tmp.replace(a.json)
    return A.EXIT_OK if rep['passed'] else A.EXIT_GATE


if __name__ == '__main__':
    sys.exit(main())
