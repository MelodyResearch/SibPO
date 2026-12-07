"""Stage 13 - compute all paper tables (CSV, Markdown, LaTeX), bootstrap intervals, and diagnostics.

    python scripts/13_make_tables.py                              # records of this pipeline
    python scripts/13_make_tables.py --records <dir> --out <dir>  # custom records directory
"""
import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sibpo.analysis.tables import main as tables_main  # noqa: E402

if __name__ == "__main__":
    out_root = Path(os.environ.get("SIBPO_OUT", "outputs"))
    ap = argparse.ArgumentParser()
    ap.add_argument("--records", nargs="+", default=[str(out_root / "records")])
    ap.add_argument("--out", default=str(out_root / "tables"))
    ap.add_argument("--paw_threshold", default="0.8")
    a = ap.parse_args()
    tables_main(["--records", *a.records, "--out", a.out, "--paw_threshold", a.paw_threshold])
    try:
        th = subprocess.run([sys.executable, str(ROOT / "scripts" / "theory_tables.py")], capture_output=True, text=True, check=True).stdout
        (Path(a.out) / "theory.txt").write_text(th)
    except Exception:
        pass
