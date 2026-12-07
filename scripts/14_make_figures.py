"""Stage 14 - render quantitative and qualitative figures from records and saved evaluation videos.

    python scripts/14_make_figures.py --records $SIBPO_OUT/records --cells $SIBPO_OUT/tables/cells.csv --out $SIBPO_OUT/figures
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sibpo.analysis.figures import main as figures_main  # noqa: E402

if __name__ == "__main__":
    figures_main()
