"""Outcome cells for continuous quantities (Section 4.1).

"Continuous quantities such as landing positions fall into eight cells bounded
by octiles of recorded training values, and an extra cell holds unreadable
videos."  Edges are computed ONCE before training from the recorded training
videos of each family (scripts/05_build_readouts.py) and stored in
``$DATA_ROOT/readouts/<family>_edges.json``.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np


def octile_edges(values) -> list[float]:
    v = np.asarray([x for x in values if x is not None and np.isfinite(x)], float)
    return np.quantile(v, np.linspace(0, 1, 9)[1:-1]).tolist()  # 7 inner edges -> 8 cells


def circular_octile_edges(angles) -> dict:
    """Octiles of angles after rotating so the largest gap is the cut point."""
    a = np.mod(np.asarray([x for x in angles if x is not None], float), 2 * np.pi)
    s = np.sort(a)
    gaps = np.diff(np.r_[s, s[0] + 2 * np.pi])
    cut = s[(np.argmax(gaps) + 1) % len(s)]
    rot = np.mod(a - cut, 2 * np.pi)
    return {"cut": float(cut), "edges": octile_edges(rot)}


def to_cell(value, edges) -> int:
    return int(np.searchsorted(np.asarray(edges), value, side="right"))


def to_circular_cell(angle, spec) -> int:
    return to_cell(np.mod(angle - spec["cut"], 2 * np.pi), spec["edges"])


def save_edges(path, edges):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(edges, indent=2))


def load_edges(path):
    return json.loads(Path(path).read_text())
