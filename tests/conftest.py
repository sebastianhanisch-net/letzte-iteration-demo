"""Gemeinsame Fixtures: die Mini-Instanz „Gerade oder Ungerade“, an der von Hand gerechnet wird (DEMO-PLAYBOOK §1b)."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


@pytest.fixture
def mini():
    """Matrix (was die Zeile an die Spalte zahlt): 1 bei gleicher Wahl, sonst -1. Start: Zeile (0,75; 0,25), Spalte (0,5; 0,5)."""
    return np.array([[1.0, -1.0], [-1.0, 1.0]]), np.array([0.75, 0.25]), np.array([0.5, 0.5])
