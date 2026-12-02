"""Antimony export: rate laws written out, and (if Tellurium is installed) the
exported text loads in Tellurium with exactly our propensities."""

from pathlib import Path

import numpy as np
import pytest

from noisecheck import load, to_antimony

EXAMPLE = load((Path(__file__).parent.parent / "examples" / "assignment_example.txt").read_text())


def test_rate_laws_written_out():
    text = to_antimony(EXAMPLE)
    assert "J1: A + B -> C; k1*A*B;" in text
    assert "J3: 2 A -> D; k3*A*(A-1)/2;" in text
    assert "J4:  -> A; k4;" in text
    assert "J6: $X -> A; k6*X;" in text


def test_loads_in_tellurium_with_same_propensities():
    te = pytest.importorskip("tellurium")
    r = te.loada(to_antimony(EXAMPLE))
    assert r.getBoundarySpeciesIds() == ["X"]
    assert np.allclose(r.getReactionRates(), EXAMPLE.propensities(EXAMPLE.initial_vector()))
