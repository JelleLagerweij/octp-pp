"""Unit tests for octp_pp.helpers module."""
import numpy as np
import pytest

from octp_pp.helpers import (
    load_constants,
    export_constants,
    mass_fraction_to_molality,
    molality_to_mass_fraction,
    mole_fraction_to_molality,
    molality_to_mole_fraction,
    MOLECULAR_WEIGHTS,
    ION_CHARGES,
    DELTA_HOP,
    Q_BACK,
    REACTION_SITES,
)


def test_load_constants():
    """Test that constants load correctly from bundled JSONL."""
    load_constants()
    assert "NAOH" in MOLECULAR_WEIGHTS
    assert "NASCN" in MOLECULAR_WEIGHTS
    assert "WAT" in MOLECULAR_WEIGHTS
    assert "KOH" in MOLECULAR_WEIGHTS
    assert DELTA_HOP > 0


def test_export_constants():
    """Test that constants can be exported to a file."""
    import tempfile
    import os
    with tempfile.TemporaryDirectory() as tmpdir:
        path = export_constants(dest=tmpdir)
        assert os.path.exists(path)
        assert path.name == "constants.jsonl"


def test_mass_fraction_to_molality_scalar():
    """Test mass fraction to molality conversion with scalar input."""
    result = mass_fraction_to_molality(np.array([0.1]), "NAOH")
    assert isinstance(result, (float, np.ndarray))
    assert result[0] > 0


def test_molality_to_mass_fraction_scalar():
    """Test molality to mass fraction conversion with scalar input."""
    result = molality_to_mass_fraction(np.array([1.0]), "NAOH")
    assert 0 < result[0] < 1


def test_conversion_roundtrip_mass_fraction():
    """Test that mass_fraction <-> molality conversions are consistent."""
    mf = 0.05
    mol = mass_fraction_to_molality(np.array([mf]), "NAOH")
    mf_back = molality_to_mass_fraction(mol, "NAOH")
    assert abs(mf - mf_back[0]) < 1e-10


def test_conversion_roundtrip_mole_fraction():
    """Test that mole_fraction <-> molality conversions are consistent."""
    x = 0.1
    mol = mole_fraction_to_molality(np.array([x]), "WAT")
    x_back = molality_to_mole_fraction(mol, "WAT")
    assert abs(x - x_back[0]) < 1e-10
