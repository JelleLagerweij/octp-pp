"""Unit tests for octp_pp main module."""
from pathlib import Path

import octp_pp as octp
import pytest
import si_units as si

DATA_DIR = Path(__file__).parent.parent / "examples" / "data"


@pytest.mark.skipif(not DATA_DIR.exists(), reason="Test data directory not found")
@pytest.mark.parametrize("plotting", [False, True])
def test_pp_octp_initialization(plotting):
    """PP_OCTP can be initialized with the test data, with and without plots."""
    pp = octp.PP_OCTP(DATA_DIR, ["run_1"], groups=["wat"], dt=2 * si.FEMTO * si.SECOND,
                      plotting=plotting)
    assert pp.f_file == [DATA_DIR / "run_1"]
    assert pp.plotting is plotting
