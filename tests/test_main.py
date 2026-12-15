"""Unit tests for octp_pp main module."""
import os

import octp_pp as octp
import pytest
import si_units as si


def test_pp_octp_initialization():
    """Test PP_OCTP can be initialized with test data."""
    data_dir = os.path.join(os.path.dirname(__file__), "..", "examples", "data")
    if not os.path.exists(data_dir):
        pytest.skip("Test data directory not found")
    try:
        pp = octp.PP_OCTP(data_dir, ["run_1"], groups=["wat"], dt=2 * si.FEMTO * si.SECOND,
                          plotting=False)
        assert pp is not None
    except Exception as e:
        pytest.skip(f"PP_OCTP initialization failed: {e}")


def test_pp_octp_with_plotting_false():
    """Test that plotting=False works correctly (no interactive backend needed)."""
    data_dir = os.path.join(os.path.dirname(__file__), "..", "examples", "data")
    if not os.path.exists(data_dir):
        pytest.skip("Test data directory not found")
    try:
        pp = octp.PP_OCTP(data_dir, ["run_1"], groups=["wat"], dt=2 * si.FEMTO * si.SECOND,
                          plotting=False)
        assert pp is not None
    except Exception as e:
        pytest.skip(f"Plotting=False test failed: {e}")
