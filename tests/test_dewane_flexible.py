"""Integration test to verify the flexible dewane_eval function works correctly."""

from octp_pp import _octp_pp as _core


def test_dewane_eval_2_limits_10_coeffs():
    """Test dewane_eval with 2 limits (1 segment) and 10 coefficients."""
    limits = [0.0, 10.0]
    coeffs = [1.0, 0.1, 0.01, 0.001, 0.0001, 0.00001, 0.0, 0.0, 0.0, 0.0]
    molarity = [1.0, 5.0, 9.0]
    result = _core.dewane_eval(molarity, limits, coeffs)
    assert len(result) == 3


def test_dewane_eval_3_limits_20_coeffs():
    """Test dewane_eval with 3 limits (2 segments) and 20 coefficients."""
    limits = [0.0, 5.0, 10.0]
    coeffs = [1.0, 0.1, 0.01, 0.001, 0.0001, 0.00001, 0.0, 0.0, 0.0, 0.0] * 2
    molarity = [1.0, 5.0, 9.0]
    result = _core.dewane_eval(molarity, limits, coeffs)
    assert len(result) == 3


def test_dewane_eval_4_limits_30_coeffs():
    """Test dewane_eval with 4 limits (3 segments) and 30 coefficients."""
    limits = [0.0, 3.0, 6.0, 10.0]
    coeffs = [1.0, 0.1, 0.01, 0.001, 0.0001, 0.00001, 0.0, 0.0, 0.0, 0.0] * 3
    molarity = [1.0, 4.0, 8.0]
    result = _core.dewane_eval(molarity, limits, coeffs)
    assert len(result) == 3


def test_dewane_eval_5_limits_40_coeffs():
    """Test dewane_eval with 5 limits (4 segments) and 40 coefficients (original case)."""
    limits = [0.0, 2.0, 5.0, 7.0, 10.0]
    coeffs = [1.0, 0.1, 0.01, 0.001, 0.0001, 0.00001, 0.0, 0.0, 0.0, 0.0] * 4
    molarity = [1.0, 3.0, 6.0, 9.0]
    result = _core.dewane_eval(molarity, limits, coeffs)
    assert len(result) == 4


def test_dewane_eval_wrong_coeff_count():
    """Test that dewane_eval raises error with wrong coefficient count."""
    limits = [0.0, 5.0, 10.0]  # 3 limits -> need 20 coeffs
    coeffs = [1.0] * 30  # Wrong: 30 instead of 20
    try:
        _core.dewane_eval([1.0], limits, coeffs)
        assert False, "Should have raised ValueError"
    except ValueError as e:
        assert "coeffs must have exactly" in str(e)
        assert "20" in str(e)
        assert "2 segments" in str(e)


def test_dewane_eval_1_limit_fails():
    """Test that dewane_eval raises error with only 1 limit."""
    limits = [0.0]
    coeffs = []
    try:
        _core.dewane_eval([1.0], limits, coeffs)
        assert False, "Should have raised ValueError"
    except ValueError as e:
        assert "at least 2 values" in str(e)


def test_dewane_eval_0_limits_fails():
    """Test that dewane_eval raises error with 0 limits."""
    limits = []
    coeffs = []
    try:
        _core.dewane_eval([1.0], limits, coeffs)
        assert False, "Should have raised ValueError"
    except ValueError as e:
        assert "at least 2 values" in str(e)


def test_dewane_eval_molarity_outside_bounds():
    """Test that dewane_eval raises error when molarity is outside bounds."""
    limits = [0.0, 10.0]
    coeffs = [1.0] * 10
    try:
        _core.dewane_eval([15.0], limits, coeffs)
        assert False, "Should have raised ValueError"
    except ValueError as e:
        assert "outside Dewane bounds" in str(e)
