"""Fit errors of the MSD fits and the uncertainty in the results table."""
from pathlib import Path

import numpy as np
import pytest
import scipy.constants as co

import octp_pp as octp

DATA_DIR = Path(__file__).parent.parent / "examples" / "data"
GROUPS = ["wat", "Na", "OH", "SCN"]
IONS, CHARGES = ["Na", "OH", "SCN"], [1, -1, -1]


def _pp(n_runs, **kwargs):
    if not DATA_DIR.exists():
        pytest.skip("Test data directory not found")
    pp = octp.PP_OCTP(str(DATA_DIR), [f"run_{i}" for i in range(1, n_runs + 1)],
                      groups=GROUPS, dt=2, **kwargs)
    pp.filenames(diff_self="diffself.dat", diff_onsager="diffonsag.dat")
    pp.changefit(margin=0.1, min_window=12, max_window=45, max_error=0.08)
    pp.mandatory_properties()
    return pp


def _fitted(pp):
    pp.viscosity()
    pp.self_diffusivity(YH_correction=True)
    pp.self_diffusivity()
    pp.onsager_coeff()
    pp.electrical_conductivity(IONS, CHARGES, method="direct")
    pp.electrical_conductivity(IONS, CHARGES, method="nernst-einstein")
    pp.electrical_conductivity(IONS, CHARGES, method="nernst-einstein-YH")
    return pp


def test_diff_calculator_keeps_three_values_by_default():
    time = np.arange(1.0, 201.0)
    pp = octp.PP_OCTP(".", [], groups=[])
    pp.changefit(margin=0.0, min_window=5, max_window=50, max_error=0.05)
    assert len(pp.diff_calculator(time, 3.0 * time)) == 3
    slope, error, _, _ = pp.diff_calculator(time, 3.0 * time + np.sin(time), return_error=True)
    assert slope == pytest.approx(3.0, rel=1e-2)
    assert 0 < error < 0.01 * slope


def test_single_run_reports_the_fit_error():
    pp = _fitted(_pp(1))
    table = pp.per_run_results()
    assert list(table.columns) == ["result", "run", "value", "fit_error"]
    fitted = [label for label in pp.per_run if np.isfinite(pp.per_run[label][0][0])]
    assert any(label.startswith("E conduct") for label in fitted)
    for label in fitted:
        value, error = pp.per_run[label]
        assert error[0] > 0, label
        assert pp.results[label][0] == pytest.approx(value[0], rel=1e-12), label
        assert pp.results[label][1] == pytest.approx(error[0], rel=1e-12), label
        assert pp.results[label][2] == 1, label


def test_fit_error_is_the_converted_slope_error():
    pp = _pp(1)
    pp.viscosity()
    data = octp._core.parse_octp_file(str(pp.f_file[0] / pp.f_visc))
    _, slope_error, _, _ = pp.diff_calculator(
        np.array(data["Time"]), np.array(data["MSD_all"]), return_error=True)
    conversion = 1e-3 * 1.01325e-7 / pp.temperature[0]
    assert pp.results["Viscosity all/[Pa*s]"][1] == pytest.approx(slope_error * conversion)


def test_yeh_hummer_error_includes_the_viscosity_error():
    pp = _pp(1)
    pp.self_diffusivity()
    pp.self_diffusivity(YH_correction=True)
    eta, eta_err = pp.per_run["Viscosity all/[Pa*s]"]
    correction = 2.837297 * co.k * pp.temperature / (6 * np.pi * eta * pp.box_length)
    for group in GROUPS:
        d, d_err = pp.per_run[f"Self diffusivity {group}/[m^2/s]"]
        d_yh, d_yh_err = pp.per_run[f"Self diffusivity YH_cor {group}/[m^2/s]"]
        assert d_yh[0] == pytest.approx(d[0] + correction[0])
        assert d_yh_err[0] == pytest.approx(np.hypot(d_err[0], correction[0] * eta_err[0] / eta[0]))


def test_several_runs_std_or_propagated_error():
    std_pp = _fitted(_pp(5))
    prop_pp = _fitted(_pp(5, error_propagation=True))
    for label, (values, errors) in std_pp.per_run.items():
        if label.startswith(("sig ", "E conduct")):
            continue  # computed from the results rows, as in 0.2.7
        ok = np.isfinite(values)
        n = int(ok.sum())
        assert n > 1, label
        assert std_pp.results[label][1] == pytest.approx(np.std(values[ok]), rel=1e-12), label
        assert prop_pp.results[label][0] == std_pp.results[label][0], label
        assert prop_pp.results[label][1] == pytest.approx(
            np.sqrt(np.sum(errors[ok] ** 2)) / n, rel=1e-12), label
    # conductivities: same means, smaller uncertainty from the propagated fit errors
    for label in ("E conduct Ons/[S/m]", "E conduct NE/[S/m]"):
        assert prop_pp.results[label][0] == std_pp.results[label][0]
        assert prop_pp.results[label][1] < std_pp.results[label][1]
