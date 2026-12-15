"""Inputs with a unit (si-units quantities): dt, check_successful, molality, bond_angles."""
import numpy as np
import pytest
import si_units as si

from .test_fit_window_errors import FS, _pp


def test_dt_and_check_successful_take_times(tmp_path):
    """The thermo files hold the steps 0 and 10: with dt = 2 fs the runs last 20 fs."""
    with pytest.raises(TypeError, match="dt is required"):
        _pp(tmp_path / "no_dt", dt=None).check_successful(5 * FS)
    with pytest.raises(TypeError, match="Wrong units"):
        _pp(tmp_path / "wrong", dt=2 * si.ANGSTROM).check_successful(5 * FS)
    with pytest.raises(TypeError, match="Missing units"):
        _pp(tmp_path / "plain", dt=2.0).check_successful(5 * FS)
    pp = _pp(tmp_path / "dt", n_runs=2, dt=2 * FS)
    with pytest.raises(TypeError, match="Missing units"):
        pp.check_successful(15)
    pp.check_successful(15 * FS)
    assert pp.f_runs == ["run_1", "run_2"]
    pp.check_successful(0.025 * si.PICO * si.SECOND)
    assert pp.f_runs == []


@pytest.mark.filterwarnings("ignore:LAMMPS lj")
def test_reduced_lj_times_are_plain_numbers(tmp_path):
    pp = _pp(tmp_path, n_runs=2, units_header="lj", dt=0.5)  # 5 tau
    with pytest.raises(TypeError, match="lj_scales"):
        pp.check_successful(1 * FS)
    pp.check_successful(4.0)
    assert pp.f_runs == ["run_1", "run_2"]
    pp.check_successful(6.0)
    assert pp.f_runs == []


def test_molality_takes_the_molar_mass_of_the_solvent(tmp_path):
    pp = _pp(tmp_path)  # 100 molecules of A and of B
    with pytest.raises(TypeError, match="Missing units"):
        pp.molality("A", "B", 18.015)
    pp.molality("A", "B", 18.015 * si.GRAM / si.MOL)
    assert pp.results["Molality A/[mol/kg]"][0] == pytest.approx(1 / 0.018015)


def test_bond_angles_take_angles(tmp_path):
    pp = _pp(tmp_path, plotting=True)
    pp._show = lambda name: None
    angle = np.arange(0.5, 180.0, 1.0)
    prob = np.where(np.abs(angle - 104.5) < 0.6, 1.0, 0.0)  # one bin at 104.5 degrees
    (pp.f_file[0] / "bond_angle.dat").write_text(
        "# Histogrammed data for fix angles\n"
        "# TimeStep Number-of-bins Total-counts Missing-counts Min-value Max-value\n"
        "# Bin Coord Count Count/Total\n1000 180 1 0 0 180\n"
        + "\n".join(f"{i + 1} {a} {p} {p}" for i, (a, p) in enumerate(zip(angle, prob))) + "\n")
    with pytest.raises(TypeError, match="Missing units"):
        pp.bond_angles(smoothing_width=5.0)
    with pytest.raises(TypeError, match="Wrong units"):
        pp.bond_angles(smoothing_width=5 * si.ANGSTROM)
    pp.bond_angles(start=90 * si.DEGREES, stop=2.1 * si.RADIANS, smoothing_width=5 * si.DEGREES)
    fig = pp.figures["bond angles"]
    assert fig.layout.xaxis.range == pytest.approx((90.0, 2.1 * 180.0 / np.pi))
    assert 0.0 < fig.data[0].y.max() < 0.5  # 5 degrees of smoothing spread the 1 degree peak


def test_units_of_the_files_are_checked(tmp_path):
    """The headers win over the units argument, and all runs must have the same unit system."""
    pp = _pp(tmp_path / "argument", units="metal")
    with pytest.warns(UserWarning, match="units='metal' differs from the OCTP file headers"):
        pp.mandatory_properties()
    assert pp.units_name == "real"
    pp = _pp(tmp_path / "mixed", n_runs=2)
    for path in (tmp_path / "mixed" / "run_2").iterdir():
        path.write_text(path.read_text().replace("#UNITS: real", "#UNITS: metal"))
    with pytest.raises(TypeError, match="Different units!.*'real'.*run_1.*'metal'.*run_2"):
        pp.mandatory_properties()
