"""Characteristic time from the self-diffusivity, fit errors and their propagation."""
import numpy as np
import pytest

import octp_pp as octp

TIME = np.arange(10, 2010, 10.0)  # fs (LAMMPS real)
SLOPE = 0.01                       # Angstrom^2/fs in the diffusive regime
T_CROSS = 400.0                    # fs: MSD of group A (6x the file value) reaches L_A^2 here
L_A = np.sqrt(23.7) * 1e-10        # m: 6 * SLOPE * t = 23.7 A^2 between 390 and 400 fs
L_B = np.sqrt(5.85) * 1e-10        # m: B (half the MSD) reaches 5.85 A^2 between 190 and 200 fs
T_NOISE = 600.0                    # fs: the noise starts here (a noise-free MSD gives fit error 0)
L_NOISE = {"A": np.sqrt(35.7) * 1e-10, "B": L_B}  # m: A reaches 35.7 A^2 at 600 fs, so t_char = T_NOISE


def _msd(phase=0.0):
    """Ballistic 1e-4 t^2 up to 100 fs, then SLOPE * t, with noise from 600 fs on."""
    msd = np.where(TIME < 100, 1e-4 * TIME ** 2, SLOPE * TIME)
    return msd + np.where(TIME >= 600, 0.002 * np.sin(TIME / 37.0 + phase), 0.0)


def _header(prop):
    return ("#OCTP_VERSION: 2.0.0\n#ENGINE: lammps\n"
            f"#PROPERTY: {prop}\n#UNITS: real\n#MEAN_VOLUME_NM3: 20.0\n"
            "#SPECIES_MOLECULES: A=100 B=100\n#MSD_DIVIDED_BY: N_i\n")


def _make_runs(tmp_path, n_runs):
    runs = []
    for k in range(n_runs):
        run = tmp_path / f"run_{k + 1}"
        run.mkdir(parents=True)
        (run / "nvt_prod.dat").write_text("# thermo\n# TimeStep c_T\n0 300.0\n10 300.0\n")
        msd_a, msd_b = _msd(phase=k), 0.5 * _msd(phase=2 * k)
        (run / "selfdiffusivity.dat").write_text(
            _header("diffusivity") + "#Time\tMSD__A\tMSD__B\n"
            + "\n".join(f"{t} {a} {b}" for t, a, b in zip(TIME, msd_a, msd_b)) + "\n")
        (run / "viscosity.dat").write_text(
            _header("viscosity") + "#Time\tMSD_all\n"
            + "\n".join(f"{t} {1e3 * m}" for t, m in zip(TIME, _msd(phase=3 * k))) + "\n")
        runs.append(run.name)
    return runs


def _pp(tmp_path, n_runs=1, **kwargs):
    pp = octp.PP_OCTP(tmp_path, _make_runs(tmp_path, n_runs), groups=["A", "B"], **kwargs)
    pp.changefit(margin=0.0, min_window=5, max_window=50, max_error=0.05)
    return pp


def test_other_fits_require_self_diffusivity_first(tmp_path):
    pp = _pp(tmp_path)
    with pytest.raises(RuntimeError, match="self_diffusivity"):
        pp.viscosity()
    with pytest.raises(ValueError, match="coord_number"):
        pp.self_diffusivity()  # no length_scale and no coordination numbers
    with pytest.raises(ValueError, match="too short"):
        pp.self_diffusivity(length_scale=1e-8)  # (100 Angstrom)^2 is never reached


def test_characteristic_time_is_the_last_crossing_of_the_slowest_group(tmp_path):
    pp = _pp(tmp_path)
    # the file holds MSD/6: A crosses L_A^2 at 400 fs, B (half the MSD) crosses L_B^2 at 200 fs
    pp.self_diffusivity(length_scale={"A": L_A, "B": L_B})
    assert pp.t_char[0] == pytest.approx(T_CROSS * 1e-15)
    assert pp.results["Characteristic time/[s]"][0] == pytest.approx(T_CROSS * 1e-15)
    assert pp.results["Characteristic length A/[m]"][0] == pytest.approx(L_A)
    # the window fitted to B starts at t_char, not at B's own crossing
    data = octp._core.parse_octp_file(str(pp.f_file[0] / pp.f_Ds))
    _, t_fit, _ = pp.diff_calculator(np.array(data["Time"]), np.array(data["MSD__B"]),
                                     min_time=pp._min_time(0, octp.unit_system("real")))
    assert t_fit[0] >= T_CROSS
    assert pp.results["Self diffusivity A/[m^2/s]"][0] == pytest.approx(SLOPE * 1e-5, rel=1e-3)


def test_single_run_reports_the_fit_error(tmp_path):
    pp = _pp(tmp_path)
    pp.self_diffusivity(length_scale=L_NOISE)
    value, error = pp.per_run["Self diffusivity A/[m^2/s]"]
    assert error[0] > 0
    assert pp.results["Self diffusivity A/[m^2/s]"][1] == pytest.approx(error[0])
    table = pp.per_run_results()
    assert set(table.columns) == {"result", "run", "value", "fit_error"}


def test_several_runs_std_or_propagated_error(tmp_path):
    std_pp = _pp(tmp_path / "a", n_runs=3)
    prop_pp = _pp(tmp_path / "b", n_runs=3, error_propagation=True)
    for pp in (std_pp, prop_pp):
        pp.self_diffusivity(length_scale=L_NOISE)
    key = "Self diffusivity A/[m^2/s]"
    values, errors = std_pp.per_run[key]
    assert std_pp.results[key][1] == pytest.approx(np.std(values))
    assert prop_pp.results[key][1] == pytest.approx(np.sqrt(np.sum(errors ** 2)) / 3)


def test_yeh_hummer_error_includes_the_viscosity_error(tmp_path):
    pp = _pp(tmp_path)
    pp.self_diffusivity(length_scale=L_NOISE, YH_correction=True)
    d_yh, err_yh = pp.per_run["Self diffusivity YH_cor A/[m^2/s]"]
    eta, eta_err = pp.per_run["Viscosity all/[Pa*s]"]
    assert eta_err[0] > 0
    correction = 2.837297 * 1.380649e-23 * pp.temperature / (6 * np.pi * eta * pp.box_length)
    slope, slope_err, _, _ = pp.diff_calculator(
        TIME, _msd(), min_time=T_NOISE, return_error=True)
    assert d_yh[0] == pytest.approx(slope * 1e-5 + correction[0])
    assert err_yh[0] == pytest.approx(np.hypot(slope_err * 1e-5, correction[0] * eta_err[0] / eta[0]))
