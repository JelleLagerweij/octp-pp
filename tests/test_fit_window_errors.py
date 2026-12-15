"""Characteristic time, the start of the fit window (min_time), fit errors and their propagation."""
import warnings

import numpy as np
import octp_pp as octp
import pytest
import si_units as si

TIME = np.arange(10, 2010, 10.0)  # fs (LAMMPS real)
FS = si.FEMTO * si.SECOND
SLOPE = 0.01                       # Angstrom^2/fs in the diffusive regime
T_CROSS = 400.0                    # fs: MSD of group A (6x the file value) reaches L_A^2 here
L_A = np.sqrt(23.7) * si.ANGSTROM  # 6 * SLOPE * t = 23.7 A^2 between 390 and 400 fs
L_B = np.sqrt(5.85) * si.ANGSTROM  # B (half the MSD) reaches 5.85 A^2 between 190 and 200 fs
T_NOISE = 600.0                    # fs: the noise starts here (a noise-free MSD gives fit error 0)
L_NOISE = {"A": np.sqrt(35.7) * si.ANGSTROM, "B": L_B}  # A reaches 35.7 A^2 at 600 fs: t_char = T_NOISE


def _msd(phase=0.0):
    """Ballistic 1e-4 t^2 up to 100 fs, then SLOPE * t, with noise from 600 fs on."""
    msd = np.where(TIME < 100, 1e-4 * TIME ** 2, SLOPE * TIME)
    return msd + np.where(TIME >= 600, 0.002 * np.sin(TIME / 37.0 + phase), 0.0)


def _header(prop, units="real"):
    volume = "#MEAN_VOLUME_SIGMA3: 1000.0\n" if units == "lj" else "#MEAN_VOLUME_NM3: 20.0\n"
    return ("#OCTP_VERSION: 2.0.0\n#ENGINE: lammps\n"
            f"#PROPERTY: {prop}\n#UNITS: {units}\n{volume}"
            "#SPECIES_MOLECULES: A=100 B=100\n#MSD_DIVIDED_BY: N_i\n")


def _make_runs(tmp_path, n_runs, units="real"):
    runs = []
    for k in range(n_runs):
        run = tmp_path / f"run_{k + 1}"
        run.mkdir(parents=True)
        temperature = 1.5 if units == "lj" else 300.0
        (run / "nvt_prod.dat").write_text(
            f"# thermo\n# TimeStep c_T\n0 {temperature}\n10 {temperature}\n")
        msd_a, msd_b = _msd(phase=k), 0.5 * _msd(phase=2 * k)
        (run / "selfdiffusivity.dat").write_text(
            _header("diffusivity", units) + "#Time\tMSD__A\tMSD__B\n"
            + "\n".join(f"{t} {a} {b}" for t, a, b in zip(TIME, msd_a, msd_b)) + "\n")
        (run / "viscosity.dat").write_text(
            _header("viscosity", units) + "#Time\tMSD_all\n"
            + "\n".join(f"{t} {1e3 * m}" for t, m in zip(TIME, _msd(phase=3 * k))) + "\n")
        runs.append(run.name)
    return runs


def _pp(tmp_path, n_runs=1, units_header="real", **kwargs):
    """The runs of _make_runs; the thermo files hold the steps 0 and 10 (dt 1 fs by default,
    1 tau in reduced lj units)."""
    kwargs.setdefault("dt", 1.0 if units_header == "lj" and "lj_scales" not in kwargs else FS)
    pp = octp.PP_OCTP(tmp_path, _make_runs(tmp_path, n_runs, units_header), groups=["A", "B"],
                      **kwargs)
    pp.changefit(margin=0.0, min_window=5, max_window=50, max_error=0.05)
    return pp


def test_fits_require_min_time_and_characteristic_time_a_length(tmp_path):
    pp = _pp(tmp_path)
    with pytest.raises(TypeError, match="min_time is required"):
        pp.viscosity()
    with pytest.raises(TypeError, match="min_time is required"):
        pp.self_diffusivity()
    with pytest.raises(ValueError, match="coord_number"):
        pp.characteristic_time()  # no length_scale and no coordination numbers
    with pytest.raises(ValueError, match="too short"):
        pp.characteristic_time(length_scale=100 * si.ANGSTROM)  # never reached


def test_inputs_with_a_dimension_need_units(tmp_path):
    pp = _pp(tmp_path)
    with pytest.raises(TypeError, match="Missing units"):
        pp.characteristic_time(length_scale=3e-10)
    with pytest.raises(TypeError, match="Wrong units"):
        pp.characteristic_time(length_scale=3 * si.SECOND)
    with pytest.raises(TypeError, match="Missing units"):
        pp.viscosity(min_time=400.0)
    with pytest.raises(TypeError, match="Wrong units"):
        pp.viscosity(min_time=si.ANGSTROM)
    with pytest.raises(ValueError, match="3 values for 1 runs"):
        pp.viscosity(min_time=np.array([1.0, 2.0, 3.0]) * FS)


def test_characteristic_time_is_the_last_crossing_of_the_slowest_group(tmp_path):
    pp = _pp(tmp_path)
    # the file holds MSD/6: A crosses L_A^2 at 400 fs, B (half the MSD) crosses L_B^2 at 200 fs
    t_char = pp.characteristic_time(length_scale={"A": L_A, "B": L_B})
    assert t_char.has_unit(si.SECOND) and len(t_char) == 1
    np.testing.assert_allclose(t_char / FS, [T_CROSS])
    assert pp.t_char is t_char
    assert pp.results["Characteristic time/[s]"][0] == pytest.approx(T_CROSS * 1e-15)
    assert pp.results["Characteristic length A/[m]"][0] == pytest.approx(L_A / si.METER)
    pp.self_diffusivity(min_time=t_char)
    # the window fitted to B starts at t_char, not at B's own crossing
    data = octp._core.parse_octp_file(str(pp.f_file[0] / pp.f_Ds))
    _, t_fit, _ = pp.diff_calculator(np.array(data["Time"]), np.array(data["MSD__B"]),
                                     min_time=T_CROSS)
    assert t_fit[0] >= T_CROSS
    assert pp.results["Self diffusivity A/[m^2/s]"][0] == pytest.approx(SLOPE * 1e-5, rel=1e-3)


def test_min_time_is_one_value_or_one_per_run(tmp_path):
    """min_time=t_char (per run) equals one value for all runs; a later start overrides it."""
    per_run, one, later = (_pp(tmp_path / name, n_runs=2, plotting=True)
                           for name in ("per_run", "one", "later"))
    t_char = per_run.characteristic_time(length_scale=L_NOISE)
    np.testing.assert_allclose(t_char / FS, [T_NOISE, T_NOISE])
    for pp, min_time in ((per_run, t_char), (one, T_NOISE * FS), (later, 1.2 * si.PICO * si.SECOND)):
        pp._show = lambda name: None
        pp.self_diffusivity(min_time=min_time)
    key = "Self diffusivity A/[m^2/s]"
    np.testing.assert_array_equal(one.per_run[key][0], per_run.per_run[key][0])
    assert np.all(later.figures["D_self A"].data[1].x >= 1200.0)


def test_min_displacement_compares_the_mean_squared_displacement(tmp_path):
    """MSD points whose MSD (6x the file value, MSD/6) is below min_displacement**2 are not fitted."""
    pp = _pp(tmp_path, plotting=True)
    pp._show = lambda name: None
    with pytest.raises(TypeError, match="Missing units"):
        pp.self_diffusivity(min_time=0 * FS, min_displacement=np.sqrt(30.0) * 1e-10)
    # MSD = 6 * SLOPE * t reaches 30 A^2 at 500 fs for A, and at 1000 fs for B (half the MSD).
    # Compared with the file value instead, no point would remain: the fit would fail and be
    # retried without the filter, with a warning.
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        pp.self_diffusivity(min_time=0 * FS, min_displacement=np.sqrt(30.0) * si.ANGSTROM)
    assert pp.figures["D_self A"].data[1].x[0] >= 500.0
    assert pp.figures["D_self B"].data[1].x[0] >= 1000.0
    assert pp.results["Self diffusivity A/[m^2/s]"][0] == pytest.approx(SLOPE * 1e-5, rel=2e-3)


def test_single_run_reports_the_fit_error(tmp_path):
    pp = _pp(tmp_path)
    pp.self_diffusivity(min_time=pp.characteristic_time(length_scale=L_NOISE))
    _, error = pp.per_run["Self diffusivity A/[m^2/s]"]
    assert error[0] > 0
    assert pp.results["Self diffusivity A/[m^2/s]"][1] == pytest.approx(error[0])
    table = pp.per_run_results()
    assert set(table.columns) == {"result", "run", "value", "fit_error"}


def test_several_runs_std_or_propagated_error(tmp_path):
    std_pp = _pp(tmp_path / "a", n_runs=3)
    prop_pp = _pp(tmp_path / "b", n_runs=3, error_propagation=True)
    for pp in (std_pp, prop_pp):
        pp.self_diffusivity(min_time=pp.characteristic_time(length_scale=L_NOISE))
    key = "Self diffusivity A/[m^2/s]"
    values, errors = std_pp.per_run[key]
    assert std_pp.results[key][1] == pytest.approx(np.std(values))
    assert prop_pp.results[key][1] == pytest.approx(np.sqrt(np.sum(errors ** 2)) / 3)


def test_yeh_hummer_needs_the_viscosity_first(tmp_path):
    """characteristic_time -> viscosity -> self_diffusivity(YH), with the viscosity error."""
    pp = _pp(tmp_path)
    t_char = pp.characteristic_time(length_scale=L_NOISE)
    with pytest.raises(RuntimeError, match="viscosity"):
        pp.self_diffusivity(min_time=t_char, YH_correction=True)
    pp.viscosity(min_time=t_char)
    pp.self_diffusivity(min_time=t_char, YH_correction=True)
    d_yh, err_yh = pp.per_run["Self diffusivity YH_cor A/[m^2/s]"]
    eta, eta_err = pp.per_run["Viscosity all/[Pa*s]"]
    assert eta_err[0] > 0
    correction = 2.837297 * 1.380649e-23 * pp.temperature / (6 * np.pi * eta * pp.box_length)
    slope, slope_err, _, _ = pp.diff_calculator(
        TIME, _msd(), min_time=T_NOISE, return_error=True)
    assert d_yh[0] == pytest.approx(slope * 1e-5 + correction[0])
    assert err_yh[0] == pytest.approx(np.hypot(slope_err * 1e-5, correction[0] * eta_err[0] / eta[0]))


def test_plots_show_the_mean_squared_displacement(tmp_path):
    """The files hold MSD/6 (slope = D): the plots show 6x the file value, the results stay D."""
    pp = _pp(tmp_path)
    run = pp.f_file[0]
    msd_ab = -0.1 * _msd()  # a negative cross term
    (run / "onsagercoefficient.dat").write_text(
        _header("onsager").replace("#MSD_DIVIDED_BY: N_i", "#MSD_DIVIDED_BY: N_total")
        + "#Time\tMSD__A_A\tMSD__A_B\tMSD__B_B\n"
        + "\n".join(f"{t} {a} {b} {a}" for t, a, b in zip(TIME, _msd(), msd_ab)) + "\n")
    pp._show = lambda name: None
    t_char = pp.characteristic_time(length_scale=L_NOISE)
    pp.self_diffusivity(min_time=t_char, plotting=True)
    pp.onsager_coeff(min_time=t_char, plotting=True)
    markers, fit = pp.figures["D_self A"].data[:2]
    np.testing.assert_allclose(markers.y, 6 * _msd())
    assert np.all(fit.x >= T_NOISE)
    np.testing.assert_allclose(fit.y, 6 * (SLOPE * fit.x), rtol=2e-3)
    assert pp.results["Self diffusivity A/[m^2/s]"][0] == pytest.approx(SLOPE * 1e-5, rel=2e-3)
    markers, fit = pp.figures["D_Onsag A B"].data[:2]
    np.testing.assert_allclose(markers.y, 6 * np.abs(msd_ab))
    np.testing.assert_allclose(fit.y, 6 * 0.1 * SLOPE * fit.x, rtol=2e-2)
    assert pp.results["Onsager AB/[m^2/s]"][0] == pytest.approx(-0.1 * SLOPE * 1e-5, rel=2e-2)


def test_characteristic_time_without_a_fit(tmp_path):
    """t_char from the MSDs alone; the plot shows the MSD per molecule, L^2 and t_char."""
    pp = _pp(tmp_path, n_runs=2, plotting=True)
    pp._show = lambda name: None
    t_char = pp.characteristic_time(length_scale={"A": L_A, "B": L_B})
    np.testing.assert_allclose(t_char / FS, T_CROSS)
    assert pp.results["Characteristic time/[s]"][0] == pytest.approx(T_CROSS * 1e-15)
    assert not any(c.startswith("Self diffusivity") for c in pp.results.columns)
    fig = pp.figures["Characteristic time"]
    np.testing.assert_allclose(fig.data[0].y, 6 * np.mean([_msd(phase=0), _msd(phase=1)], axis=0))
    lines = [(sh.x0, sh.y0) for sh in fig.layout.shapes]
    assert any(y == pytest.approx(23.7) for _, y in lines)   # L_A^2 in Angstrom^2
    assert any(x == pytest.approx(T_CROSS) for x, _ in lines)  # t_char in fs


@pytest.mark.filterwarnings("ignore:LAMMPS lj")
def test_reduced_lj_units_take_plain_numbers(tmp_path):
    """lj without lj_scales: plain numbers in sigma and tau, no conversion to SI."""
    pp = _pp(tmp_path, units_header="lj")
    with pytest.raises(TypeError, match="lj_scales"):
        pp.characteristic_time(length_scale=L_NOISE)
    t_char = pp.characteristic_time(length_scale={"A": np.sqrt(35.7), "B": np.sqrt(5.85)})
    np.testing.assert_allclose(t_char, [T_NOISE])  # tau, a plain array
    with pytest.raises(TypeError, match="lj_scales"):
        pp.viscosity(min_time=T_NOISE * FS)
    pp.viscosity(min_time=t_char)
    pp.self_diffusivity(min_time=t_char, YH_correction=True)
    eta = pp.results["Viscosity all/[Pa*s]"][0]
    assert eta == pytest.approx(1e3 * SLOPE / 1.5, rel=1e-2)  # slope / T in reduced units
    correction = 2.837297 * 1.5 / (6 * np.pi * eta * 10.0)     # k_B = 1, box length 10 sigma
    table = pp.results_in()  # lj by default
    assert table["Self diffusivity YH_cor A/[sigma^2/tau]"][0] == pytest.approx(
        SLOPE + correction, rel=2e-3)
    assert table["Temperature/[epsilon/k_B]"][0] == pytest.approx(1.5)
    with pytest.raises(ValueError, match="lj_scales"):
        pp.results_in("si")


def test_lj_scales_give_si_units(tmp_path):
    """lj with sigma, epsilon and the mass (argon): the reduced units become physical units."""
    sigma, eps_k = 3.405 * si.ANGSTROM, 119.8 * si.KELVIN
    scales = {"sigma": sigma, "epsilon": eps_k, "mass": 39.948 * si.GRAM / si.MOL}
    units = octp.lj_unit_system(**scales)
    tau = units["time_s"]
    assert tau == pytest.approx(2.1563e-12, rel=1e-4)
    with pytest.raises(TypeError, match="Missing units! sigma"):
        octp.lj_unit_system(**{**scales, "sigma": 3.405})
    with pytest.raises(TypeError, match="Wrong units! epsilon"):
        octp.lj_unit_system(**{**scales, "epsilon": 1 * si.SECOND})
    pp = _pp(tmp_path, units_header="lj", lj_scales=scales)
    t_char = pp.characteristic_time(length_scale={"A": np.sqrt(35.7) * sigma, "B": np.sqrt(5.85) * sigma})
    np.testing.assert_allclose(t_char / si.SECOND, [T_NOISE * tau])
    pp.self_diffusivity(min_time=t_char)
    assert pp.temperature[0] == pytest.approx(1.5 * 119.8)
    assert pp.volume[0] == pytest.approx(1000.0 * (3.405e-10) ** 3)
    d_si = pp.results["Self diffusivity A/[m^2/s]"][0]
    assert d_si == pytest.approx(SLOPE * (3.405e-10) ** 2 / tau, rel=2e-3)
    lj = pp.results_in("lj")
    assert lj["Self diffusivity A/[sigma^2/tau]"][0] == pytest.approx(SLOPE, rel=2e-3)
    assert lj["Temperature/[epsilon/k_B]"][0] == pytest.approx(1.5)
    with pytest.raises(ValueError, match="lj units only"):
        octp.PP_OCTP(tmp_path, ["run_1"], groups=["A", "B"], units="real", lj_scales=scales)


def test_store_writes_a_unit_row_and_read_results_reads_it(tmp_path):
    pp = _pp(tmp_path / "sim")
    t_char = pp.characteristic_time(length_scale=L_NOISE)
    pp.viscosity(min_time=t_char)
    pp.store(tmp_path, name="table")
    pp.store(tmp_path, name="table", for_excel=True)
    header, units = (tmp_path / "table.csv").read_text().splitlines()[:2]
    assert header.startswith("Legend,Volume,Box size,Temperature,Number of A")
    assert units.startswith("unit,m^3,m,K,-")
    for path in (tmp_path / "table.csv", tmp_path / "table.xlsx"):
        table = octp.read_results(path)
        assert list(table.index) == ["Mean", "std", "# success"]
        assert table.attrs["units"]["Viscosity all"] == "Pa*s"
        assert table.attrs["units"]["Number of A"] == "-"
        assert table.loc["Mean", "Viscosity all"] == pytest.approx(pp.results["Viscosity all/[Pa*s]"][0])
        assert table.loc["Mean", "Characteristic time"] == pytest.approx(T_NOISE * 1e-15)
    # other output units, and tables of older octp-pp versions (unit in the column title)
    pp.store(tmp_path, name="metal", output_units="metal")
    assert octp.read_results(tmp_path / "metal.csv").attrs["units"]["Viscosity all"] == "bar*ps"
    pp.results.to_csv(tmp_path / "old.csv", index=False)
    old = octp.read_results(tmp_path / "old.csv")
    assert old.attrs["units"]["Viscosity all"] == "Pa*s"
    assert old.loc["Mean", "Viscosity all"] == pytest.approx(pp.results["Viscosity all/[Pa*s]"][0])
