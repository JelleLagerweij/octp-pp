"""OCTP 2.0 output: version check, per-molecule MSDs, molecule counts and unit systems."""
import re
import warnings
from pathlib import Path

import numpy as np
import octp_pp as octp
import pytest
import si_units as si
from octp_pp import _octp_pp as core

DATA = Path(__file__).parent / "data_octp2"
LEGACY = Path(__file__).parent.parent / "examples" / "data"
LOOSE_FIT = {"min_window": 3, "max_window": 10, "max_error": 0.6, "margin": 0.0}  # 1000-step fixtures
TINY_L = 1e-12 * si.METER  # the 1000-step fixtures never reach a shell: t_char = first time
LMP_FILES = {"diff_self": "diffself.dat", "diff_onsager": "diffonsag.dat", "viscosity": "viscosity.dat",
             "thermal_conductivity": "tconductivity.dat",
             "electrical_conductivity": "econductivity.dat", "log": "log.txt"}


def _lammps(folder="lammps_real", **kwargs):
    pp = octp.PP_OCTP(DATA / folder, ["run_1"], groups=["wat", "met"], **kwargs)
    pp.filenames(**LMP_FILES)
    pp.changefit(**LOOSE_FIT)
    return pp


def _diffusivity(pp, length_scale=TINY_L):
    """characteristic_time, then the self-diffusivities fitted from t_char on; returns t_char."""
    t_char = pp.characteristic_time(length_scale=length_scale)
    pp.self_diffusivity(min_time=t_char)
    return t_char


def _gromacs(**kwargs):
    pp = octp.PP_OCTP(DATA / "gromacs", ["run_1"], groups=["SOL", "NA", "CL"], **kwargs)
    pp.filenames(log="md_log.txt")
    pp.changefit(**LOOSE_FIT)
    return pp


def test_legacy_lammps_output_requires_octp_pp_0_2_7():
    if not LEGACY.exists():
        pytest.skip("legacy example data not found")
    pp = octp.PP_OCTP(LEGACY, ["run_1"], groups=["wat", "Na", "OH", "SCN"],
                      dt=2 * si.FEMTO * si.SECOND)
    pp.filenames(diff_self="diffself.dat", diff_onsager="diffonsag.dat", log="log.lammps")
    with pytest.raises(octp.OCTPFormatError, match=r"octp-pp==0\.2\.7"):
        pp.characteristic_time(length_scale=TINY_L)


def test_newer_octp_major_version_is_rejected(tmp_path):
    f = tmp_path / "selfdiffusivity.dat"
    f.write_text("#OCTP_VERSION: 3.0.0\n#Time\tMSD__A\n1 1.0\n")
    with pytest.raises(octp.OCTPFormatError, match="Update octp-pp"):
        octp.read_octp2_header(f)


def test_octp_version_header():
    header = octp.read_octp2_header(DATA / "lammps_real" / "run_1" / "diffself.dat")
    assert octp.octp_version(header) == (2, 0, 0)
    assert header["meta"]["MSD_DIVIDED_BY"] == "N_i"


def test_prerelease_output_without_version_warns():
    path = DATA / "lammps_real_undivided" / "run_1" / "diffself.dat"
    octp._PRERELEASE_WARNED.discard(str(path))
    with pytest.warns(UserWarning, match="pre-release OCTP 2.0"):
        octp.read_octp2_header(path)


def test_lammps_counts_volume_and_units_from_header():
    pp = _lammps()
    pp.onsager_coeff(min_time=_diffusivity(pp))
    assert pp.units_name == "real" and pp.units_source == "OCTP header"
    assert pp.N_source == "SPECIES_MOLECULES header"
    assert list(pp.N_per_group) == [250, 250]
    assert pp.volume[0] == pytest.approx(23.74463325e-27, rel=1e-9)
    for key in ("Self diffusivity wat/[m^2/s]", "Onsager watwat/[m^2/s]"):
        assert np.isfinite(pp.results[key][0]) and pp.results[key][0] > 0


def test_per_molecule_msds_are_not_divided_twice():
    """Raw (undivided) and per-molecule MSD files of one trajectory give the same results."""
    divided, raw = _lammps(), _lammps("lammps_real_undivided")
    for pp in (divided, raw):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # pre-release header warning of the raw files
            pp.onsager_coeff(min_time=_diffusivity(pp))
    for key in ("Self diffusivity wat/[m^2/s]", "Self diffusivity met/[m^2/s]",
                "Onsager watwat/[m^2/s]", "Onsager watmet/[m^2/s]", "Onsager metmet/[m^2/s]"):
        # files are written with 6 significant digits
        assert divided.results[key][0] == pytest.approx(raw.results[key][0], rel=1e-4)


def test_gromacs_counts_and_units():
    pp = _gromacs()
    _diffusivity(pp)
    assert pp.units_name == "gromacs"
    assert list(pp.N_per_group) == [384, 12, 12]
    assert pp.volume[0] == pytest.approx(12.16699982e-27, rel=1e-9)
    d_si = pp.results["Self diffusivity SOL/[m^2/s]"][0]
    assert pp.results_in("gromacs")["Self diffusivity SOL/[nm^2/ps]"][0] == pytest.approx(d_si / 1e-6)


def test_unit_detection_from_log_files():
    assert core.read_unit_style(str(DATA / "lammps_real" / "run_1" / "log.txt")) == "real"
    assert core.read_unit_style(str(DATA / "gromacs" / "run_1" / "md_log.txt")) == "gromacs"


def test_output_units_conversion():
    pp = _lammps(output_units="metal")
    _diffusivity(pp)
    d_si = pp.results["Self diffusivity wat/[m^2/s]"][0]
    metal = pp.results_in()
    assert metal["Self diffusivity wat/[Angstrom^2/ps]"][0] == pytest.approx(d_si / 1e-8)
    assert pp.results_in("real")["Volume/[Angstrom^3]"][0] == pytest.approx(23744.63325, rel=1e-9)
    with pytest.raises(ValueError, match="lj"):
        pp.results_in("lj")


def test_unit_system_factors():
    real = octp.unit_system("real")
    assert real["diffusivity"] == pytest.approx(1e-5)
    assert real["viscosity"] == pytest.approx(1.01325e-10)
    assert real["thermal_conductivity"] == pytest.approx(6.9477e4, rel=1e-4)
    assert octp.unit_system("metal")["viscosity"] == pytest.approx(1e-7)
    assert octp.unit_system("gromacs")["diffusivity"] == pytest.approx(1e-6)
    assert octp.unit_system("lj")["reduced"]
    with pytest.raises(ValueError):
        octp.unit_system("atom")



def test_gromacs_thermo_from_gmx_energy_xvg():
    """GROMACS mode reads <ensemble>_prod.xvg (gmx energy); averages match gmx energy's."""
    pp = _gromacs()
    pp.mandatory_properties()
    pp.pressure()
    pp.tot_energy()
    pp.pot_energy()
    # averages reported by `gmx energy` for this run
    assert pp.temperature[0] == pytest.approx(298.695, abs=5e-4)
    assert pp.results["Pressure/[Pa]"][0] == pytest.approx(-334.952e5, rel=1e-5)
    assert pp.results["Tot Energy/[kJ]"][0] == pytest.approx(-23824.9, rel=1e-5)  # kJ/mol
    assert pp.results["Potential Energy/[kJ]"][0] == pytest.approx(-26771.5, rel=1e-5)
    assert pp.results_in("gromacs")["Pressure/[bar]"][0] == pytest.approx(-334.952, rel=1e-5)


def test_lammps_real_energies_are_stored_in_kj_per_mol(tmp_path):
    """LAMMPS real thermo energies (kcal/mol) are stored converted to kJ/mol, like the plots."""
    import shutil
    shutil.copytree(DATA / "lammps_real" / "run_1", tmp_path / "run_1")
    (tmp_path / "run_1" / "nvt_prod.dat").write_text(
        "# Time-averaged data for fix AveAll\n# TimeStep c_T v_TotEn v_PotEn\n0 298.0 -100.0 -200.0\n10 298.0 -102.0 -204.0\n")
    pp = octp.PP_OCTP(tmp_path, ["run_1"], groups=["wat", "met"])
    pp.filenames(**LMP_FILES)
    pp.tot_energy()
    pp.pot_energy()
    assert pp.results["Tot Energy/[kJ]"][0] == pytest.approx(-101.0 * 4.184, rel=1e-12)
    assert pp.results["Potential Energy/[kJ]"][0] == pytest.approx(-202.0 * 4.184, rel=1e-12)


def test_thermo_ensemble_selection_and_run_length():
    pp = _gromacs()
    pp.filenames(log="md_log.txt", thermo_prop_nve="nvt_prod.xvg")  # stand-in NVE file
    pp.tot_energy(ensemble="nve")
    assert "Tot Energy NVE/[kJ]" in pp.results
    with pytest.raises(ValueError, match="ensemble"):
        pp.read_thermoprop("Temperature", ensemble="nph")
    temps = pp.read_thermoprop("Temperature")       # GROMACS term name
    assert np.allclose(temps[0], pp.read_thermoprop("c_T")[0])  # LAMMPS-style alias
    # the 2 ps fixture run is longer than 1e-6 ns and shorter than 1 ns
    with pytest.raises(TypeError, match="Missing units"):
        pp.check_successful(1.0)
    pp.check_successful(1e-6 * si.NANO * si.SECOND)
    assert pp.f_runs == ["run_1"]
    pp.check_successful(si.NANO * si.SECOND)
    assert pp.f_runs == []


def _header_sigma_factor(path):
    """Conversion factor printed in the dipole-MSD header note (independent of unit_system)."""
    for line in Path(path).read_text().splitlines():
        m = re.search(r"Multiply slope d\(MSD\)/dt by ([0-9.eE+-]+) / \(V_nm3 \* T_K\)", line)
        if m:
            return float(m.group(1))
    raise AssertionError("no sigma factor in header")


@pytest.mark.parametrize("engine", ["lammps", "gromacs"])
def test_electrical_conductivity_from_dipole_msd(engine):
    pp = _lammps() if engine == "lammps" else _gromacs()
    with pytest.raises(TypeError, match="min_time is required"):
        pp.electrical_conductivity()
    pp.electrical_conductivity(min_time=_diffusivity(pp))
    sigma = pp.results["Electrical conductivity/[S/m]"][0]
    path = pp.f_file[0] / pp.f_econd
    data = core.parse_octp_file(str(path))
    slope, _, _ = pp.diff_calculator(np.array(data["Time"]), np.array(data["MSD_all"]))
    expected = slope * _header_sigma_factor(path) / (pp.volume[0] * 1e27 * pp.temperature[0])
    assert np.isfinite(sigma)
    assert sigma == pytest.approx(expected, rel=1e-8)


def test_electrical_conductivity_from_onsager_is_available():
    pp = _gromacs()
    pp.onsager_coeff(min_time=_diffusivity(pp))
    pp.electrical_conductivity_from_onsager(ion_names=["NA", "CL"], ion_charges=[1, -1])
    assert np.isfinite(pp.results["E conduct Ons/[S/m]"][0])


def test_time_filter_uses_native_time_units():
    """A 1 ps filter window smooths fs data (LAMMPS real) and ps data (GROMACS) identically."""
    ps = si.PICO * si.SECOND
    values = np.random.default_rng(1).normal(size=500)
    lmp = octp.PP_OCTP(DATA / "lammps_real", ["run_1"], groups=["wat", "met"], units="real")
    gmx = octp.PP_OCTP(DATA / "gromacs", ["run_1"], groups=["SOL"], units="gromacs")
    t_fs = np.arange(500) * 10.0      # 10 fs sampling
    t_ps = np.arange(500) * 0.01      # the same sampling in ps
    with pytest.raises(TypeError, match="Missing units"):
        lmp._time_filter(t_fs, values, filter_time=1.0)
    smoothed_fs = lmp._time_filter(t_fs, values, filter_time=1.0 * ps)
    smoothed_ps = gmx._time_filter(t_ps, values, filter_time=1.0 * ps)
    assert np.allclose(smoothed_fs, smoothed_ps)
    assert not np.allclose(smoothed_fs, values)                      # 1 ps = 100 samples
    assert np.allclose(lmp._time_filter(t_fs, values, 0.005 * ps), values)  # window < sample spacing
    assert np.allclose(lmp._time_filter(t_fs, values, None), values)


def test_structured_units_header_and_soret(tmp_path):
    """Machine-readable #UNITS/#ENGINE/#PROPERTY headers and soret() work without prose notes."""
    run = tmp_path / "run_1"
    run.mkdir()
    (run / "nvt_prod.dat").write_text(
        "# thermo\n# TimeStep c_T\n0 300.0\n10 300.0\n"
    )
    rows = "\n".join(f"{t} {2.0 * t} {-2.0 * t}" for t in range(1, 21))
    (run / "soret.dat").write_text(
        "#OCTP_VERSION: 2.0.0\n"
        "#ENGINE: lammps\n"
        "#PROPERTY: soret\n"
        "#UNITS: real\n"
        "#TIME_UNIT: fs\n"
        "#MSD_UNIT: K/Angstrom\n"
        "#MEAN_VOLUME_NM3: 20.0\n"
        "#SPECIES_MOLECULES: A=100 B=100\n"
        "#Time\tMSD__A_q\tMSD__B_q\n"
        + rows + "\n"
    )
    (run / "selfdiffusivity.dat").write_text(
        "#OCTP_VERSION: 2.0.0\n#UNITS: real\n#MSD_DIVIDED_BY: N_i\n"
        "#SPECIES_MOLECULES: A=100 B=100\n#Time\tMSD__A\tMSD__B\n"
        + "\n".join(f"{t} {6.0 * t} {6.0 * t}" for t in range(1, 21)) + "\n"
    )
    header = octp.read_octp2_header(run / "soret.dat")
    assert header["meta"]["ENGINE"] == "lammps"
    assert header["meta"]["PROPERTY"] == "soret"
    assert octp.header_unit_system(header) == "real"

    pp = octp.PP_OCTP(tmp_path, ["run_1"], groups=["A", "B"])
    pp.changefit(min_window=5, max_window=15, max_error=0.05, margin=0.0)
    pp.soret(min_time=_diffusivity(pp))
    assert pp.units_name == "real"
    assert pp.volume[0] == pytest.approx(20.0e-27, rel=1e-9)
    # slope = 2.0 K/(A*fs) = 2.0 / (1e-10 * 1e-15) = 2e25 K/(m*s)
    assert pp.results["Soret L_Aq/[K/(m*s)]"][0] == pytest.approx(2.0e25, rel=1e-6)
    assert pp.results["Soret L_Bq/[K/(m*s)]"][0] == pytest.approx(-2.0e25, rel=1e-6)

