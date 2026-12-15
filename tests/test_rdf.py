"""RDFs from LAMMPS compute rdf and gmx rdf output: first shell and coordination number."""
import numpy as np
import octp_pp as octp
import pytest
import scipy.integrate as inter
import si_units as si

R = np.arange(0.025, 10.0, 0.05)          # Angstrom, bin centres as in compute rdf
VOLUME_A3 = 20000.0                         # 20 nm^3, as in the headers below
N_B = 100


def _g(r, shift=0.0):
    """Liquid-like RDF: zero below 2.5 A, damped oscillation around 1 beyond."""
    x = r - 2.5
    return np.where(x > 0, 1 + 2.5 * np.exp(-x / 0.9) * np.sin(np.pi * x / 1.0 + shift)
                    * (1 - np.exp(-x / 0.05)), 0.0)


def _cn(r, g):
    return 4 * np.pi * N_B / VOLUME_A3 * inter.cumulative_trapezoid(r ** 2 * g, x=r, initial=0)


def _expected(r, g):
    """First peak and the minimum after it, from the curve itself."""
    peak = int(np.argmax(np.where(r < 4.0, g, -1)))
    imin = peak + int(np.argmin(g[peak:np.searchsorted(r, 4.5)]))
    return r[peak], r[imin], _cn(r, g)[imin]


def _header(engine, units):
    return (f"#OCTP_VERSION: 2.0.0\n#ENGINE: {engine}\n#PROPERTY: diffusivity\n"
            f"#UNITS: {units}\n#MEAN_VOLUME_NM3: 20.0\n#SPECIES_MOLECULES: A=100 B=100\n"
            "#MSD_DIVIDED_BY: N_i\n#Time\tMSD__A\tMSD__B\n1 0.1 0.1\n2 0.2 0.2\n")


def _lammps_rdf(path, blocks, mode="running"):
    lines = [f"# Time-averaged data for fix rdfout mode vector ave {mode}",
             "# TimeStep Number-of-rows",
             "# Row c_rdf[1] c_rdf[2] c_rdf[3] c_rdf[4] c_rdf[5]"]
    for step, (ga, gb) in enumerate(blocks):
        lines.append(f"{1000 * (step + 1)} {len(R)}")
        lines += [f"{i + 1} {r} {a} {ca} {b} {cb}" for i, (r, a, ca, b, cb)
                  in enumerate(zip(R, ga, _cn(R, ga), gb, _cn(R, gb)))]
    path.write_text("\n".join(lines) + "\n")


def _lammps_pp(tmp_path, blocks, mode="running"):
    run = tmp_path / "run1"
    run.mkdir()
    (run / "selfdiffusivity.dat").write_text(_header("lammps", "real"))
    (run / "nvt_prod.dat").write_text("# thermo\n# TimeStep c_T\n0 300.0\n10 300.0\n")
    _lammps_rdf(run / "rdf_lammps.dat", blocks, mode)
    return octp.PP_OCTP(tmp_path, ["run1"], groups=["A", "B"], dt=si.FEMTO * si.SECOND)


def test_lammps_rdf_last_running_block(tmp_path):
    g1, g2 = _g(R), _g(R, shift=0.3)
    pp = _lammps_pp(tmp_path, [(np.zeros_like(R), np.zeros_like(R)), (g1, g2)])
    pp.coord_number(pairs=["A-A", "B-A"])
    for pair, g in (("A-A", g1), ("B-A", g2)):
        r_peak, r_min, cn = _expected(R, g)
        assert pp.results[f"RDF peak location {pair}/[m]"][0] == pytest.approx(r_peak * 1e-10)
        assert pp.results[f"Coord Number location {pair}/[m]"][0] == pytest.approx(r_min * 1e-10)
        assert pp.results[f"Coord Number value {pair}"][0] == pytest.approx(cn)
    assert list(pp.rdf_df.columns[:3]) == ["r", "g(r)_m_A-A", "g(r)_e_A-A"]


def test_lammps_rdf_ave_one_averages_blocks(tmp_path):
    _, g, _ = octp.read_lammps_rdf(_lammps_rdf_file(tmp_path, "one"))
    assert np.allclose(g[:, 0], 0.5 * _g(R))
    _, g, _ = octp.read_lammps_rdf(_lammps_rdf_file(tmp_path, "running"))
    assert np.allclose(g[:, 0], _g(R))


def _lammps_rdf_file(tmp_path, mode):
    path = tmp_path / f"rdf_{mode}.dat"
    _lammps_rdf(path, [(np.zeros_like(R), np.zeros_like(R)), (_g(R), _g(R))], mode)
    return path


def test_lammps_rdf_needs_pair_names(tmp_path):
    pp = _lammps_pp(tmp_path, [(_g(R), _g(R))])
    with pytest.raises(ValueError, match="pairs="):
        pp.coord_number()
    with pytest.raises(ValueError, match="pairs="):
        pp.coord_number(pairs=["A-A"])


def _gmx_rdf(path, ref, sels, gs):
    head = ["# gmx rdf", '@    title "Radial distribution"', '@    xaxis  label "r (nm)"',
            f'@ subtitle "reference {ref}"']
    head += [f'@ s{j} legend "{s}"' for j, s in enumerate(sels)]
    rows = [" ".join(f"{v:.6f}" for v in (r / 10, *vals)) for r, *vals in zip(R, *gs)]
    path.write_text("\n".join(head + rows) + "\n")


def test_gmx_rdf_coordination_from_density(tmp_path):
    run = tmp_path / "run1"
    run.mkdir()
    (run / "selfdiffusivity.dat").write_text(_header("gromacs", "gromacs"))
    (run / "nvt_prod.xvg").write_text('@ s0 legend "Temperature"\n0 300\n1 300\n')
    g = _g(R)
    _gmx_rdf(run / "rdf_gmx_OA.xvg", "name OA", ["name OA", "name B"], [g, g])
    pp = octp.PP_OCTP(tmp_path, ["run1"], groups=["A", "B"])
    with pytest.raises(ValueError, match="atoms="):
        pp.coord_number()            # OA is no group
    pp.coord_number(atoms={"OA": "A"})
    _, r_min, cn = _expected(R, g)
    for pair in ("A-A", "A-B"):     # N_A = N_B, so the same coordination number
        assert pp.results[f"Coord Number location {pair}/[m]"][0] == pytest.approx(r_min * 1e-10)
        assert pp.results[f"Coord Number value {pair}"][0] == pytest.approx(cn, rel=1e-6)
    # the first-shell radius is the characteristic length of self_diffusivity
    assert pp._characteristic_lengths(None, "A") == pytest.approx(
        {"A": r_min * 1e-10, "B": r_min * 1e-10})


def _like_charges(r):
    """RDF of ions of equal charge: a first peak below 1 (0.7 at 3.5 A), then a dip to 0.35 at
    4.5 A and a second peak of 1 at 6 A."""
    return np.interp(r, [2.5, 3.3, 3.7, 4.5, 6.0, 7.0, 8.0], [0.0, 0.7, 0.7, 0.35, 1.0, 0.8, 1.0])


def test_first_peak_below_one_with_noise(tmp_path):
    """Wiggles before and on the first peak are ignored, and the peak may be lower than 1."""
    rng = np.random.default_rng(1)
    noisy = np.where(R > 1.5, _like_charges(R) + rng.normal(0.0, 0.03, len(R)), 0.0)
    pp = _lammps_pp(tmp_path, [(_g(R), noisy)])
    pp.coord_number(pairs=["A-A", "B-B"])
    assert pp.results["RDF peak location B-B/[m]"][0] == pytest.approx(3.5e-10, abs=0.35e-10)
    assert pp.results["Coord Number location B-B/[m]"][0] == pytest.approx(4.5e-10, abs=0.15e-10)


def test_solvent_selects_the_pairs(tmp_path):
    pp = _lammps_pp(tmp_path, [(_g(R), _g(R))])
    pp._show = lambda name: None
    pp.coord_number(pairs=["A-A", "B-B"], solvent="A", plotting=True)
    assert "Coord Number location A-A/[m]" in pp.results
    assert not [c for c in pp.results if "B-B" in c]
    assert list(pp.figures) == ["RDF A-A"]
    with pytest.raises(ValueError, match="solvent 'C'"):
        pp.coord_number(pairs=["A-A", "B-B"], solvent="C")
    with pytest.raises(TypeError, match="Missing units! smoothing"):
        pp.coord_number(pairs=["A-A", "B-B"], smoothing=0.1)


def test_first_shell_error_bar_is_the_standard_deviation(tmp_path):
    """Not a percentage, the default of plotly for a single value."""
    pp = _lammps_pp(tmp_path, [(_g(R), _g(R))])
    pp._show = lambda name: None
    pp.coord_number(pairs=["A-A", "B-B"], plotting=True)
    marker = pp.figures["RDF A-A"].data[-1]
    assert marker.error_x.type == marker.error_y.type == "constant"
    assert marker.error_x.value == pytest.approx(pp.results["Coord Number location A-A/[m]"][1] * 1e10)


def test_noise_below_one_is_no_first_peak(tmp_path):
    noise = np.where(R > 3.0, 0.2 + 0.05 * np.sin(R * 40), 0.0)
    pp = _lammps_pp(tmp_path, [(_g(R), noise)])
    pp.coord_number(pairs=["A-A", "B-B"])
    assert np.isnan(pp.results["Coord Number location B-B/[m]"][0])
    assert pp.results["Coord Number location A-A/[m]"][2] == 1
