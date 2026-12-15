"""OCTP output in GROMACS xvg style (``#KEY:`` metadata, ``@ sN legend`` column names), and
files with other names (run-phase names as in the test runs, set with ``filenames``), give the
same results as the default ``.dat`` files."""
import numpy as np
import si_units as si

from .test_fit_window_errors import _pp


def _to_xvg(dat):
    """Rewrite an OCTP .dat file as .xvg: GROMACS comment block, the OCTP metadata,
    xvg axis and legend lines, then the data."""
    meta, columns, rows = [], [], []
    for line in dat.read_text().splitlines():
        if line.startswith("#Time"):
            columns = line[1:].split()
        elif line.startswith("#"):
            meta.append(line)
        else:
            rows.append(line)
    head = ["#     :-) GROMACS - gmx mdrun, 2025 (-:", "#", "# Executable: gmx", *meta,
            '@    title "OCTP"', '@    xaxis  label "Time (ps)"', "@TYPE xy"]
    head += [f'@ s{j} legend "{c}"' for j, c in enumerate(columns[1:])]
    dat.with_suffix(".xvg").write_text("\n".join(head + rows) + "\n")
    dat.unlink()


def _results(pp):
    t_char = pp.characteristic_time(length_scale={"A": 2 * si.ANGSTROM, "B": 1 * si.ANGSTROM})
    pp.self_diffusivity(min_time=t_char)
    pp.viscosity(min_time=t_char)
    return pp.results.copy()


def test_xvg_octp_files_and_phase_file_names(tmp_path):
    ref = _results(_pp(tmp_path / "dat", n_runs=2))

    pp = _pp(tmp_path / "xvg", n_runs=2)
    for run in pp.f_file:
        _to_xvg(run / "selfdiffusivity.dat")    # default name, .xvg found by extension
        _to_xvg(run / "viscosity.dat")
        (run / "viscosity.xvg").rename(run / "4_nvt_prod_viscosity.xvg")
        (run / "nvt_prod.dat").rename(run / "4_nvt_prod.dat")
    pp.filenames(thermo_prop_nvt="4_nvt_prod.dat", viscosity="4_nvt_prod_viscosity.xvg")
    new = _results(pp)

    assert list(new.columns) == list(ref.columns)
    for col in ref.columns[1:]:
        np.testing.assert_allclose(new[col], ref[col], rtol=1e-12, err_msg=col)
