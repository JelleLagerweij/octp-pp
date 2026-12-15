# TODO: check the units of the MSD's (ALL)
"""octp_pp — OCTP LAMMPS post-processing with a Rust core and Plotly visualisation."""

from __future__ import annotations

import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import scipy.constants as co
import scipy.integrate as inter
import si_units as si
import uncertainties as unc
from plotly.subplots import make_subplots
from scipy.interpolate import Akima1DInterpolator
from scipy.ndimage import gaussian_filter1d

from . import _octp_pp as _core  # type: ignore[import-untyped]

# ─── colour helpers (matches matplotlib tab10) ───────────────────────────────
_TAB10 = [
    "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd",
    "#8c564b", "#e377c2", "#7f7f7f", "#bcbd22", "#17becf",
]


def _color(i: int) -> str:
    return _TAB10[i % len(_TAB10)]


# Suppress specific uncertainties warnings about zero std.
# These are expected when only one run is successful.
warnings.filterwarnings(
    "ignore",
    message=r"Using UFloat objects with std_dev==0 may give unexpected results\.",
    category=UserWarning,
    module=r"uncertainties\.core",
)


# ─── OCTP 2.0 headers and unit systems ───────────────────────────────────────
#
# OCTP 2.0 (LAMMPS ordern/* fixes and the GROMACS Order-n module) writes
#   #TITLE: ...                       (optional)
#   #OCTP_VERSION: 2.0.0              (output format version)
#   #ENGINE: lammps | gromacs
#   #PROPERTY: diffusivity | onsager | viscosity | electrical_conductivity | thermal_conductivity | soret
#   #UNITS: real | metal | ... | gromacs
#   #TIME_UNIT: fs | ps | ...
#   #MSD_UNIT: Angstrom^2 | nm^2 | ...
#   #KEY: value                       (MEAN_VOLUME_NM3, SPECIES_MOLECULES, MEAN_PRESSURE_BAR,
#                                      MSD_DIVIDED_BY, ELEC_CHARGES, ...)
#   #WARNING: / #NOTE: ...            (units, normalisation, SI conversion factor)
#   #Time ...                         (column header)
# Files without #OCTP_VERSION and without a unit system in the header are OCTP 1.x LAMMPS
# output; this version rejects them with an OCTPFormatError pointing to octp-pp 0.2.7.
#
# Unit systems (LAMMPS `units` styles and `gromacs`) live in the Rust core, built on the
# typed SI quantities of the `quantity` crate (as in FeOs); `unit_system(name)` returns
# SI factors such as `diffusivity` (m^2/s per native length^2/time), `viscosity`, ...

UNIT_SYSTEMS = ("lj", "real", "metal", "si", "cgs", "electron", "micro", "nano", "gromacs")
_UNIT_CACHE: dict[str, dict] = {}

# SI unit label of a result key -> (unit_system factor key, label template in the target system)
_SI_LABELS = {
    "m^2/s": ("diffusivity", "{length}^2/{time}"),
    "Pa*s": ("viscosity", "{pressure}*{time}"),
    "W/(m*K)": ("thermal_conductivity", "{energy}/({length}*{time}*K)"),
    "S/m": ("conductivity_unit", "{charge}^2/({energy}*{time}*{length})"),
    "m^3": ("volume_m3", "{length}^3"),
    "m": ("length_m", "{length}"),
    "Pa": ("pressure_pa", "{pressure}"),
    "s": ("time_s", "{time}"),
    "kg/m^3": ("mass_density", "{mass}/{length}^3"),
    "kJ": ("energy_kj_per_mol", "{energy}"),  # octp-pp energies are per mole (kJ/mol)
}


def unit_system(name: str) -> dict:
    """SI conversion factors and unit labels of a LAMMPS ``units`` style or ``gromacs``."""
    key = name.strip().lower()
    if key not in _UNIT_CACHE:
        _UNIT_CACHE[key] = dict(_core.unit_system(key))
    return _UNIT_CACHE[key]


def lj_unit_system(sigma, epsilon, mass) -> dict:
    """SI conversion factors of LAMMPS ``lj`` units for a given sigma, epsilon and mass.

    With m, sigma, epsilon and k_B set to 1 (https://docs.lammps.org/units.html) the reduced
    units become physical units: length sigma, energy epsilon, mass m, time
    ``tau = sigma sqrt(m/epsilon)``, temperature ``epsilon/k_B``, pressure
    ``epsilon/sigma**3`` and charge ``sqrt(4 pi epsilon_0 sigma epsilon)``.  The arguments
    are si-units quantities: ``sigma`` a length, ``epsilon`` an energy per particle, per mole
    or as a temperature ``epsilon/k_B``, and ``mass`` the mass of a particle or the molar
    mass, e.g. ``lj_unit_system(3.405*si.ANGSTROM, 119.8*si.KELVIN, 39.948*si.GRAM/si.MOL)``
    for argon.  Returns the keys of :func:`unit_system`, with ``reduced`` False.
    """
    if isinstance(epsilon, si.SIObject) and epsilon.has_unit(si.KELVIN):
        epsilon = epsilon * si.KB
    elif isinstance(epsilon, si.SIObject) and epsilon.has_unit(si.JOULE / si.MOL):
        epsilon = epsilon / si.NAV
    if isinstance(mass, si.SIObject) and mass.has_unit(si.KILOGRAM / si.MOL):
        mass = mass / si.NAV
    for value, unit, name, kind, example in (
        (sigma, si.METER, "sigma", "length", "3.405*si.ANGSTROM"),
        (epsilon, si.JOULE, "epsilon", "energy (or epsilon/k_B, a temperature)", "119.8*si.KELVIN"),
        (mass, si.KILOGRAM, "mass", "mass (or a molar mass)", "39.948*si.GRAM/si.MOL"),
    ):
        _value_in(value, unit, name, kind, example)
    return dict(_core.lj_unit_system(sigma, epsilon, mass))


# Inputs with a dimension (si-units quantities): SI unit, unit key of a unit system, example
_DIMENSIONS = {
    "time": (si.SECOND, "time_s", "10*si.PICO*si.SECOND"),
    "length": (si.METER, "length_m", "3*si.ANGSTROM"),
}


def _value_in(value, unit, name: str, kind: str, example: str) -> float | np.ndarray:
    """``value / unit`` of a si-units quantity with the dimension of *unit* (as in FeOs:
    ``Missing units!`` for a plain number, ``Wrong units!`` for another dimension; both are a
    ``TypeError``)."""
    angle = isinstance(unit, si.Angle)
    if not isinstance(value, (si.SIObject, si.Angle)):
        raise TypeError(f"Missing units! {name} must be a {kind} (si-units quantity, e.g. "
                        f"{name}={example}), got {value!r}.")
    if angle != isinstance(value, si.Angle) or (not angle and not value.has_unit(unit)):
        raise TypeError(f"Wrong units! {name} must be a {kind}, got {value}.")
    return value / unit


def _split_label(column: str) -> tuple[str, str]:
    """``"Viscosity all/[Pa*s]"`` -> ``("Viscosity all", "Pa*s")``; no unit -> ``"-"``."""
    name, sep, unit = column.rpartition("/[")
    if not sep or not unit.endswith("]"):
        return column, "-"
    return name, unit[:-1]


def read_results(path: str | Path) -> pd.DataFrame:
    """Read a results table written by :meth:`PP_OCTP.store` (CSV or Excel).

    The table holds a header row with the names of the results, a ``unit`` row with their
    units (``-`` for dimensionless results) and the rows ``Mean``, ``std`` and ``# success``.
    Returns the numbers as a DataFrame indexed by ``Legend`` (``Mean``, ``std``,
    ``# success``) with the names as columns; ``table.attrs["units"]`` maps every column to
    its unit, e.g. ``table.loc["Mean", "Viscosity all"]`` in
    ``table.attrs["units"]["Viscosity all"]``.  Tables of older octp-pp versions, with the
    unit in the column title (``Viscosity all/[Pa*s]``), are read as well.
    """
    path = Path(path)
    if path.suffix.lower() in (".xlsx", ".xls"):
        raw = pd.read_excel(path, dtype=str, keep_default_na=False)
    else:
        raw = pd.read_csv(path, dtype=str, keep_default_na=False)
    legend = raw.columns[0]
    if len(raw) and raw.iloc[0, 0].strip().lower() == "unit":
        units = {name: unit.strip() or "-" for name, unit in zip(raw.columns[1:], raw.iloc[0, 1:])}
        raw = raw.iloc[1:]
    else:  # older octp-pp: "name/[unit]" column titles
        split = {column: _split_label(column) for column in raw.columns[1:]}
        raw = raw.rename(columns={column: name for column, (name, _) in split.items()})
        units = dict(split.values())
    table = raw.set_index(legend).apply(pd.to_numeric, errors="coerce")
    table.index.name = "Legend"
    table.attrs["units"] = units
    return table


def parse_octp(path: str | Path) -> dict:
    """Columns of an OCTP output file: ``.dat`` (``#Time`` header line) or GROMACS-style
    ``.xvg`` (first column ``Time``, the others named by their ``@ sN legend``)."""
    path = str(path)
    return dict(_core.parse_xvg(path) if path.endswith(".xvg") else _core.parse_octp_file(path))


def read_octp_header(path: str | Path) -> dict:
    """Return the OCTP 2.0 header of an output file.

    ``{"title": str | None, "notes": [str, ...], "meta": {KEY: value}}``;
    ``meta`` and ``notes`` are empty for OCTP 1.x files.
    """
    out: dict = {"title": None, "notes": [], "meta": {}}
    with open(path, encoding="utf-8", errors="replace") as fh:
        for raw in fh:
            line = raw.strip()
            if line.startswith("@"):
                continue  # xvg title, axis and legend lines
            if line.startswith("#Time") or (line and not line.startswith("#") and out["notes"]):
                break
            if not line.startswith("#"):
                continue  # OCTP 1.x free-text title line
            body = line[1:]
            if body.startswith(("NOTE:", "WARNING:")):
                out["notes"].append(body)
            elif body.startswith("TITLE:"):
                out["title"] = body.split(":", 1)[1].strip()
            elif ":" in body:
                key, value = body.split(":", 1)
                key = key.strip()
                if key.replace("_", "").isalnum() and key.upper() == key:
                    out["meta"][key] = value.strip()
    return out


def _species_counts(meta: dict) -> dict:
    """Parse ``SPECIES_MOLECULES: name=N ...`` into ``{name: N}``."""
    counts = {}
    for tok in meta.get("SPECIES_MOLECULES", "").split():
        if "=" in tok:
            name, n = tok.split("=", 1)
            counts[name] = int(n)
    return counts


LEGACY_OCTP_PP_VERSION = "0.2.7"   # last octp-pp release for OCTP 1.x output
SUPPORTED_OCTP_MAJOR = 2           # OCTP output format major version read by this octp-pp
# OCTP divides the MSDs of the self-diffusivity and Onsager files (all directions) by 6, so that
# their slope is the transport coefficient. The data and the fits keep this; the characteristic
# time and the plots use the mean squared displacement itself, 6x the file value.
MSD_DIVISOR_ALL = 6.0
_PRERELEASE_WARNED: set[str] = set()


class OCTPFormatError(ValueError):
    """Raised for OCTP output that this octp-pp version cannot process (OCTP 1.x)."""


def _legacy_error(path: str | Path) -> OCTPFormatError:
    return OCTPFormatError(
        f"'{path}' is OCTP 1.x LAMMPS output: its header has no '#OCTP_VERSION:' line. "
        f"This octp-pp version only reads OCTP {SUPPORTED_OCTP_MAJOR}.x output "
        f"(LAMMPS ordern/* fixes and the GROMACS Order-n module). To post-process OCTP 1.x "
        f"output, use octp-pp {LEGACY_OCTP_PP_VERSION}:  "
        f'pip install "octp-pp=={LEGACY_OCTP_PP_VERSION}"'
    )


def header_unit_system(header: dict) -> str | None:
    """Unit system stated by an OCTP 2.0 header, or ``None`` (OCTP 1.x file)."""
    if "UNITS" in header["meta"]:
        return header["meta"]["UNITS"].split()[0].lower()
    if "LAMMPS_UNITS" in header["meta"]:
        return header["meta"]["LAMMPS_UNITS"].split()[0].lower()
    for note in header["notes"]:  # legacy pre-UNITS GROMACS header fallback
        if note.startswith("NOTE: Time is in ps"):
            return "gromacs"
    return None


def octp_version(header: dict) -> tuple[int, ...] | None:
    """OCTP output format version from ``#OCTP_VERSION`` (``None`` if absent)."""
    value = header["meta"].get("OCTP_VERSION")
    if not value:
        return None
    try:
        return tuple(int(part) for part in value.split()[0].split("."))
    except ValueError as err:
        raise OCTPFormatError(f"Cannot parse '#OCTP_VERSION: {value}'") from err


def read_octp2_header(path: str | Path) -> dict:
    """Read the header of an OCTP 2.x output file.

    Raises :class:`OCTPFormatError` for OCTP 1.x output (use octp-pp 0.2.7) and for
    output of a newer OCTP major version (update octp-pp).  Pre-release OCTP 2.0 output
    without ``#OCTP_VERSION`` (but with a unit system in the header) is accepted with a
    warning.
    """
    header = read_octp_header(path)
    version = octp_version(header)
    if version is not None:
        if version[0] > SUPPORTED_OCTP_MAJOR:
            raise OCTPFormatError(
                f"'{path}' was written by OCTP {'.'.join(map(str, version))}; this octp-pp "
                f"version reads OCTP {SUPPORTED_OCTP_MAJOR}.x output. Update octp-pp."
            )
        if version[0] < SUPPORTED_OCTP_MAJOR:
            raise _legacy_error(path)
        return header
    if header_unit_system(header) is None:
        raise _legacy_error(path)
    if str(path) not in _PRERELEASE_WARNED:
        _PRERELEASE_WARNED.add(str(path))
        warnings.warn(f"'{path}' has no '#OCTP_VERSION' line (pre-release OCTP 2.0 output); "
                      "processing it as OCTP 2.0.", stacklevel=2)
    return header


def read_lammps_rdf(path: str | Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Read LAMMPS ``compute rdf`` output written by ``fix ave/time ... mode vector``.

    Returns ``(r, g, cn)`` with ``g`` and ``cn`` of shape (bins, pairs), in the compute
    order.  The file has one block per output step; with ``ave running`` (stated in its
    first line) the last block is the average over the run, otherwise the blocks are
    averaged.
    """
    blocks: list[list[list[float]]] = []
    with open(path, encoding="utf-8") as fh:
        first = fh.readline()
        for line in fh:
            parts = line.split()
            if not parts or parts[0].startswith("#"):
                continue
            if len(parts) == 2:          # block header: TimeStep Number-of-rows
                blocks.append([])
            elif blocks:
                blocks[-1].append([float(p) for p in parts])
    blocks = [b for b in blocks if b]
    if not blocks:
        raise ValueError(f"{path}: no RDF data")
    nrows = len(blocks[0])
    blocks = [b for b in blocks if len(b) == nrows]   # drop an unfinished last block
    data = np.array(blocks[-1]) if "ave one" not in first else np.mean(blocks, axis=0)
    if (data.shape[1] - 2) % 2:
        raise ValueError(f"{path}: expected the columns Row r (g cn)*pairs of compute rdf")
    return data[:, 1], data[:, 2::2], data[:, 3::2]


def read_gmx_rdf(path: str | Path) -> tuple[str | None, np.ndarray, dict[str, np.ndarray]]:
    """Read ``gmx rdf`` output (.xvg): ``(reference, r in nm, {selection: g(r)})``.

    The reference is the ``@ subtitle "reference ..."`` text, the selections the
    ``@ sN legend`` texts (e.g. ``name OW``).
    """
    ref, legends, rows = None, {}, []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            if s.startswith("@"):
                m = re.match(r'@\s*subtitle\s+"(?:reference\s+)?(.*)"', s)
                if m:
                    ref = m.group(1).strip()
                m = re.match(r'@\s*s(\d+)\s+legend\s+"(.*)"', s)
                if m:
                    legends[int(m.group(1))] = m.group(2).strip()
                continue
            rows.append([float(p) for p in s.split()])
    data = np.array(rows)
    if data.ndim != 2 or data.shape[1] < 2:
        raise ValueError(f"{path}: no RDF data")
    return ref, data[:, 0], {legends.get(j, f"col{j + 1}"): data[:, j + 1]
                             for j in range(data.shape[1] - 1)}


# ─── main class ──────────────────────────────────────────────────────────────

class PP_OCTP:
    """Post-process OCTP output files and average over multiple parallel runs.

    Parameters
    ----------
    folder:
        Root directory that contains the per-run sub-folders.
    f_runs:
        List of sub-folder names, e.g. ``['run_1', 'run_2', …]``.
    groups:
        OCTP group names in any order, e.g. ``['wat', 'Na', 'OH', 'SCN']``.
    dt:
        Timestep, a time quantity (e.g. ``2*si.FEMTO*si.SECOND``; a plain number in tau for
        reduced lj units).  Converts the ``TimeStep`` column of LAMMPS thermo files to time
        (thermo plots, :meth:`check_successful`); GROMACS ``.xvg`` files hold the time.
    units:
        Unit system of the simulation: a LAMMPS ``units`` style (``lj``, ``real``,
        ``metal``, ``si``, ``cgs``, ``electron``, ``micro``, ``nano``) or ``gromacs``.
        OCTP 2.0 files state their unit system in the header, which takes precedence (with a
        warning if ``units`` differs) and must be the same for all runs.  The thermo, volume
        and RDF files are read in the same unit system.  Without a header and ``units`` it is read
        from the simulation log (``units`` command in ``log.lammps``, or a GROMACS
        ``md.log``), else ``real`` is assumed.  OCTP 1.x output is rejected with an
        :class:`OCTPFormatError` (use octp-pp 0.2.7 for it).
    output_units:
        Unit system of :meth:`store` and :meth:`results_in`: ``si`` or any name accepted by
        ``units``.  Default: ``si``, and ``lj`` for a simulation in reduced lj units.
        Results are computed in SI internally (reduced units for lj without ``lj_scales``).
    lj_scales:
        Only for simulations in LAMMPS ``lj`` units: ``{"sigma": ..., "epsilon": ...,
        "mass": ...}`` as si-units quantities (see :func:`lj_unit_system`).  The reduced units
        then become physical units, with SI results and inputs as for the other unit
        systems.  Without ``lj_scales`` an lj simulation stays in reduced units: inputs such
        as ``length_scale`` and ``min_time`` are plain numbers (in sigma and tau), results
        are reduced numbers, and every conversion to SI raises an error.
    plotting:
        When ``True`` every method that supports it will create and display
        an interactive Plotly figure.
    figures:
        Optional shared figure dictionary.  Pass the same dict to multiple
        ``PP_OCTP`` instances so that their traces are accumulated into the
        same Plotly figures — replicating the matplotlib global-figure
        behaviour of the original class.  If omitted a fresh dict is created
        for this instance.
    error_propagation:
        Uncertainty in the ``std`` row of fitted results with two or more successful runs.
        ``False`` (default): the standard deviation between the runs.  ``True``: the fit
        error propagated to the mean, ``sqrt(sum(err_i**2)) / n``.  With a single run the
        ``std`` row always holds the propagated fit error of that run.  The fit error is
        the standard error of the slope of the MSD fit, propagated per run through the
        unit conversions, the Yeh-Hummer correction (including the error of the
        viscosity) and the conductivity sums.  Neighbouring MSD points are correlated, so
        the fit error is a lower bound; use it for several runs only once it is confirmed
        to agree with the scatter between runs.  The per-run values and fit errors are
        available from :meth:`per_run_results`.

    Units
    -----
    Inputs with a dimension are si-units quantities (``import si_units as si``), as in
    FeOs: ``dt=2*si.FEMTO*si.SECOND``, ``check_successful(15*si.NANO*si.SECOND)``,
    ``filter_time=0.5*si.PICO*si.SECOND``, ``length_scale=3*si.ANGSTROM``,
    ``min_time=10*si.PICO*si.SECOND``, ``min_displacement=2*si.ANGSTROM``, the molar mass of
    :meth:`molality` (``18.015*si.GRAM/si.MOL``) and the angles of :meth:`bond_angles`
    (``5*si.DEGREES``).  A plain number raises ``Missing units!``, a quantity of another
    dimension ``Wrong units!``.  Only reduced lj units (without ``lj_scales``) take plain
    numbers (for times and lengths, in tau and sigma).  Results are SI floats with
    the unit in the key (``Viscosity all/[Pa*s]``), and :meth:`store` writes the units in a
    row of their own (read back with :func:`read_results`).

    Fitting order
    -------------
    1. :meth:`coord_number` (optional): the RDFs, a guide for the characteristic length of
       every group (the size of the cage of neighbors, e.g. the coordination-shell radius).
    2. ``t_char = characteristic_time(length_scale=...)``: the characteristic time of every
       run, from the self-diffusion MSDs without a fit: the time after which the MSD of
       every group stays above the squared characteristic length.  Shorter times are not
       diffusive.
    3. :meth:`viscosity`, then :meth:`self_diffusivity` (its Yeh-Hummer correction uses the
       viscosity), :meth:`onsager_coeff`, the conductivities, ... in any order.  Every MSD
       fit takes the start of its fit window as the argument ``min_time``, normally
       ``min_time=t_char``.  Another value overrides it, e.g. ``min_time=20*si.PICO*si.SECOND``
       for all runs.
    """

    def __init__(
        self,
        folder: str | Path,
        f_runs: list[str],
        groups: list[str],
        dt=None,
        plotting: bool = False,
        figures: dict | None = None,
        units: str | None = None,
        output_units: str | None = None,
        error_propagation: bool = False,
        lj_scales: dict | None = None,
    ) -> None:
        self.f_folder = Path(folder)
        self.f_runs = list(f_runs)
        self.f_file = [self.f_folder / run for run in self.f_runs]

        self.filenames()
        self.changefit()
        self.groups = list(groups)
        self.plotting = plotting
        self.dt = dt
        if units is not None and units.strip().lower() not in UNIT_SYSTEMS:
            raise ValueError(f"Unknown units '{units}'; expected one of {UNIT_SYSTEMS}")
        self.units_arg = units.strip().lower() if units is not None else None
        # LAMMPS lj units with the SI value of sigma, epsilon and the mass (physical units)
        if lj_scales is not None and self.units_arg not in (None, "lj"):
            raise ValueError(f"lj_scales applies to LAMMPS lj units only, not to units='{units}'")
        self.lj_units = None if lj_scales is None else lj_unit_system(**lj_scales)
        self.units_name = self.units_arg or "real"   # resolved in mandatory_properties()
        self.units = self._unit_system(self.units_name)
        self.units_source = "units argument" if units is not None else "default"
        if output_units is not None and output_units.strip().lower() not in ("si",) + UNIT_SYSTEMS:
            raise ValueError(f"Unknown output_units '{output_units}'; expected 'si' or one "
                             f"of {UNIT_SYSTEMS}")
        self.output_units = None if output_units is None else output_units.strip().lower()

        self.results = pd.DataFrame()
        self.results["Legend"] = ["Mean", "std", "# success"]

        self.mandatory_ran = False
        self.error_propagation = bool(error_propagation)
        # per-run values and propagated fit errors of every fitted result, by result key
        self.per_run: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        # characteristic time per run (a time quantity, or tau for reduced lj units), as
        # returned by characteristic_time()
        self.t_char = None
        # shear viscosity per run (Pa*s, msd_type "all") and its fit error, set by viscosity()
        self.visc: np.ndarray | None = None
        self.visc_err: np.ndarray | None = None

        # Shared or private figure registry.  Pass the same dict to multiple
        # instances to accumulate traces across materials (mirrors matplotlib's
        # global plt.figure('name') behaviour).
        self.figures: dict[str, go.Figure] = {} if figures is None else figures

    # ── configuration ────────────────────────────────────────────────────────

    def filenames(
        self,
        volume: str | Path | None = "volume.dat",
        density: str | Path | None = "density.dat",
        thermo_prop_npt: str | Path | None = None,
        thermo_prop_nvt: str | Path | None = None,
        thermo_prop_nve: str | Path | None = None,
        diff_self: str | Path | None = "selfdiffusivity.dat",
        diff_onsager: str | Path | None = "onsagercoefficient.dat",
        viscosity: str | Path | None = "viscosity.dat",
        thermal_conductivity: str | Path | None = "thermconductivity.dat",
        soret: str | Path | None = "soret.dat",
        electrical_conductivity: str | Path | None = "electricalconductivity.dat",
        rdf: str | Path | list | None = None,
        bond_angle: str | Path | None = "bond_angle.dat",
        log: str | Path | None = "log.lammps",
    ) -> None:
        """Set (or reset to default) the output-file names used by each method.

        The thermo files (``thermo_prop_npt/nvt/nve``) default to ``<ensemble>_prod.dat``
        (LAMMPS ``fix ave/time`` output) or, for GROMACS output, ``<ensemble>_prod.xvg``
        (``gmx energy`` output); ``.xvg`` files are recognised by their extension.
        ``rdf`` (a name, glob pattern or list of them) defaults to ``rdf_lammps.dat``
        (LAMMPS) or ``rdf_gmx_*.xvg`` (GROMACS), see :meth:`coord_number`.
        """
        self.f_V = Path(volume if volume is not None else "volume.dat")
        self.f_density = Path(density if density is not None else "density.dat")
        self.f_thermo_prop_npt = Path(thermo_prop_npt) if thermo_prop_npt is not None else None
        self.f_thermo_prop_nvt = Path(thermo_prop_nvt) if thermo_prop_nvt is not None else None
        self.f_thermo_prop_nve = Path(thermo_prop_nve) if thermo_prop_nve is not None else None
        self.f_Ds = Path(diff_self if diff_self is not None else "selfdiffusivity.dat")
        self.f_DO = Path(diff_onsager if diff_onsager is not None else "onsagercoefficient.dat")
        self.f_visc = Path(viscosity if viscosity is not None else "viscosity.dat")
        self.f_conT = Path(thermal_conductivity if thermal_conductivity is not None else "thermconductivity.dat")
        self.f_soret = Path(soret if soret is not None else "soret.dat")
        self.f_econd = Path(electrical_conductivity if electrical_conductivity is not None
                            else "electricalconductivity.dat")
        self.f_rdf = (None if rdf is None else [Path(rdf)] if isinstance(rdf, (str, Path))
                      else [Path(x) for x in rdf])
        self.f_bond_angle = Path(bond_angle if bond_angle is not None else "bond_angle.dat")
        self.f_log = Path(log if log is not None else "log.lammps")

    def changefit(
        self,
        margin: float = 0.1,
        min_window: int = 15,
        max_window: int = 40,
        max_error: float = 0.05,
    ) -> None:
        """Adjust fitting parameters used by :meth:`diff_calculator`."""
        self.margin = margin
        self.min_window = min_window
        self.max_window = max_window
        self.max_error = max_error

    # ── internal figure helpers ───────────────────────────────────────────────

    def _get_fig(self, name: str) -> go.Figure:
        if name not in self.figures:
            self.figures[name] = go.Figure()
        return self.figures[name]

    def _show(self, name: str) -> None:
        if name in self.figures:
            self.figures[name].show()

    # ── pre-flight check ──────────────────────────────────────────────────────

    def check_successful(self, minimum_duration) -> None:
        """Drop runs whose NVT production phase is shorter than *minimum_duration*, a time
        quantity (e.g. ``15*si.NANO*si.SECOND``; a plain number in tau for reduced lj units)."""
        self._resolve_units()
        duration = self._as_si(minimum_duration, "time", "minimum_duration",
                               "15*si.NANO*si.SECOND") / self.units["time_s"]
        successful_runs = []
        for i, run in enumerate(self.f_runs):
            data = self._parse_thermo(self._thermo_path(i, "nvt"))
            if self._thermo_time(data)[-1] > duration:
                successful_runs.append(run)
        print(len(successful_runs), "statistically successful runs for", self.f_folder)
        self.f_runs = successful_runs
        self.f_file = [self.f_folder / run for run in self.f_runs]
        self.t_char = None  # per-run quantities belong to the old run list
        self.visc = self.visc_err = None
        self.per_run = {}

    # ── mandatory properties ──────────────────────────────────────────────────

    def mandatory_properties(self, filter_time=None, plotting: bool = False) -> None:
        """Compute volume, box size, temperature, and particle counts.

        This is called automatically by every optional method if it has not
        yet been run.  *filter_time* (a time quantity) smooths the plotted temperature, as in
        :meth:`read_thermoprop`.
        """
        self._resolve_units()

        # Volume and box size: volume file, else OCTP 2.0 header (#MEAN_VOLUME_NM3)
        volume = np.array([self._run_volume(i) for i in range(len(self.f_file))])
        box_length = volume ** (1 / 3)
        self.volume = volume
        self.box_length = box_length
        self.results["Volume/[m^3]"] = self.repacking_results(volume)
        self.results["Box size/[m]"] = self.repacking_results(box_length)
        
        # Temperature
        temperature = np.zeros(len(self.f_file))
        for i in range(len(self.f_file)):
            data = self._parse_thermo(self._thermo_path(i, "nvt"))
            temperature_i = np.array(data["c_T"])
            # K (epsilon/k_B for lj units: 1 in reduced units, the SI value with lj_scales)
            temperature[i] = float(np.mean(temperature_i)) * self.units["temperature_k"]

            if self.plotting or plotting:
                plot_data = np.copy(temperature_i)
                time = self._thermo_time(data)
                plot_data = self._time_filter(time, plot_data, filter_time)
                fig = self._get_fig("temperature NVT")
                fig.add_trace(go.Scatter(
                    x=time, y=plot_data,
                    name=self.f_runs[i],
                    line={"color": _color(i)},
                ))

        if self.plotting or plotting:
            fig = self._get_fig("temperature NVT")
            fig.update_layout(
                title="temperature NVT",
                xaxis_title=f"time ({self.units['time_label']})",
                yaxis_title="temperature (K)",
            )
            self._show("temperature NVT")

        self.temperature = temperature
        self.results["Temperature/[K]"] = [float(np.mean(temperature)), float(np.std(temperature)), len(self.f_file)]

        # Particle counts: OCTP 2.0 header (#SPECIES_MOLECULES, molecules per species) if
        # available, else the number of atoms per group from the first run's LAMMPS log
        # (correct for OCTP 1.x, whose MSDs are summed over atoms)
        counts = self._header_species_counts(0)
        particle_count_per_group = np.zeros(len(self.groups))
        if counts and all(g in counts for g in self.groups):
            for i, group in enumerate(self.groups):
                particle_count_per_group[i] = counts[group]
            self.N_source = "SPECIES_MOLECULES header"
        else:
            for i, group in enumerate(self.groups):
                particle_count_per_group[i] = _core.read_group_count(str(self.f_file[0] / self.f_log), group)
            self.N_source = "log file group atom count"
        self.N_per_group = particle_count_per_group
        self.N_tot = float(np.sum(particle_count_per_group))

        for i, group in enumerate(self.groups):
            self.results["Number of " + group] = [particle_count_per_group[i], 0, len(self.f_file)]

        self.mandatory_ran = True

    # ── OCTP 2.0 headers and unit systems ────────────────────────────────────

    def _octp_files(self, i: int) -> list[Path]:
        """Existing OCTP MSD output files of run *i*."""
        names = (self.f_Ds, self.f_DO, self.f_visc, self.f_conT, self.f_soret, self.f_econd)
        return [p for p in (self._octp(i, n) for n in names) if p.is_file()]

    def _octp(self, i: int, name: Path) -> Path:
        """OCTP output file *name* of run *i*; a missing ``.dat`` falls back to the
        ``.xvg`` of the same name (GROMACS Order-n module output in xvg style)."""
        path = self.f_file[i] / name
        if not path.is_file() and path.suffix == ".dat" and path.with_suffix(".xvg").is_file():
            return path.with_suffix(".xvg")
        return path

    def _header_species_counts(self, i: int) -> dict:
        for path in (self._octp(i, self.f_Ds), self._octp(i, self.f_DO),
                     self._octp(i, self.f_soret)):
            if path.is_file():
                counts = _species_counts(read_octp2_header(path)["meta"])
                if counts:
                    return counts
        return {}

    def _log_unit_system(self, i: int) -> str | None:
        """Unit system from the simulation log of run *i* (LAMMPS log or GROMACS md.log)."""
        for name in dict.fromkeys((self.f_log, Path("log.lammps"), Path("md.log"))):
            path = self.f_file[i] / name
            if path.is_file():
                style = _core.read_unit_style(str(path))
                if style:
                    return style
        return None

    def _resolve_units(self) -> None:
        """Pick the unit system of the simulation.

        1. the OCTP 2.0 file headers (written by the simulation itself),
        2. the ``units`` argument,
        3. the simulation log (``units`` command in log.lammps, or a GROMACS md.log),
        4. ``real`` (OCTP 1.x default), with a warning.

        The headers of all runs must agree (``TypeError``): the thermo, volume and RDF files
        state no unit system and are read in this one.
        """
        # every OCTP MSD file must be OCTP 2.0 output (OCTP 1.x -> OCTPFormatError)
        files = {}  # {unit system: the first file that states it}
        for i in range(len(self.f_file)):
            for path in self._octp_files(i):
                name = header_unit_system(read_octp2_header(path))
                if name:
                    files.setdefault(name, path)
        if len(files) > 1:
            raise TypeError("Different units! The OCTP files must all have the same unit system, got "
                            + ", ".join(f"'{name}' ({path})" for name, path in files.items())
                            + ". Post-process these runs separately.")
        from_header = next(iter(files), None)
        from_log = self._log_unit_system(0)
        if from_header and self.units_arg and from_header != self.units_arg:
            warnings.warn(f"units='{self.units_arg}' differs from the OCTP file headers "
                          f"('{from_header}'); using '{from_header}'.")
        if self.units_arg and from_log and from_log != self.units_arg and not from_header:
            warnings.warn(f"units='{self.units_arg}' differs from the simulation log "
                          f"('{from_log}'); using units='{self.units_arg}' as requested.")
        name = from_header or self.units_arg or from_log
        if name is None:
            warnings.warn("Unit system not found in OCTP headers or log files and no units "
                          "argument given; assuming LAMMPS 'real' units.")
            name = "real"
        self.units_name = name
        self.units_source = ("OCTP header" if from_header else "units argument"
                             if self.units_arg else "log file" if from_log else "default")
        if self.lj_units is not None and name != "lj":
            raise ValueError(f"lj_scales applies to LAMMPS lj units only; this simulation is "
                             f"in '{name}' units ({self.units_source})")
        self.units = self._unit_system(name)
        if self.units["reduced"]:
            warnings.warn("LAMMPS lj (reduced) units: inputs and results are reduced numbers "
                          "(the SI labels of the result keys do not apply; results_in() and "
                          "store() label them in lj units). Pass lj_scales={'sigma': ..., "
                          "'epsilon': ..., 'mass': ...} to PP_OCTP for SI units.")

    def _unit_system(self, name: str) -> dict:
        """Unit system *name*; ``lj`` is the physical one of ``lj_scales`` if given."""
        if name.strip().lower() == "lj" and self.lj_units is not None:
            return self.lj_units
        return unit_system(name)

    def _as_si(self, value, dimension: str, name: str, example: str | None = None):
        """SI value (float or array) of the input *name*, a si-units quantity of *dimension*.

        Reduced lj units take plain numbers (in sigma, tau, ...) and refuse quantities;
        physical units take quantities only (``Missing units!`` for a plain number).
        """
        unit, key, default_example = _DIMENSIONS[dimension]
        if not self.units["reduced"]:
            return _value_in(value, unit, name, dimension, example or default_example)
        if isinstance(value, (si.SIObject, si.Angle)):
            raise TypeError(
                f"{name}={value}: LAMMPS lj (reduced) units take plain numbers (in "
                f"{self.units[key[:-2] + '_label']}). A quantity with units needs the SI "
                "value of sigma, epsilon and the mass: PP_OCTP(..., lj_scales={"
                "'sigma': ..., 'epsilon': ..., 'mass': ...})."
            )
        return np.asarray(value, dtype=float) if np.ndim(value) else float(value)

    def _from_si(self, value, dimension: str):
        """A si-units quantity (a plain number for reduced lj units) of an SI value."""
        return value if self.units["reduced"] else value * _DIMENSIONS[dimension][0]

    def _thermo_path(self, i: int, ensemble: str = "nvt") -> Path:
        """Thermo file of run *i*: explicit name, else ``<ensemble>_prod.xvg`` for GROMACS
        output and ``<ensemble>_prod.dat`` (LAMMPS fix ave/time) otherwise."""
        if ensemble not in ("npt", "nvt", "nve"):
            raise ValueError(f"Invalid ensemble '{ensemble}'. Expected one of: npt, nve, nvt.")
        name = getattr(self, f"f_thermo_prop_{ensemble}")
        if name is None:
            name = Path(f"{ensemble}_prod.{'xvg' if self.units_name == 'gromacs' else 'dat'}")
        return self.f_file[i] / name

    def _native_per_ps(self) -> float:
        """Native time units per picosecond (1000 for LAMMPS real; 1 for lj, as a guess)."""
        return 1.0 if self.units["reduced"] else 1e-12 / self.units["time_s"]

    def _parse_thermo(self, path: str | Path) -> dict:
        """Read a thermo file: LAMMPS ``fix ave/time`` output or GROMACS ``gmx energy`` .xvg.

        Adds ``time`` (native time units; ``None`` for a LAMMPS file without ``dt``, see
        :meth:`_thermo_time`).  For .xvg files the GROMACS terms are also
        available under the LAMMPS-style names used by octp-pp: ``c_T`` (Temperature),
        ``c_P`` (Pressure), ``v_TotEn`` (Total Energy), ``v_PotEn`` (Potential),
        ``v_Volume`` (Volume) and ``v_Density`` (Density).
        """
        path = Path(path)
        if not path.is_file():
            raise FileNotFoundError(f"Thermo file not found: {path}")
        if path.suffix == ".xvg":
            data = dict(_core.parse_xvg(str(path)))
            for alias, term in (("c_T", "Temperature"), ("c_P", "Pressure"),
                                ("v_TotEn", "Total Energy"), ("v_PotEn", "Potential"),
                                ("v_Volume", "Volume"), ("v_Density", "Density")):
                if term in data:
                    data.setdefault(alias, data[term])
            data["time"] = np.array(data["Time"]) * self._native_per_ps()  # xvg time in ps
        else:
            data = dict(_core.parse_thermoprop(str(path)))
            data["time"] = (None if self.dt is None else np.array(data["TimeStep"])
                            * self._as_si(self.dt, "time", "dt", "2*si.FEMTO*si.SECOND")
                            / self.units["time_s"])
        return data

    def _thermo_time(self, data: dict) -> np.ndarray:
        """Time (native units) of a thermo file read by :meth:`_parse_thermo`."""
        if data["time"] is None:
            raise TypeError("dt is required to convert the TimeStep column of the LAMMPS "
                            "thermo files to time: PP_OCTP(..., dt=2*si.FEMTO*si.SECOND), the "
                            "timestep of the run.")
        return np.asarray(data["time"])

    def _time_filter(self, time: np.ndarray, values: np.ndarray, filter_time) -> np.ndarray:
        """Exponentially weighted moving average over a window of *filter_time*.

        *filter_time* is a time quantity (a plain number in tau for reduced lj units).  The
        window is converted to the native time unit of the data (``time`` is in native
        units, e.g. fs for LAMMPS real, ps for GROMACS) and then to a number of samples;
        windows shorter than one sample leave the data unchanged.  Used for plotted data
        only.
        """
        values = np.asarray(values, dtype=float)
        if filter_time is None or len(time) < 2:
            return values
        spacing = float(time[1] - time[0])
        window = self._as_si(filter_time, "time", "filter_time") / self.units["time_s"]
        if spacing <= 0 or window <= spacing:
            return values
        return pd.DataFrame(values).ewm(span=window / spacing).mean().values.flatten()

    @staticmethod
    def _ensemble_key(name: str, unit: str, ensemble: str) -> str:
        """Result key; non-NVT ensembles get a suffix (e.g. ``Tot Energy NVE/[kJ]``)."""
        return f"{name}/[{unit}]" if ensemble == "nvt" else f"{name} {ensemble.upper()}/[{unit}]"

    def _file_units(self, header: dict) -> dict:
        """Unit system of one OCTP file (its own header, else the resolved system)."""
        return self._unit_system(header_unit_system(header) or self.units_name)

    def _run_volume(self, i: int) -> float:
        """Box volume (m^3) of run *i*."""
        if (self.f_file[i] / self.f_V).is_file():
            return _core.parse_volume_density(str(self.f_file[i] / self.f_V)) * self.units["volume_m3"]
        for path in self._octp_files(i):
            meta = read_octp2_header(path)["meta"]
            if "MEAN_VOLUME_NM3" in meta:
                return float(meta["MEAN_VOLUME_NM3"].split()[0]) * 1e-27
            if "MEAN_VOLUME_SIGMA3" in meta:  # lj units
                return float(meta["MEAN_VOLUME_SIGMA3"].split()[0]) * self.units["volume_m3"]
        raise FileNotFoundError(
            f"No volume file ({self.f_file[i] / self.f_V}) and no #MEAN_VOLUME_NM3 header "
            f"in the OCTP files of {self.f_file[i]}"
        )

    # ── convenience wrapper kept for backward compatibility ───────────────────

    def read_thermoprop(
        self,
        property: str,
        ensemble: str = "nvt",
        plotting: bool = False,
        filter_time=None,
    ) -> list[np.ndarray]:
        """Read a property from thermo property files for ALL runs at once.
        
        Parameters
        ----------
        property : str
            The property name to extract from the thermo files.
        ensemble : str
            The ensemble type: 'nve', 'nvt', or 'npt'. Default is 'nvt'.
        plotting : bool
            Whether to create a plot with data from all runs. Default is False.
        filter_time : time quantity or None
            Window of the exponentially weighted moving average of the plotted data, e.g.
            ``0.5*si.PICO*si.SECOND`` (a plain number in tau for reduced lj units).  None
            (default): no filtering.
            
        Returns
        -------
        list[np.ndarray]
            List of numpy arrays, one for each run, containing the raw property data.
            Filtering is only applied to plotted data, not to the returned arrays.
            
        Raises
        ------
        ValueError
            If the ensemble is not one of 'nve', 'nvt', 'npt'.
        FileNotFoundError
            If any thermo property file does not exist.
        KeyError
            If the requested property is not in any of the files.
        """
        valid_ensembles = {"nve", "nvt", "npt"}
        if ensemble not in valid_ensembles:
            raise ValueError(f"Invalid ensemble '{ensemble}'. Expected one of: {', '.join(sorted(valid_ensembles))}.")
        
        result = []
        for i in range(len(self.f_file)):
            filepath = self._thermo_path(i, ensemble)
            data = self._parse_thermo(filepath)
            if property not in data:
                available = ", ".join(sorted(data))
                raise KeyError(
                    f"Property '{property}' not in '{filepath}'. "
                    f"Available data: {available}"
                )
            
            result.append(np.array(data[property]))
            
            # Plot if requested - apply filtering only to plotted data
            if self.plotting or plotting:
                time = self._thermo_time(data)
                plot_data = np.array(data[property])
                plot_data = self._time_filter(time, plot_data, filter_time)
                fig = self._get_fig(f"{property} {ensemble}")
                fig.add_trace(go.Scatter(
                    x=time, y=plot_data,
                    name=self.f_runs[i],
                    line={"color": _color(i)},
                ))
        
        # Configure and show the plot
        if self.plotting or plotting:
            fig = self._get_fig(f"{property} {ensemble}")
            fig.update_layout(
                title=f"{property} ({ensemble})",
                xaxis_title=f"time ({self.units['time_label']})",
                yaxis_title=property,
            )
            self._show(f"{property} {ensemble}")
        
        return result

    # ── optional scalar/time-series properties ────────────────────────────────

    def pressure(
        self,
        plotting: bool = False,
        ensemble: str = "nvt",
        filter_time=None,
        print_per_run: bool = False,
    ) -> None:
        """Compute average pressure (Pa) over the production run.
        
        Parameters
        ----------
        filter_time : time quantity or None
            Window of the exponentially weighted moving average of the plotted data, e.g.
            ``0.5*si.PICO*si.SECOND`` (a plain number in tau for reduced lj units).  None
            (default): no filtering.
        print_per_run : bool
            Whether to print the pressure for each run. Default is False.
        """
        if not self.mandatory_ran:
            self.mandatory_properties(filter_time=filter_time, plotting=plotting)

        pressure_list = []
        for i in range(len(self.f_file)):
            data = self._parse_thermo(self._thermo_path(i, ensemble))
            pressure_i = np.array(data["c_P"]) * self.units["pressure_pa"]
            pressure_list.append(float(np.mean(pressure_i)))

            if print_per_run:
                print(f"Pressure for run {self.f_runs[i]}: {pressure_list[-1]:.6e} Pa")

            if self.plotting or plotting:
                time = self._thermo_time(data)
                pressure_plot = self._time_filter(time, pressure_i, filter_time)
                fig = self._get_fig(f"pressure {ensemble}")
                fig.add_trace(go.Scatter(
                    x=time, y=pressure_plot * 1e-5,
                    name=f"{self.f_runs[i]}, p_ave={pressure_list[-1]*1e-5:.2f} bar",
                    line={"color": _color(i)},
                ))

        if self.plotting or plotting:
            fig = self._get_fig(f"pressure {ensemble}")
            fig.update_layout(
                title=f"pressure ({ensemble})",
                xaxis_title=f"time ({self.units['time_label']})",
                yaxis_title="pressure (bar)",
            )
            self._show(f"pressure {ensemble}")

        self.results[self._ensemble_key("Pressure", "Pa", ensemble)] = [
            float(np.mean(pressure_list)), float(np.std(pressure_list)), len(self.f_file)
        ]

    def tot_energy(
        self,
        plotting: bool = False,
        ensemble: str = "nvt",
        filter_time=None,
        print_per_run: bool = False,
    ) -> None:
        """Compute average total energy (kJ).
        
        Parameters
        ----------
        filter_time : time quantity or None
            Window of the exponentially weighted moving average of the plotted data, e.g.
            ``0.5*si.PICO*si.SECOND`` (a plain number in tau for reduced lj units).  None
            (default): no filtering.
        print_per_run : bool
            Whether to print the total energy for each run. Default is False.
        """
        if not self.mandatory_ran:
            self.mandatory_properties(filter_time=filter_time, plotting=plotting)

        conversion_factor = self.units["energy_kj_per_mol"]
        total_energy_list = []
        for i in range(len(self.f_file)):
            data = self._parse_thermo(self._thermo_path(i, ensemble))
            total_energy_i = np.array(data["v_TotEn"])
            total_energy_list.append(float(np.mean(total_energy_i) * conversion_factor))

            if print_per_run:
                print(f"Total energy for run {self.f_runs[i]}: {total_energy_list[-1]:.6e} kJ")

            if self.plotting or plotting:
                time = self._thermo_time(data)
                total_energy_plot = self._time_filter(time, total_energy_i, filter_time) * conversion_factor
                fig = self._get_fig(f"total energy {ensemble}")
                fig.add_trace(go.Scatter(
                    x=time, y=total_energy_plot,
                    name=self.f_runs[i],
                    line={"color": _color(i)},
                ))

        if self.plotting or plotting:
            fig = self._get_fig(f"total energy {ensemble}")
            fig.update_layout(
                title=f"total energy ({ensemble})",
                xaxis_title=f"time ({self.units['time_label']})",
                yaxis_title="total energy (kJ)",
            )
            self._show(f"total energy {ensemble}")

        self.results[self._ensemble_key("Tot Energy", "kJ", ensemble)] = [
            float(np.mean(total_energy_list)), float(np.std(total_energy_list)), len(self.f_file)
        ]

    def pot_energy(
        self,
        plotting: bool = False,
        ensemble: str = "nvt",
        filter_time=None,
        print_per_run: bool = False,
    ) -> None:
        """Compute average potential energy (kJ).
        
        Parameters
        ----------
        filter_time : time quantity or None
            Window of the exponentially weighted moving average of the plotted data, e.g.
            ``0.5*si.PICO*si.SECOND`` (a plain number in tau for reduced lj units).  None
            (default): no filtering.
        print_per_run : bool
            Whether to print the potential energy for each run. Default is False.
        """
        if not self.mandatory_ran:
            self.mandatory_properties(filter_time=filter_time, plotting=plotting)

        conversion_factor = self.units["energy_kj_per_mol"]
        potential_energy_list = []
        for i in range(len(self.f_file)):
            data = self._parse_thermo(self._thermo_path(i, ensemble))
            potential_energy_i = np.array(data["v_PotEn"])
            potential_energy_list.append(float(np.mean(potential_energy_i) * conversion_factor))

            if print_per_run:
                print(f"Potential energy for run {self.f_runs[i]}: {potential_energy_list[-1]:.6e} kJ")

            if self.plotting or plotting:
                time = self._thermo_time(data)
                potential_energy_plot = self._time_filter(time, potential_energy_i, filter_time) * conversion_factor
                fig = self._get_fig(f"potential energy {ensemble}")
                fig.add_trace(go.Scatter(
                    x=time, y=potential_energy_plot,
                    name=self.f_runs[i],
                    line={"color": _color(i)},
                ))

        if self.plotting or plotting:
            fig = self._get_fig(f"potential energy {ensemble}")
            fig.update_layout(
                title=f"potential energy ({ensemble})",
                xaxis_title=f"time ({self.units['time_label']})",
                yaxis_title="potential energy (kJ)",
            )
            self._show(f"potential energy {ensemble}")

        self.results[self._ensemble_key("Potential Energy", "kJ", ensemble)] = [
            float(np.mean(potential_energy_list)), float(np.std(potential_energy_list)), len(self.f_file)
        ]

    def density(self, print_per_run: bool = False) -> None:
        """Compute average density (kg/m³) from the NPT ensemble.
        
        Parameters
        ----------
        print_per_run : bool
            Whether to print the density for each run. Default is False.
        """
        if not self.mandatory_ran:
            self.mandatory_properties()

        density_list = []
        for i in range(len(self.f_file)):
            if (self.f_file[i] / self.f_density).is_file():
                density_value = _core.parse_volume_density(str(self.f_file[i] / self.f_density)) * 1000.0
            else:  # GROMACS: Density term (kg/m^3) of the NPT gmx energy output
                data = self._parse_thermo(self._thermo_path(i, "npt"))
                if "Density" not in data:
                    raise KeyError(f"No density file and no 'Density' term in "
                                   f"{self._thermo_path(i, 'npt')}")
                density_value = float(np.mean(data["Density"]))
            density_list.append(density_value)
            
            if print_per_run:
                print(f"Density for run {self.f_runs[i]}: {density_list[-1]:.6e} kg/m^3")
        
        self.results["Density/[kg/m^3]"] = [
            float(np.mean(density_list)), float(np.std(density_list)), len(self.f_file)
        ]

    def molarity(self, group: str, print_per_run: bool = False) -> None:
        """Compute molarity of *group* in mol/l_solution.
        
        Parameters
        ----------
        group : str
            The group name to compute molarity for.
        print_per_run : bool
            Whether to print the molarity for each run. Default is False.
        """
        if not self.mandatory_ran:
            self.mandatory_properties()

        if group not in self.groups:
            raise ValueError(f"Group '{group}' not in groups: {self.groups}")

        idx = self.groups.index(group)
        particle_count = self.N_per_group[idx]
        molarity = (particle_count / co.N_A) / (self.volume * 1000.0)
        
        if print_per_run:
            for i in range(len(self.f_file)):
                molarity_i = (particle_count / co.N_A) / (self.volume[i] * 1000.0)
                print(f"Molarity of {group} for run {self.f_runs[i]}: {molarity_i:.6e} mol/l")
        
        self.results[f"Molarity {group}/[mol/l]"] = [
            float(np.mean(molarity)), float(np.std(molarity)), len(self.f_file)
        ]

    def molality(self, group: str, solvent_group: str, molecular_weight_solvent, print_per_run: bool = False) -> None:
        """Compute molality of *group* in mol/kg_solvent.
        
        Parameters
        ----------
        group : str
            The group name to compute molality for.
        solvent_group : str
            The solvent group name.
        molecular_weight_solvent : molar mass quantity
            Molar mass of the solvent, e.g. ``18.015*si.GRAM/si.MOL``.
        print_per_run : bool
            Whether to print the molality for each run. Default is False.
        """
        if not self.mandatory_ran:
            self.mandatory_properties()

        if group not in self.groups:
            raise ValueError(f"Group '{group}' not in groups: {self.groups}")
        if solvent_group not in self.groups:
            raise ValueError(f"Solvent group '{solvent_group}' not in groups: {self.groups}")

        idx = self.groups.index(group)
        particle_count = self.N_per_group[idx]
        idx_s = self.groups.index(solvent_group)
        solvent_particle_count = self.N_per_group[idx_s]
        molar_mass = _value_in(molecular_weight_solvent, si.KILOGRAM / si.MOL,
                               "molecular_weight_solvent", "molar mass", "18.015*si.GRAM/si.MOL")
        molality = particle_count / (solvent_particle_count * molar_mass)
        
        if print_per_run:
            print(f"Molality of {group} for run {self.f_runs[0]}: {molality:.6e} mol/kg")
        
        self.results[f"Molality {group}/[mol/kg]"] = [float(molality), 0, len(self.f_file)]

    # ── structural properties ─────────────────────────────────────────────────

    def _rdf_paths(self, k: int) -> list[Path]:
        """RDF files of run *k*: the names or glob patterns of :meth:`filenames` (``rdf``),
        else ``rdf_gmx_*.xvg`` (``gmx rdf``) for GROMACS and ``rdf_lammps.dat`` (LAMMPS
        ``compute rdf`` with ``fix ave/time ... mode vector``) otherwise."""
        specs = self.f_rdf or [Path("rdf_gmx_*.xvg" if self.units_name == "gromacs"
                                    else "rdf_lammps.dat")]
        paths = sorted({p for s in specs for p in self.f_file[k].glob(str(s))})
        if not paths:
            raise FileNotFoundError(
                f"No RDF file {[str(s) for s in specs]} in {self.f_file[k]}. Set the names "
                "with filenames(rdf=...).")
        return paths

    def _rdf_group(self, name: str, atoms: dict | None) -> str:
        """Group of a ``gmx rdf`` selection (``name OW`` or ``OW``) via *atoms*."""
        bare = name.split()[-1] if name.startswith("name ") else name
        for key in (name, bare):
            if atoms and key in atoms:
                return atoms[key]
        if bare in self.groups:
            return bare
        raise ValueError(
            f"gmx rdf selection '{name}' is not a group {self.groups}. Map it with "
            f"atoms={{'{bare}': <group>}} (the selected atom must occur once per molecule).")

    def _read_rdfs(self, k: int, pairs: list[str] | None, atoms: dict | None) -> dict:
        """``{pair: (r, g(r), coordination number)}`` of run *k*, r in the file's length unit.

        A pair ``A-B`` is the distribution of B around A, its coordination number the mean
        number of B within r of an A.  LAMMPS gives the coordination number itself; for
        ``gmx rdf`` it is 4 pi rho_B int g r^2 dr with rho_B = N_B / V (N_B molecules of
        group B, so the selected atom must occur once per molecule).
        """
        out = {}
        for path in self._rdf_paths(k):
            if path.suffix == ".xvg":
                ref, r, columns = read_gmx_rdf(path)
                if ref is None:
                    raise ValueError(f"{path}: no '@ subtitle \"reference ...\"' line")
                a = self._rdf_group(ref, atoms)
                volume = self.volume[k] / self.units["volume_m3"]
                for sel, g in columns.items():
                    b = self._rdf_group(sel, atoms)
                    rho = self.N_per_group[self.groups.index(b)] / volume
                    cn = 4.0 * np.pi * rho * inter.cumulative_trapezoid(r ** 2 * g, x=r, initial=0.0)
                    out[f"{a}-{b}"] = (r, g, cn)
            else:
                r, gs, cns = read_lammps_rdf(path)
                if pairs is None or len(pairs) != gs.shape[1]:
                    raise ValueError(
                        f"{path} holds {gs.shape[1]} RDF pairs without names: pass "
                        f"pairs=['A-B', ...] in the order of the compute rdf command "
                        f"(got {pairs}).")
                for label, g, cn in zip(pairs, gs.T, cns.T):
                    out[label] = (r, g, cn)
        return out

    @staticmethod
    def _first_shell(r: np.ndarray, g: np.ndarray, cn: np.ndarray, smoothing: float,
                     min_drop: float) -> tuple[float, float, float, float]:
        """First peak (r, g) and first minimum (r, coordination number) of one RDF.

        Walks along g(r), smoothed with a Gaussian of standard deviation *smoothing* (unit of
        *r*).  The highest point so far is the first peak once the curve has dropped *min_drop*
        below it, and the lowest point after it the first minimum once the curve has risen
        *min_drop* above it, so smaller wiggles before, on and after the peak do not count.
        Both are then read from g(r) itself, within *smoothing* of the place found.  NaN if
        the curve never drops or rises that much.
        """
        width = smoothing / (r[1] - r[0])  # in bins
        smooth = gaussian_filter1d(g, width, mode="nearest") if width > 0 else g
        dropped = np.flatnonzero(smooth < np.maximum.accumulate(smooth) - min_drop)
        if dropped.size == 0:
            return (np.nan,) * 4
        after = smooth[dropped[0]:]
        risen = np.flatnonzero(after > np.minimum.accumulate(after) + min_drop)
        if risen.size == 0:
            return (np.nan,) * 4
        peak = int(np.argmax(smooth[:dropped[0]]))
        low = int(dropped[0]) + int(np.argmin(after[:risen[0]]))
        n = round(width)
        lo = max(peak - n, 0)
        peak = lo + int(np.argmax(g[lo:peak + n + 1]))
        lo = max(low - n, peak)
        low = lo + int(np.argmin(g[lo:low + n + 1]))
        return float(r[peak]), float(g[peak]), float(r[low]), float(cn[low])

    def coord_number(
        self,
        pairs: list[str] | None = None,
        atoms: dict | None = None,
        solvent: str | None = None,
        plotting: bool = False,
        smoothing=None,
        min_drop: float = 0.1,
        interpolate_spline: int | None = None,
        min_value: float = 1e-6,
        print_per_run: bool = False,
    ) -> None:
        """RDFs, first-shell radius and coordination numbers from the RDF output of the
        MD engine (OCTP 2 has no RDF of its own).

        Reads per run (file names: :meth:`filenames`, ``rdf``)

        * LAMMPS: ``rdf_lammps.dat``, written by ``compute rdf`` and ``fix ave/time ...
          c_rdf[*] mode vector``. Its columns hold no pair names: pass *pairs* in the order
          of the ``compute rdf`` command, e.g. ``compute rdf all rdf 200 1 1 3 1`` with
          ``pairs=["wat-wat", "na-wat"]``. With ``ave running`` the last block (the average
          over the run) is used, otherwise the mean of all blocks. The coordination number
          is the one of LAMMPS.
        * GROMACS: ``rdf_gmx_*.xvg``, written by ``gmx rdf -ref ... -sel ...``. The pair is
          named from the reference (``@ subtitle``) and the selections (legends). Map atom
          names to groups with *atoms*, e.g. ``{"OW": "SOL"}``; a name equal to a group
          needs no entry. The coordination number is 4 pi rho_B int g(r) r^2 dr, with
          rho_B = N_B / V (so the selected atom must occur once per molecule of B).

        A pair ``A-B`` is the distribution of B around A, and its coordination number the
        mean number of B within the first shell of an A. Stores per pair, as mean and std
        over the runs:

        * ``RDF peak location A-B/[m]`` and ``RDF peak height A-B``: the first peak;
        * ``Coord Number location A-B/[m]``: the first minimum after it, the radius of the
          first coordination shell (a characteristic length for :meth:`characteristic_time`);
        * ``Coord Number value A-B``: the coordination number at that radius.

        The search ignores noise: it runs on the smoothed g(r), and a maximum is the first peak
        only once g(r) drops *min_drop* below it, a minimum only once g(r) rises *min_drop*
        above it.  The peak can be lower than 1 (ions of equal charge).  A pair without such a
        peak and minimum gives NaN.  Check dilute pairs (ion-ion) by eye: with few samples the
        noise can exceed *min_drop*.
        ``self.rdf_df`` holds the radius ``r`` (file units) and, per pair, the mean and std
        of g(r) (``g(r)_m_A-B``, ``g(r)_e_A-B``) and of the coordination number
        (``coor_m_A-B``, ``coor_e_A-B``) on the grid of the first run.

        Parameters
        ----------
        pairs : list of str
            LAMMPS only: names ``"A-B"`` of the RDF pairs in compute order.
        atoms : dict
            GROMACS only: ``{atom name or selection: group}``.
        solvent : str or None
            Only the pairs with this group, e.g. ``"wat"``: the RDFs that show the
            characteristic lengths.  Default: all pairs.
        plotting : bool
            Plot g(r) and the coordination number per pair.
        smoothing : length quantity (plain number in sigma for reduced lj units)
            Standard deviation of the Gaussian that smooths g(r) for the search (not for the
            plots and the stored values; 0 times a length: none).  Default
            ``0.1*si.ANGSTROM`` (0.03 sigma).
        min_drop : float
            Drop of g(r) after the first peak, and rise after the first minimum, that a wiggle
            must reach to count.  Default 0.1.
        interpolate_spline : int or None
            Subdivisions per bin for an Akima interpolation of g(r) before the search
            (None, 0 or 1: none).
        min_value : float
            Onset of g(r) for the interpolation (linear below it). Default 1e-6.
        print_per_run : bool
            Print the first-shell radius and coordination number of every run.
        """
        if not self.mandatory_ran:
            self.mandatory_properties()

        runs = [self._read_rdfs(k, pairs, atoms) for k in range(len(self.f_file))]
        labels = list(runs[0])
        for k, run in enumerate(runs[1:], start=1):
            if list(run) != labels:
                raise ValueError(f"Run {self.f_runs[k]} has RDF pairs {list(run)}, run "
                                 f"{self.f_runs[0]} has {labels}")

        if solvent is not None:
            labels = [p for p in labels
                      if p.startswith(f"{solvent}-") or p.endswith(f"-{solvent}")]
            if not labels:
                raise ValueError(f"No RDF pair with the solvent '{solvent}' in {list(runs[0])}")

        r_common = runs[0][labels[0]][0]
        if interpolate_spline is not None and interpolate_spline > 1 and len(r_common) > 1:
            r_common = np.linspace(r_common[0], r_common[-1],
                                   (len(r_common) - 1) * interpolate_spline + 1)
        to_m = self.units["length_m"]
        if smoothing is None:
            smoothing = 0.03 if self.units["reduced"] else 0.1 * si.ANGSTROM
        smoothing = self._as_si(smoothing, "length", "smoothing", "0.1*si.ANGSTROM") / to_m
        df = pd.DataFrame({"r": r_common})

        for pair in labels:
            shells = np.full((len(runs), 4), np.nan)
            g_runs, cn_runs = [], []
            for k, run in enumerate(runs):
                r, g, cn = run[pair]
                if interpolate_spline is not None and interpolate_spline > 1 and len(r) > 1:
                    g_new = Akima1DInterpolator(r, g)(r_common)
                    # no Akima overshoot below the onset of g(r)
                    onset = np.flatnonzero(g > min_value)
                    if onset.size:
                        below = r_common < r[onset[0]]
                        g_new[below] = np.interp(r_common[below], r, g)
                    g, cn, r = g_new, np.interp(r_common, r, cn), r_common
                shells[k] = self._first_shell(r, g, cn, smoothing, min_drop)
                g_runs.append(np.interp(r_common, r, g, left=0.0, right=np.nan))
                cn_runs.append(np.interp(r_common, r, cn, left=0.0, right=np.nan))
                if print_per_run:
                    print(f"First shell {pair} in run {self.f_runs[k]}: "
                          f"r_min={shells[k, 2]:.6e}, coordination number={shells[k, 3]:.6e}")

            self.results[f"RDF peak location {pair}/[m]"] = self.repacking_results(shells[:, 0] * to_m)
            self.results[f"RDF peak height {pair}"] = self.repacking_results(shells[:, 1])
            self.results[f"Coord Number location {pair}/[m]"] = self.repacking_results(shells[:, 2] * to_m)
            self.results[f"Coord Number value {pair}"] = self.repacking_results(shells[:, 3])

            df[f"g(r)_m_{pair}"] = np.mean(g_runs, axis=0)
            df[f"g(r)_e_{pair}"] = np.std(g_runs, axis=0)
            df[f"coor_m_{pair}"] = np.mean(cn_runs, axis=0)
            df[f"coor_e_{pair}"] = np.std(cn_runs, axis=0)

            if self.plotting or plotting:
                self._plot_rdf(pair, runs, shells)
        self.rdf_df = df

    def _plot_rdf(self, pair: str, runs: list[dict], shells: np.ndarray) -> None:
        name = f"RDF {pair}"
        if name not in self.figures:
            self.figures[name] = make_subplots(specs=[[{"secondary_y": True}]])
            self.figures[name].update_layout(
                title=name, xaxis_title=f"Radius ({self.units['length_label']})")
            self.figures[name].update_yaxes(title_text="g(r)", secondary_y=False)
            self.figures[name].update_yaxes(title_text="Coordination number", secondary_y=True)
        fig = self.figures[name]
        for k, run in enumerate(runs):
            r, g, cn = run[pair]
            fig.add_trace(go.Scatter(x=r, y=g, name=self.f_runs[k],
                                     line={"color": _color(k)}), secondary_y=False)
            fig.add_trace(go.Scatter(x=r, y=cn, name=self.f_runs[k], showlegend=False,
                                     line={"color": _color(k), "dash": "dot"}),
                          secondary_y=True)
        loc, val = self.repacking_results(shells[:, 2]), self.repacking_results(shells[:, 3])
        if np.isfinite(loc[0]):
            fig.add_trace(go.Scatter(
                x=[loc[0]], y=[val[0]], mode="markers", name="First shell (mean ± std)",
                # without a type plotly reads the value as a percentage
                error_x={"type": "constant", "value": loc[1], "visible": True},
                error_y={"type": "constant", "value": val[1], "visible": True},
                marker={"color": "red", "size": 10}), secondary_y=True)
            fig.update_yaxes(range=[0, max(1.0, 2.5 * val[0])], secondary_y=True)
        fig.update_yaxes(range=[0, None], secondary_y=False)
        self._show(name)


    def bond_angles(
        self,
        start=None,
        stop=None,
        plotting: bool = False,
        smoothing_width=None,
    ) -> None:
        """Plot and store bond-angle distributions.

        Parameters
        ----------
        start, stop : angle quantity or None
            Range of the angle axis of the plot, e.g. ``90*si.DEGREES``.  None: automatic.
        smoothing_width : angle quantity or None
            Smoothing width of the angle distribution, e.g. ``5*si.DEGREES``.  None (default):
            no smoothing.
        """
        if not self.mandatory_ran:
            self.mandatory_properties()
        start, stop, smoothing_width = (
            None if value is None else _value_in(value, si.DEGREES, name, "angle", "5*si.DEGREES")
            for value, name in ((start, "start"), (stop, "stop"),
                                (smoothing_width, "smoothing_width"))
        )

        for i in range(len(self.f_file)):
            data = _core.parse_bond_angle(str(self.f_file[i] / self.f_bond_angle))
            angle = np.array(data["Coord"])
            prob = np.array(data["Count/Total"])

            if smoothing_width is not None:
                # Calculate angle spacing between data points (in degrees)
                if len(angle) > 1:
                    angle_spacing = angle[1] - angle[0]
                else:
                    angle_spacing = 1.0  # fallback to 1 degree if only one data point
                # Only filter if smoothing_width is larger than the angle spacing
                if smoothing_width > angle_spacing:
                    # Convert smoothing_width (degrees) to number of data points
                    span = smoothing_width / angle_spacing
                    prob = pd.DataFrame(prob).ewm(span=span).mean().values.flatten()

            if self.plotting or plotting:
                fig = self._get_fig("bond angles")
                fig.add_trace(go.Scatter(
                    x=angle, y=prob,
                    name=self.f_runs[i],
                    line={"color": _color(i)},
                ))

        if self.plotting or plotting:
            fig = self._get_fig("bond angles")
            fig.update_layout(
                title="bond angles",
                xaxis_title="angle (degrees)",
                yaxis_title="Probability",
                xaxis={"range": [start, stop]},
            )
            self._show("bond angles")

    # ── transport properties ──────────────────────────────────────────────────

    def viscosity(self, min_time=None, msd_type: str = "all", plotting: bool = False,
                  print_per_run: bool = False) -> None:
        """Compute viscosity (Pa·s) using specified MSD type.

        Args:
            min_time: Start of the fit window, a time quantity (one value, or one per run
                     as returned by :meth:`characteristic_time`); plain numbers in tau for
                     reduced lj units.  Normally ``min_time=t_char``.  Required.
            plotting: Whether to generate plots
            msd_type: Type of MSD to use. Options: xx, yy, zz, xy, xz, yz, off, all, all2, bulkvisc
                     Default: 'all', which uses a traceless pressure tensor as in:
                     Jamali et al. 2019 https://doi.org/10.1021/acs.jcim.8b00939
                     all2 uses the method taken from:
                     Franco & Firoozabadi 2023 https://doi.org/10.1021/acs.jpcb.3c04994
            print_per_run : bool
                Whether to print the viscosity for each run. Default is False.


        """
        if not self.mandatory_ran:
            self.mandatory_properties()
        t_min = self._fit_start(min_time)

        valid_msd_types = {"xx", "yy", "zz", "xy", "xz", "yz", "off", "all", "all2", "bulkvisc"}
        if msd_type not in valid_msd_types:
            raise ValueError(
                f"Invalid msd_type {msd_type!r}. Expected one of: "
                f"{', '.join(sorted(valid_msd_types))}."
            )
            
        

        viscosity = np.zeros(len(self.f_file))
        viscosity_error = np.zeros(len(self.f_file))

        for i in range(len(self.f_file)):
            data = parse_octp(self._octp(i, self.f_visc))
            time = np.array(data["Time"])
            # OCTP LAMMPS: slope/T in pressure*time units; the OCTP GROMACS module
            # already applies the SI prefactor (slope/T in Pa*s)
            file_units = self._file_units(read_octp2_header(self._octp(i, self.f_visc)))
            conversion_factor = (1.0 if file_units["name"] == "gromacs"
                                 else file_units["viscosity"]) / self._native_temperature(i, file_units)

            msd_key = msd_type
            if not msd_key.startswith("MSD_"):
                msd_key = f"MSD_{msd_type}"
            
            msd_data = np.array(data[msd_key])
            slope, slope_error, time_fit, fit = self.diff_calculator(
                time, msd_data, min_time=t_min[i] / file_units["time_s"], return_error=True)
            viscosity[i] = slope * conversion_factor
            viscosity_error[i] = abs(slope_error * conversion_factor)

            if print_per_run:
                print(f"Viscosity ({msd_type}) for run {self.f_runs[i]}: {viscosity[i]:.6e} Pa*s")

            if self.plotting or plotting:
                fig = self._get_fig(f"viscosity {msd_type}")
                fig.add_trace(go.Scatter(
                    x=time, y=np.abs(msd_data) * conversion_factor,
                    mode="markers", name=self.f_runs[i],
                    marker={"color": _color(i), "size": 4},
                ))
                fig.add_trace(go.Scatter(
                    x=time_fit, y=fit * conversion_factor,
                    mode="lines", showlegend=False,
                    line={"color": _color(i), "dash": "dot"},
                ))

        if self.plotting or plotting:
            fig = self._get_fig(f"viscosity {msd_type}")
            fig.update_layout(
                title=f"viscosity {msd_type}",
                xaxis_title=f"time ({self.units['time_label']})",
                yaxis_title=f"MSD pressure fluctuations (Pa·s·{self.units['time_label']})",
                xaxis_type="log",
                yaxis_type="log",
            )
            self._show(f"viscosity {msd_type}")
        if msd_type == "all":
            self.visc = viscosity
            self.visc_err = viscosity_error
        self._store(f"Viscosity {msd_type}/[Pa*s]", viscosity, viscosity_error)

    def thermal_conductivity(self, min_time=None, plotting: bool = False,
                             print_per_run: bool = False) -> None:
        """Compute thermal conductivity (W/(m·K)).

        Parameters
        ----------
        min_time : time quantity, one value or one per run (plain numbers in tau for reduced
            lj units)
            Start of the fit window: MSD points at shorter times are not fitted.  Normally
            the characteristic time, ``min_time=t_char`` with
            ``t_char = characteristic_time(...)``; another value overrides it, e.g.
            ``min_time=20*si.PICO*si.SECOND``.  Required.
        plotting : bool
            Whether to generate plots. Default is False.
        print_per_run : bool
            Whether to print the thermal conductivity for each run. Default is False.
        """
        if not self.mandatory_ran:
            self.mandatory_properties()

        t_min = self._fit_start(min_time)
        thermal_conductivity = np.zeros(len(self.f_file))
        thermal_conductivity_error = np.zeros(len(self.f_file))

        for i in range(len(self.f_file)):
            data = parse_octp(self._octp(i, self.f_conT))
            time = np.array(data["Time"])
            msd_all = np.array(data["MSD_all"])
            file_units = self._file_units(read_octp2_header(self._octp(i, self.f_conT)))
            conversion_factor = (file_units["thermal_conductivity"]
                                 / self._native_temperature(i, file_units) ** 2)

            slope, slope_error, time_fit, fit = self.diff_calculator(
                time, msd_all, min_time=t_min[i] / file_units["time_s"], return_error=True)
            thermal_conductivity[i] = slope * conversion_factor
            thermal_conductivity_error[i] = abs(slope_error * conversion_factor)

            if print_per_run:
                print(f"Thermal conductivity for run {self.f_runs[i]}: {thermal_conductivity[i]:.6e} W/(m*K)")

            if self.plotting or plotting:
                fig = self._get_fig("thermal conductivity")
                fig.add_trace(go.Scatter(
                    x=time, y=np.abs(msd_all) * conversion_factor,
                    mode="markers", name=self.f_runs[i],
                    marker={"color": _color(i), "size": 4},
                ))
                fig.add_trace(go.Scatter(
                    x=time_fit, y=fit * conversion_factor,
                    mode="lines", showlegend=False,
                    line={"color": _color(i), "dash": "dot"},
                ))

        if self.plotting or plotting:
            fig = self._get_fig("thermal conductivity")
            fig.update_layout(
                title="thermal conductivity",
                xaxis_title=f"time ({self.units['time_label']})",
                yaxis_title=f"MSD heat flux fluctuations (W·{self.units['time_label']}/m/K)",
                xaxis_type="log",
                yaxis_type="log",
            )
            self._show("thermal conductivity")

        self._store("Thermal conductivity/[W/(m*K)]", thermal_conductivity, thermal_conductivity_error)

    def soret(
        self,
        min_time=None,
        convective: bool = False,
        plotting: bool = False,
        print_per_run: bool = False,
    ) -> None:
        """Compute unprimed heat-mass Onsager coefficients L_iq (K/(m·s)) from ``soret.dat``.

        Parameters
        ----------
        min_time : time quantity, one value or one per run (plain numbers in tau for reduced
            lj units)
            Start of the fit window: MSD points at shorter times are not fitted.  Normally
            the characteristic time, ``min_time=t_char`` with
            ``t_char = characteristic_time(...)``; another value overrides it, e.g.
            ``min_time=20*si.PICO*si.SECOND``.  Required.
        """
        if not self.mandatory_ran:
            self.mandatory_properties()

        t_min = self._fit_start(min_time)
        prefix = "MSDconvect__" if convective else "MSD__"
        for group in self.groups:
            l_iq = np.zeros(len(self.f_file))
            l_iq_error = np.zeros(len(self.f_file))
            for i in range(len(self.f_file)):
                path = self._octp(i, self.f_soret)
                file_units = self._file_units(read_octp2_header(path))
                data = parse_octp(path)
                time = np.array(data["Time"])
                msd_iq = np.array(data[f"{prefix}{group}_q"])
                slope, slope_error, time_fit, fit = self.diff_calculator(
                    time, msd_iq, min_time=t_min[i] / file_units["time_s"], return_error=True,
                )
                factor = (1.0 if file_units["reduced"]
                          else file_units["temperature_k"]
                          / (file_units["length_m"] * file_units["time_s"]))
                l_iq[i] = slope * factor
                l_iq_error[i] = abs(slope_error * factor)

                if print_per_run:
                    print(f"Soret L_{group}q in run {self.f_runs[i]}: {l_iq[i]:.6e} K/(m*s)")

                if self.plotting or plotting:
                    fig_name = f"Soret {group}"
                    fig = self._get_fig(fig_name)
                    fig.add_trace(go.Scatter(
                        x=time, y=np.abs(msd_iq), mode="markers", name=self.f_runs[i],
                        marker={"color": _color(i), "size": 4},
                    ))
                    fig.add_trace(go.Scatter(
                        x=time_fit, y=np.abs(fit), mode="lines", showlegend=False,
                        line={"color": _color(i), "dash": "dot"},
                    ))

            if self.plotting or plotting:
                fig_name = f"Soret {group}"
                fig = self._get_fig(fig_name)
                fig.update_layout(
                    title=fig_name,
                    xaxis_title=f"time ({self.units['time_label']})",
                    yaxis_title=f"|MSD_{group}_q| (K/{self.units['length_label']})",
                    xaxis_type="log", yaxis_type="log",
                )
                self._show(fig_name)

            self._store(f"Soret L_{group}q/[K/(m*s)]", l_iq, l_iq_error)

    def characteristic_time(
        self,
        length_scale=None,
        solvent: str | None = None,
        plotting: bool = False,
    ):
        """Characteristic time ``t_char`` of the system, from the self-diffusion MSDs (no fit).

        Every transport coefficient is the long-time slope of a mean squared displacement
        (MSD).  At short times a molecule moves ballistically and then rattles in the cage of
        its neighbors: its MSD is not linear in time yet, and a fit there biases the slope.  A
        molecule has left its cage once its MSD exceeds ``L**2``, with ``L`` the size of the
        cage, estimated from the RDFs of the groups to the solvent (e.g. the coordination-shell
        radius of :meth:`coord_number`).  In other systems the geometry sets ``L``: for
        diffusion in a porous medium, for example, ``L**2`` is the squared pore radius.

        1. For every group and run, find the time after which the diffusion MSD per particle
           (6x the value of the OCTP self-diffusivity file, which holds MSD/6) stays above
           ``L**2``.
        2. ``t_char`` of a run is the largest of these times over the groups (the slowest
           group).

        Pass ``t_char`` as ``min_time`` to every MSD fit (viscosity, self-diffusivity,
        Onsager coefficients, conductivities, ...), so that none of them uses points at
        ``t < t_char``.  Stores ``Characteristic length <group>/[m]`` and
        ``Characteristic time/[s]``, and ``self.t_char``.

        Parameters
        ----------
        length_scale : length quantity, dict or None
            Characteristic length ``L``: one value for all groups, or a dict ``{group: L}``,
            e.g. ``3*si.ANGSTROM`` from the RDFs by eye, or the pore radius in a porous
            medium (plain numbers in sigma for reduced lj units).  ``None`` (default) takes
            the coordination-shell radii (first RDF minimum) found by :meth:`coord_number`,
            which must have run.
        solvent : str or None
            Solvent of the :meth:`coord_number` results to use when ``length_scale`` is
            None and coordination numbers around several solvents were computed.
        plotting : bool
            Plot the MSD per molecule of every group (mean of the runs) with ``L**2`` and
            ``t_char``.  Default False.

        Returns
        -------
        t_char : time quantity with one value per run (plain numbers in tau for reduced lj
            units), e.g. ``t_char / (si.PICO*si.SECOND)`` in ps.
        """
        if not self.mandatory_ran:
            self.mandatory_properties()

        lengths = self._characteristic_lengths(length_scale, solvent)
        msd_runs = self._self_msds()
        n_runs = len(msd_runs)

        # The OCTP files hold MSD/6 (slope = D), so the mean squared displacement is 6x the
        # file value (MSD_DIVISOR_ALL).
        t_char = np.zeros(n_runs)
        for i, (time, msds, file_units) in enumerate(msd_runs):
            time_si = 1.0 if file_units["reduced"] else file_units["time_s"]
            length_si = 1.0 if file_units["reduced"] else file_units["length_m"]
            for group, msd in msds.items():
                below = np.flatnonzero(MSD_DIVISOR_ALL * msd < (lengths[group] / length_si) ** 2)
                if below.size and below[-1] == len(msd) - 1:
                    raise ValueError(
                        f"The MSD of group '{group}' in run {self.f_runs[i]} ends below the "
                        f"squared characteristic length ({lengths[group]:.4e})^2: the run is "
                        "too short to reach the diffusive regime, or the length is too large."
                    )
                crossing = time[below[-1] + 1] if below.size else time[0]
                t_char[i] = max(t_char[i], crossing * time_si)
        self.t_char = self._from_si(t_char, "time")
        self.characteristic_length = lengths
        for group in self.groups:
            self.results[f"Characteristic length {group}/[m]"] = [lengths[group], 0.0, n_runs]
        self.results["Characteristic time/[s]"] = self.repacking_results(t_char)

        if self.plotting or plotting:
            name = "Characteristic time"
            self.figures[name] = go.Figure()
            fig = self.figures[name]
            file_units = msd_runs[0][2]
            time_si = 1.0 if file_units["reduced"] else file_units["time_s"]
            length_si = 1.0 if file_units["reduced"] else file_units["length_m"]
            n = min(len(time) for time, _, _ in msd_runs)
            time = msd_runs[0][0][:n]
            for j, group in enumerate(self.groups):
                msd = MSD_DIVISOR_ALL * np.mean([msds[group][:n] for _, msds, _ in msd_runs], axis=0)
                fig.add_trace(go.Scatter(x=time, y=msd, mode="lines", name=f"MSD {group}",
                                         line={"color": _color(j)}))
            for length in dict.fromkeys(lengths.values()):   # one line per distinct length
                members = [j for j, g in enumerate(self.groups) if lengths[g] == length]
                fig.add_hline(y=(length / length_si) ** 2,
                              line={"color": _color(members[0]) if len(members) == 1 else "gray", "dash": "dash"},
                              annotation_text="L² " + ", ".join(self.groups[j] for j in members),
                              annotation_position="top left")
            fig.add_vline(x=float(np.mean(t_char)) / time_si, line={"color": "black", "dash": "dot"},
                          annotation_text="t_char", annotation_position="bottom right")
            fig.update_layout(
                title="Characteristic time: MSD per molecule (mean of the runs), L² and t_char",
                xaxis_title=f"time ({self.units['time_label']})",
                yaxis_title=f"MSD per molecule ({self.units['length_label']}^2)",
                xaxis_type="log", yaxis_type="log",
            )
            self._show(name)
        return self.t_char

    def _self_msds(self) -> list[tuple[np.ndarray, dict, dict]]:
        """Per run: time, ``{group: MSD per molecule / 6}`` (file units) and the file units."""
        msd_runs = []
        for i in range(len(self.f_file)):
            data = parse_octp(self._octp(i, self.f_Ds))
            header = read_octp2_header(self._octp(i, self.f_Ds))
            # OCTP 2.0 MSDs are per molecule (#MSD_DIVIDED_BY: N_i)
            per_molecule = header["meta"].get("MSD_DIVIDED_BY") == "N_i"
            msds = {
                group: np.array(data[f"MSD__{group}"]) / (1.0 if per_molecule else self.N_per_group[j])
                for j, group in enumerate(self.groups)
            }
            msd_runs.append((np.array(data["Time"]), msds, self._file_units(header)))
        return msd_runs

    def self_diffusivity(
        self,
        min_time=None,
        YH_correction: bool = False,
        min_displacement=None,
        plotting: bool = False,
        print_per_run: bool = False,
    ) -> None:
        """Compute self-diffusion coefficients (m²/s) for every group.

        The MSDs are fitted from ``min_time`` on, normally the characteristic time
        ``t_char`` of :meth:`characteristic_time`.

        With ``YH_correction`` the Yeh-Hummer finite-size correction
        ``xi k_B T / (6 pi eta L_box)`` (``xi = 2.837297``) is added, with the shear viscosity
        ``eta`` of the last :meth:`viscosity` call with ``msd_type="all"``, which must have
        run first.

        Parameters
        ----------
        min_time : time quantity, one value or one per run (plain numbers in tau for reduced
            lj units)
            Start of the fit window: MSD points at shorter times are not fitted.  Normally
            the characteristic time, ``min_time=t_char`` with
            ``t_char = characteristic_time(...)``; another value overrides it, e.g.
            ``min_time=20*si.PICO*si.SECOND``.  Required.
        YH_correction : bool
            Whether to apply the Yeh-Hummer correction. Default is False.
        min_displacement : length quantity or None
            Minimum root mean squared displacement, e.g. ``2*si.ANGSTROM`` (a plain number in
            sigma for reduced lj units): MSD points whose MSD (6x the file value, as plotted)
            is below ``min_displacement**2`` are not fitted.  If the fit fails, it is retried
            without this filter (with a warning).  None (default): no filter.
        plotting : bool
            Whether to create plots. Default is False.
        print_per_run : bool
            Whether to print the self-diffusivity for each run. Default is False.
        """
        if not self.mandatory_ran:
            self.mandatory_properties()
        t_min = self._fit_start(min_time)

        msd_runs = self._self_msds()
        n_runs = len(msd_runs)

        # Yeh-Hummer correction with the viscosity of viscosity()
        yh_correction = np.zeros(n_runs)
        yh_error = np.zeros(n_runs)
        if YH_correction:
            if self.visc is None:
                raise RuntimeError(
                    "YH_correction needs the shear viscosity: run viscosity(min_time=..., "
                    "msd_type='all') first."
                )
            xi = 2.837297
            k_b = 1.0 if self.units["reduced"] else co.k
            yh_correction = xi * k_b * self.temperature / (6.0 * np.pi * self.visc * self.box_length)
            yh_error = np.abs(yh_correction * self.visc_err / self.visc)

        for j, group in enumerate(self.groups):
            self_diffusivity = np.zeros(n_runs)
            fit_error = np.zeros(n_runs)

            for i, (time, msds, file_units) in enumerate(msd_runs):
                mean_squared_displacement = msds[group]
                conversion_factor = file_units["diffusivity"]
                slope, slope_error, time_fit, fit = self.diff_calculator(
                    time, mean_squared_displacement,
                    min_displacement=self._min_msd_root(min_displacement, file_units),
                    min_time=t_min[i] / file_units["time_s"], return_error=True)
                self_diffusivity[i] = slope * conversion_factor + yh_correction[i]
                fit_error[i] = np.hypot(slope_error * conversion_factor, yh_error[i])

                if print_per_run:
                    print(f"Self diffusivity for {group} in run {self.f_runs[i]}: {self_diffusivity[i]:.6e} m^2/s")

                if self.plotting or plotting:
                    fig_name = f"D_self {group}"
                    fig = self._get_fig(fig_name)
                    fig.add_trace(go.Scatter(  # the MSD per molecule: 6x the file value (MSD/6)
                        x=time, y=MSD_DIVISOR_ALL * mean_squared_displacement,
                        mode="markers", name=self.f_runs[i],
                        marker={"color": _color(i), "size": 4},
                    ))
                    fig.add_trace(go.Scatter(
                        x=time_fit, y=MSD_DIVISOR_ALL * fit,
                        mode="lines", showlegend=False,
                        line={"color": _color(i), "dash": "dot"},
                    ))

            if self.plotting or plotting:
                fig_name = f"D_self {group}"
                fig = self._get_fig(fig_name)
                fig.update_layout(
                    title=fig_name,
                    xaxis_title=f"time ({self.units['time_label']})",
                    yaxis_title=f"MSD per molecule {group} ({self.units['length_label']}^2)",
                    xaxis_type="log",
                    yaxis_type="log",
                )
                self._show(fig_name)

            label = (
                f"Self diffusivity YH_cor {group}/[m^2/s]"
                if YH_correction
                else f"Self diffusivity {group}/[m^2/s]"
            )
            self._store(label, self_diffusivity, fit_error)

    def onsager_coeff(
        self,
        min_time=None,
        min_displacement=None,
        plotting: bool = False,
        print_per_run: bool = False,
    ) -> None:
        """Compute Onsager coefficients (m²/s) for all group pairs.

        Parameters
        ----------
        min_time : time quantity, one value or one per run (plain numbers in tau for reduced
            lj units)
            Start of the fit window: MSD points at shorter times are not fitted.  Normally
            the characteristic time, ``min_time=t_char`` with
            ``t_char = characteristic_time(...)``; another value overrides it, e.g.
            ``min_time=20*si.PICO*si.SECOND``.  Required.
        min_displacement : length quantity or None
            Minimum root mean squared displacement, e.g. ``2*si.ANGSTROM`` (a plain number in
            sigma for reduced lj units): MSD points whose MSD (6x the file value, as plotted)
            is below ``min_displacement**2`` are not fitted.  If the fit fails, it is retried
            without this filter (with a warning).  None (default): no filter.
        plotting : bool
            Whether to create plots. Default is False.
        print_per_run : bool
            Whether to print the Onsager coefficient for each run. Default is False.
        """
        if not self.mandatory_ran:
            self.mandatory_properties()

        t_min = self._fit_start(min_time)
        total_particle_count = self.N_tot

        for i, group1 in enumerate(self.groups):
            for j_offset in range(len(self.groups) - i):
                group2 = self.groups[i + j_offset]
                onsager_coefficient = np.zeros(len(self.f_file))
                onsager_error = np.zeros(len(self.f_file))

                for k in range(len(self.f_file)):
                    data = parse_octp(self._octp(k, self.f_DO))
                    header = read_octp2_header(self._octp(k, self.f_DO))
                    file_units = self._file_units(header)
                    # OCTP 2.0 MSDs are already divided by N_total (#MSD_DIVIDED_BY: N_total)
                    divisor = (1.0 if header["meta"].get("MSD_DIVIDED_BY") == "N_total"
                               else total_particle_count)
                    time = np.array(data["Time"])

                    key = f"MSD__{group1}_{group2}"
                    alt = f"MSD__{group2}_{group1}"
                    if key in data:
                        diffusivity_data = np.array(data[key]) / divisor
                    elif alt in data:
                        diffusivity_data = np.array(data[alt]) / divisor
                    else:
                        raise KeyError(
                            f"Onsager column not found for {group1}-{group2}"
                        )

                    conversion_factor = file_units["diffusivity"]
                    slope, slope_error, time_fit, fit = self.diff_calculator(
                        time, diffusivity_data,
                        min_displacement=self._min_msd_root(min_displacement, file_units),
                        min_time=t_min[k] / file_units["time_s"], return_error=True)
                    onsager_coefficient[k] = slope * conversion_factor
                    onsager_error[k] = abs(slope_error * conversion_factor)

                    if print_per_run:
                        print(f"Onsager coefficient for {group1}-{group2} in run {self.f_runs[k]}: {onsager_coefficient[k]:.6e} m^2/s")

                    if self.plotting or plotting:
                        fig_name = f"D_Onsag {group1} {group2}"
                        fig = self._get_fig(fig_name)
                        fig.add_trace(go.Scatter(  # 6x the file value (MSD/(6 N_total))
                            x=time, y=MSD_DIVISOR_ALL * np.abs(diffusivity_data),
                            mode="markers", name=self.f_runs[k],
                            marker={"color": _color(k), "size": 4},
                        ))
                        fig.add_trace(go.Scatter(
                            x=time_fit, y=MSD_DIVISOR_ALL * np.abs(fit),
                            mode="lines", showlegend=False,
                            line={"color": _color(k), "dash": "dot"},
                        ))

                if self.plotting or plotting:
                    fig_name = f"D_Onsag {group1} {group2}"
                    fig = self._get_fig(fig_name)
                    fig.update_layout(
                        title=fig_name,
                        xaxis_title=f"time ({self.units['time_label']})",
                        yaxis_title=f"|MSD {group1} {group2}| / N_total ({self.units['length_label']}^2)",
                        xaxis_type="log",
                        yaxis_type="log",
                    )
                    self._show(fig_name)

                self._store(f"Onsager {group1}{group2}/[m^2/s]", onsager_coefficient, onsager_error)

    # ── output ────────────────────────────────────────────────────────────────

    def results_in(self, output_units: str | None = None) -> pd.DataFrame:
        """Return the results converted to *output_units* (default: ``self.output_units``).

        ``si`` returns the internal SI results.  Any other unit system relabels and
        rescales every ``name/[SI unit]`` column (mean and std); dimensionless and
        concentration columns are unchanged.  The default is ``si``, and ``lj`` for reduced
        lj units.  Reduced lj results have no SI value: any other unit system raises an
        error (unless ``lj_scales`` was given), and ``lj`` output needs a simulation in lj
        units.
        """
        sim_reduced = bool(self.units["reduced"])
        target = output_units or self.output_units or ("lj" if sim_reduced else "si")
        target = target.strip().lower()
        if target == "si" and not sim_reduced:
            return self.results.copy()
        u = self._unit_system(target) if target != "si" else unit_system("si")
        if sim_reduced and target != "lj":
            raise ValueError(f"Results in reduced lj units cannot be converted to '{target}': "
                             "pass lj_scales={'sigma': ..., 'epsilon': ..., 'mass': ...} to PP_OCTP "
                             "for physical units.")
        if u["reduced"] != sim_reduced:
            raise ValueError("lj output needs a simulation in lj units (or lj_scales).")
        labels = {k[:-6]: v for k, v in u.items() if k.endswith("_label")}
        out = pd.DataFrame({"Legend": self.results["Legend"]})
        for col in self.results.columns:
            if col == "Legend":
                continue
            values = list(self.results[col])
            name, sep, unit = col.rpartition("/[")
            unit = unit.rstrip("]")
            if sep and unit == "K" and u["name"] == "lj":
                factor = 1.0 if u["reduced"] else u["temperature_k"]
                values[0] = values[0] / factor
                values[1] = values[1] / factor
                col = f"{name}/[epsilon/k_B]"
            elif sep and unit in _SI_LABELS:
                key, template = _SI_LABELS[unit]
                factor = 1.0 if u["reduced"] else u[key]
                values[0] = values[0] / factor
                values[1] = values[1] / factor
                col = f"{name}/[{template.format(**labels)}]"
            out[col] = values
        return out

    def store(
        self,
        location: str | Path | None = None,
        name: str = "postprocessed",
        for_excel: bool = False,
        output_units: str | None = None,
    ) -> None:
        """Save the results to CSV (default) or Excel in *output_units* (see :meth:`results_in`).

        The first row holds the names of the results, the second row (``unit``) their units
        (``-`` for dimensionless results), followed by the rows ``Mean``, ``std`` and
        ``# success``.  :func:`read_results` reads the table back with its units.
        """
        if location is None:
            location = self.f_folder
        else:
            location = Path(location)
        table = self.results_in(output_units)
        split = [_split_label(column) for column in table.columns[1:]]
        table.columns = ["Legend", *(name for name, _ in split)]
        unit_row = pd.DataFrame([["unit", *(unit for _, unit in split)]], columns=table.columns)
        table = pd.concat([unit_row, table], ignore_index=True)
        if for_excel:
            table.to_excel(str(location / f"{name}.xlsx"), index=False)
        else:
            table.to_csv(str(location / f"{name}.csv"), index=False)

    # ── core numerical methods ────────────────────────────────────────────────

    def diff_calculator(
        self,
        time: np.ndarray,
        mean_squared_displacement: np.ndarray,
        min_displacement: float = 0.0,
        min_time: float = 0.0,
        return_error: bool = False,
    ) -> tuple:
        """Fit MSD data to extract a transport coefficient (native units of the file).

        The low-level fit used by the MSD methods, on plain arrays in the native units of
        an OCTP file, so ``min_displacement`` and ``min_time`` are plain numbers in these
        units too (the MSD methods convert their quantities).  Thin wrapper around the Rust
        implementation, which searches the log-log window
        with a slope closest to 1 (within ``max_error``) and fits a straight line to the
        MSD in that window.  If fitting fails with min_displacement > 0, it retries with
        min_displacement=0.0 and issues a warning.

        Parameters
        ----------
        time : np.ndarray
            Time values for MSD data (native time unit of the file).
        mean_squared_displacement : np.ndarray
            MSD values corresponding to time.
        min_displacement : float
            Root of the smallest fitted MSD value, in the native unit of the MSD array:
            points with ``|MSD| < min_displacement**2`` are removed before the fit.
            Default 0.0.
        min_time : float
            Points with ``time < min_time`` (native time unit) are removed before the fit.
            The MSD methods pass their ``min_time`` argument, converted to the native unit.
            Default 0.0.
        return_error : bool
            Also return the standard error of the fitted slope.  Default False.

        Returns
        -------
        ``(slope, time_fit, fit)``, or ``(slope, slope_error, time_fit, fit)`` with
        ``return_error=True``.  ``slope_error`` is the standard error of the least-squares
        slope; neighbouring MSD points are correlated, so it underestimates the
        statistical error and is only a lower bound.
        """
        diffusion_coefficient, slope_error, time_fit, fit = _core.diff_calculator(
            time.tolist(), mean_squared_displacement.tolist(),
            self.margin, self.min_window, self.max_window, self.max_error,
            min_displacement, min_time,
        )

        # If it failed (NaN) and min_displacement > 0, retry with 0.0
        if np.isnan(diffusion_coefficient) and min_displacement > 0:
            warnings.warn("The fit failed with the min_displacement filter (MSD values below "
                          f"{min_displacement ** 2:.4g}, native units of the file); retrying without it.")
            diffusion_coefficient, slope_error, time_fit, fit = _core.diff_calculator(
                time.tolist(), mean_squared_displacement.tolist(),
                self.margin, self.min_window, self.max_window, self.max_error,
                0.0, min_time,
            )

        if return_error:
            return diffusion_coefficient, slope_error, np.array(time_fit), np.array(fit)
        return diffusion_coefficient, np.array(time_fit), np.array(fit)

    def repacking_results(self, transport_property_array: np.ndarray) -> list:
        """Return [nanmean, nanstd, n_finite] for an array of transport properties."""
        mean, std, n = _core.repacking_results(transport_property_array.tolist())
        return [mean, std, n]

    def _store(self, label: str, values: np.ndarray, errors: np.ndarray) -> None:
        """Store a fitted result: per-run values and fit errors, and the results row.

        The ``std`` row is the propagated fit error for a single successful run.  For more
        runs it is the standard deviation between the runs, or with ``error_propagation``
        the fit error propagated to the mean.
        """
        values = np.asarray(values, dtype=float)
        errors = np.asarray(errors, dtype=float)
        self.per_run[label] = (values, errors)
        row = self.repacking_results(values)
        ok = np.isfinite(values)
        if row[2] == 1:
            row[1] = float(errors[ok][0])
        elif row[2] > 1 and self.error_propagation:
            row[1] = float(np.sqrt(np.sum(errors[ok] ** 2)) / row[2])
        self.results[label] = row

    def per_run_results(self) -> pd.DataFrame:
        """Per-run values and propagated fit errors of all fitted results (SI units).

        One row per result and run, with columns ``result``, ``run``, ``value`` and
        ``fit_error``.
        """
        rows = [
            {"result": label, "run": run, "value": value, "fit_error": error}
            for label, (values, errors) in self.per_run.items()
            for run, value, error in zip(self.f_runs, values, errors)
        ]
        return pd.DataFrame(rows, columns=["result", "run", "value", "fit_error"])

    def _fit_start(self, min_time) -> np.ndarray:
        """Start of the fit window of every run, in s (tau for reduced lj units)."""
        if min_time is None:
            raise TypeError(
                "min_time is required: the start of the fit window of the MSD, a time "
                "quantity (one value, or one per run). Normally the characteristic time: "
                "t_char = characteristic_time(length_scale=...), then min_time=t_char. "
                "Override it with, e.g., min_time=20*si.PICO*si.SECOND."
            )
        values = np.atleast_1d(np.asarray(self._as_si(min_time, "time", "min_time"), dtype=float))
        n_runs = len(self.f_file)
        if values.size == 1:
            return np.full(n_runs, values[0])
        if values.shape != (n_runs,):
            raise ValueError(f"min_time has {values.size} values for {n_runs} runs: give one "
                             "value, or one per run (as characteristic_time() returns)")
        return values

    def _min_msd_root(self, min_displacement, file_units: dict) -> float:
        """Root of the smallest fitted file value of a diffusion or Onsager MSD (native length).

        The files hold MSD/6 (``MSD_DIVISOR_ALL``), so ``MSD >= d**2`` is
        ``file value >= (d / sqrt(6))**2``.
        """
        if min_displacement is None:
            return 0.0
        d = float(self._as_si(min_displacement, "length", "min_displacement"))
        return d / file_units["length_m"] / np.sqrt(MSD_DIVISOR_ALL)

    def _native_temperature(self, i: int, file_units: dict) -> float:
        """Temperature of run *i* in the temperature unit of an OCTP file (K, epsilon/k_B)."""
        return self.temperature[i] / file_units["temperature_k"]

    def _characteristic_lengths(self, length_scale, solvent: str | None) -> dict:
        """Characteristic length (m, or sigma for lj units) of every group.

        From *length_scale* (one value for all groups, or a dict per group), else from the
        coordination-shell radii (first RDF minimum) found by :meth:`coord_number`.
        """
        if length_scale is not None:
            if isinstance(length_scale, dict):
                missing = [g for g in self.groups if g not in length_scale]
                if missing:
                    raise ValueError(f"length_scale has no value for the groups {missing}")
                return {g: float(self._as_si(length_scale[g], "length", f"length_scale['{g}']"))
                        for g in self.groups}
            return {g: float(self._as_si(length_scale, "length", "length_scale"))
                    for g in self.groups}
        lengths = {}
        for group in self.groups:
            keys = [c for c in self.results.columns
                    if c.startswith(f"Coord Number location {group}-") and c.endswith("/[m]")]
            if solvent is not None:
                keys = [k for k in (f"Coord Number location {group}-{solvent}/[m]",
                                    f"Coord Number location {solvent}-{group}/[m]")
                        if k in self.results.columns][:1]
            if len(keys) != 1:
                raise ValueError(
                    "characteristic_time() needs the characteristic length of every group. Pass "
                    "length_scale (a length quantity, e.g. 3*si.ANGSTROM, or a dict {group: "
                    "length}), or run coord_number() first for the coordination-shell radii"
                    + ("" if not keys else " and pass solvent=... to pick one of " + str(keys))
                    + f". Missing or ambiguous for group '{group}'."
                )
            lengths[group] = float(self.results[keys[0]][0])
        return lengths

    def electrical_conductivity(
        self,
        min_time=None,
        plotting: bool = False,
        print_per_run: bool = False,
    ) -> None:
        """Compute the electrical conductivity (S/m) from the OCTP dipole MSD file.

        Fits ``MSD_all`` of ``electricalconductivity.dat`` (the collective translational
        plus intramolecular dipole MSD written by the OCTP LAMMPS plugin and the GROMACS
        module, divided by 6) and evaluates

            sigma = slope * F / (V * T),

        with F the conversion factor of the file's unit system (``unit_system(...)
        ["electrical_conductivity"]``), V the box volume and T the mean temperature.
        Estimates from Onsager coefficients or self-diffusivities (Nernst-Einstein) are
        available via :meth:`electrical_conductivity_from_onsager`.

        Parameters
        ----------
        min_time : time quantity, one value or one per run (plain numbers in tau for reduced
            lj units)
            Start of the fit window: MSD points at shorter times are not fitted.  Normally
            the characteristic time, ``min_time=t_char`` with
            ``t_char = characteristic_time(...)``; another value overrides it, e.g.
            ``min_time=20*si.PICO*si.SECOND``.  Required.
        plotting : bool
            Whether to plot the dipole MSDs and fits. Default is False.
        print_per_run : bool
            Whether to print the conductivity of each run. Default is False.
        """
        if not self.mandatory_ran:
            self.mandatory_properties()

        t_min = self._fit_start(min_time)
        conductivity = np.zeros(len(self.f_file))
        conductivity_error = np.zeros(len(self.f_file))
        for i in range(len(self.f_file)):
            path = self._octp(i, self.f_econd)
            file_units = self._file_units(read_octp2_header(path))
            data = parse_octp(path)
            time = np.array(data["Time"])
            msd_all = np.array(data["MSD_all"])
            slope, slope_error, time_fit, fit = self.diff_calculator(
                time, msd_all, min_time=t_min[i] / file_units["time_s"], return_error=True,
            )
            volume_native = self.volume[i] / file_units["volume_m3"]
            factor = file_units["electrical_conductivity"] / (
                volume_native * self._native_temperature(i, file_units))
            conductivity[i] = slope * factor
            conductivity_error[i] = abs(slope_error * factor)

            if print_per_run:
                print(f"Electrical conductivity in run {self.f_runs[i]}: {conductivity[i]:.6e} S/m")

            if self.plotting or plotting:
                fig = self._get_fig("electrical conductivity")
                fig.add_trace(go.Scatter(
                    x=time, y=msd_all, mode="markers", name=self.f_runs[i],
                    marker={"color": _color(i), "size": 4},
                ))
                fig.add_trace(go.Scatter(
                    x=time_fit, y=fit, mode="lines", showlegend=False,
                    line={"color": _color(i), "dash": "dot"},
                ))

        if self.plotting or plotting:
            fig = self._get_fig("electrical conductivity")
            fig.update_layout(
                title="electrical conductivity (dipole MSD)",
                xaxis_title=f"time ({self.units['time_label']})",
                yaxis_title=f"MSD_all (({self.units['charge_label']}*{self.units['length_label']})^2)",
                xaxis_type="log", yaxis_type="log",
            )
            self._show("electrical conductivity")

        self._store("Electrical conductivity/[S/m]", conductivity, conductivity_error)

    def electrical_conductivity_from_onsager(
        self,
        ion_names: list[str],
        ion_charges: list[float],
        method: str = "direct"
    ) -> None:
        """Compute the electrical conductivity (S/m) from transport coefficients.

        Uses the Onsager coefficients ("direct") or the self-diffusivities
        (Nernst-Einstein); :meth:`electrical_conductivity` fits the OCTP dipole MSD file
        directly.

        Parameters
        ----------
        ion_names : list[str]
            List of ion names.
        ion_charges : list[float]
            List of ion charges (in elementary charge units).
        method : str
            Method to use. One of:
            - "direct": Onsager coefficients (requires Onsager results)
            - "nernst-einstein": Nernst-Einstein formula (requires self-diffusivity results)
            - "nernst-einstein-YH": Nernst-Einstein with YH correction
            Default: "direct"
        """
        valid_methods = {"direct", "nernst-einstein", "nernst-einstein-YH"}
        if method not in valid_methods:
            raise ValueError(
                f"Invalid method '{method}'. Expected one of: "
                f"{', '.join(sorted(valid_methods))}."
            )

        # Per run: each run's own volume and temperature; the fit errors of the
        # coefficients are taken as independent
        # (reduced lj units: k_B = 1 and the charges in units of q)
        e, k_b = (1.0, 1.0) if self.units["reduced"] else (co.e, co.k)
        prefactor = e ** 2 / (k_b * self.temperature * self.volume)

        if method == "direct":
            # Onsager method: OCTP 2.0 Onsager MSDs are divided by N_total
            total_particle_count = sum(self.N_per_group)
            conductivity = np.zeros(len(self.f_runs))
            variance = np.zeros(len(self.f_runs))
            for i, (name_i, charge_i) in enumerate(zip(ion_names, ion_charges)):
                for j, (name_j, charge_j) in enumerate(zip(ion_names, ion_charges)):
                    if j < i:
                        continue
                    key = f"Onsager {name_i}{name_j}/[m^2/s]"
                    alt = f"Onsager {name_j}{name_i}/[m^2/s]"
                    if key in self.per_run:
                        onsager, onsager_error = self.per_run[key]
                    elif alt in self.per_run:
                        onsager, onsager_error = self.per_run[alt]
                    else:
                        raise KeyError(f"Onsager coefficient not found: '{key}' (run onsager_coeff() first)")

                    factor = charge_i * charge_j * total_particle_count * prefactor
                    partial = onsager * factor
                    partial_error = np.abs(onsager_error * factor)
                    self._store(f"sig {name_i}{name_j}/[S/m]", partial, partial_error)

                    weight = 1.0 if i == j else 2.0
                    conductivity += weight * partial
                    variance += (weight * partial_error) ** 2

            self._store("E conduct Ons/[S/m]", conductivity, np.sqrt(variance))

        elif method in ("nernst-einstein", "nernst-einstein-YH"):
            # Nernst-Einstein method
            particle_counts = [self.N_per_group[self.groups.index(n)] for n in ion_names]

            # For nernst-einstein-YH method, force YH_correction=True
            use_yh = method == "nernst-einstein-YH"
            correction_suffix = "YH_cor " if use_yh else ""

            conductivity = np.zeros(len(self.f_runs))
            variance = np.zeros(len(self.f_runs))
            for i, ion_name in enumerate(ion_names):
                key = f"Self diffusivity {correction_suffix}{ion_name}/[m^2/s]"
                if key not in self.per_run:
                    raise KeyError(f"Self-diffusivity not found: '{key}' (run self_diffusivity() first)")
                diffusivity, diffusivity_error = self.per_run[key]
                factor = particle_counts[i] * ion_charges[i] ** 2 * prefactor
                conductivity += diffusivity * factor
                variance += (diffusivity_error * factor) ** 2

            self._store(f"E conduct NE{correction_suffix}/[S/m]", conductivity, np.sqrt(variance))


# ─── module-level helpers (mirror original API) ──────────────────────────────

def local_maximum_finder(data: np.ndarray, search_start: int, neighbor_count: int) -> int:
    """Find the first local maximum in *data* starting from *search_start*."""
    return _core.local_maximum_finder(data.tolist(), search_start, neighbor_count)


def read(datafile: str | Path, export: str) -> pd.DataFrame:
    """Read an OCTP MSD output file and return a DataFrame.

    The *export* argument is accepted for API compatibility but is unused
    (the Rust parser avoids temporary files entirely).
    """
    return pd.DataFrame(parse_octp(datafile))


def biassed_random_walk(
    mixture: PP_OCTP,
    exp_data_file: str | Path,
    debug: bool = False,
) -> None:
    """Apply the biased random-walk (BRW) correction to a PP_OCTP result set.

    Reads experimental conductivity from *exp_data_file* (Excel), matches the
    closest molality entry, computes τ and the BRW diffusion/Onsager
    corrections, and writes the results back into ``mixture.results``.

    Physical constants (ION_CHARGES, Q_BACK, REACTION_SITES, DELTA_HOP) are
    read live from ``octp_pp.helpers`` each call, so any
    ``hf.load_constants(updates=…)`` override is respected automatically.
    """
    from . import helpers as _hf  # lazy: avoids circular import at module level

    molality_oh = mixture.results.get("Molality OH/[mol/kg]", [0.0])[0]
    try:
        molality_scn = mixture.results.get("Molality SCN/[mol/kg]", [0.0])[0]
    except (KeyError, TypeError):
        molality_scn = 0.0

    if molality_scn <= 0.0:
        df_exp = pd.read_excel(str(exp_data_file), sheet_name="Conductivity_Single_Component")
        experimental_molality_oh = pd.to_numeric(df_exp.iloc[6:16, 30], errors="coerce")
        experimental_conductivity = df_exp.iloc[6:16, 32]
        experimental_conductivity_unc = df_exp.iloc[6:16, 33]

        molality_oh_value = float(molality_oh)
        mask = (
            np.isclose(experimental_molality_oh.round(1), round(molality_oh_value, 1), atol=0.05)
            if molality_oh_value < 1.25
            else np.isclose(experimental_molality_oh.round(0), float(round(molality_oh_value)), atol=0.05)
        )
        if not mask.any():
            if debug:
                print(f"No experimental match for molality(OH)={molality_oh_value:.3g}")
            return

        idx = experimental_molality_oh[mask].index[0]
        experimental_conductivity_value = unc.ufloat(experimental_conductivity.loc[idx], experimental_conductivity_unc.loc[idx])
        if debug:
            print(
                f"Matched molality(OH)_sim={molality_oh_value:.3g}, "
                f"molality(OH)_exp={float(experimental_molality_oh.loc[idx]):.3g}, "
                f"σ_exp={experimental_conductivity_value:.4g} S/m"
            )
    else:
        df_exp = pd.read_excel(str(exp_data_file), sheet_name="Conductivity_Mixed_Component")
        experimental_molality_oh = pd.to_numeric(df_exp.iloc[5:49, 39], errors="coerce")
        experimental_molality_scn = pd.to_numeric(df_exp.iloc[5:49, 41], errors="coerce")
        experimental_conductivity = pd.to_numeric(df_exp.iloc[5:49, 43], errors="coerce")
        experimental_conductivity_unc = pd.to_numeric(df_exp.iloc[5:49, 44], errors="coerce")

        molality_oh_value = float(molality_oh)
        molality_scn_value = float(molality_scn)
        mask_oh = (
            np.isclose(experimental_molality_oh.round(1), round(molality_oh_value, 1), atol=0.05)
            if molality_oh_value < 1.25
            else np.isclose(experimental_molality_oh.round(0), float(round(molality_oh_value)), atol=0.05)
        )
        mask_scn = (
            np.isclose(experimental_molality_scn.round(1), round(molality_scn_value, 1), atol=0.05)
            if molality_scn_value < 1.25
            else np.isclose(experimental_molality_scn.round(0), float(round(molality_scn_value)), atol=0.05)
        )
        mask = mask_oh & mask_scn
        if not mask.any():
            if debug:
                print(
                    f"No experimental match for molality(OH)={molality_oh_value:.3g}, "
                    f"molality(SCN)={molality_scn_value:.3g}"
                )
            return

        idx = experimental_molality_oh[mask].index[0]
        experimental_conductivity_value = unc.ufloat(experimental_conductivity.loc[idx], experimental_conductivity_unc.loc[idx])
        if debug:
            print(
                f"Matched molality(OH)_sim={molality_oh_value:.3g}, "
                f"molality(OH)_exp={float(experimental_molality_oh.loc[idx]):.3g}, "
                f"molality(SCN)_sim={molality_scn_value:.3g}, "
                f"molality(SCN)_exp={float(experimental_molality_scn.loc[idx]):.3g}, "
                f"σ_exp={experimental_conductivity_value} S/m"
            )

    groups = mixture.groups
    if "OH" in groups:
        hopping_species = "OH"
    elif "H3O" in groups:
        hopping_species = "H3O"
    else:
        raise ValueError("No hopping species (OH or H3O) found in groups")

    hopping_species_index = groups.index(hopping_species)
    hopping_species_count = mixture.N_per_group[hopping_species_index]
    hopping_species_charge = _hf.ION_CHARGES.get(hopping_species.upper(), 0)
    back_reaction_coefficient = _hf.Q_BACK[hopping_species]
    reaction_sites_count = _hf.REACTION_SITES[hopping_species]
    hop_distance = _hf.DELTA_HOP

    volume = unc.ufloat(mixture.results["Volume/[m^3]"][0], mixture.results["Volume/[m^3]"][1])  # type: ignore[arg-type]
    temperature = unc.ufloat(mixture.results["Temperature/[K]"][0], mixture.results["Temperature/[K]"][1])  # type: ignore[arg-type]
    md_conductivity = unc.ufloat(
        mixture.results["E conduct Ons/[S/m]"][0],  # type: ignore[arg-type]
        mixture.results["E conduct Ons/[S/m]"][1],  # type: ignore[arg-type]
    )
    correlation_prefix = "YH_cor "
    self_diffusivity = unc.ufloat(
        mixture.results[f"Self diffusivity {correlation_prefix}{hopping_species}/[m^2/s]"][0],  # type: ignore[arg-type]
        mixture.results[f"Self diffusivity {correlation_prefix}{hopping_species}/[m^2/s]"][1],  # type: ignore[arg-type]
    )
    onsager_coefficient = unc.ufloat(
        mixture.results[f"Onsager {hopping_species}{hopping_species}/[m^2/s]"][0],  # type: ignore[arg-type]
        mixture.results[f"Onsager {hopping_species}{hopping_species}/[m^2/s]"][1],  # type: ignore[arg-type]
    )

    conductivity_difference = experimental_conductivity_value - md_conductivity  # type: ignore[operator]
    onsager_coefficient_brw = co.k * temperature * volume * conductivity_difference / (mixture.N_tot * co.e**2 * hopping_species_charge**2)  # type: ignore[operator]
    diffusivity_brw = co.k * temperature * volume * conductivity_difference / (hopping_species_count * co.e**2 * hopping_species_charge**2)  # type: ignore[operator]
    bias_factor = (reaction_sites_count - reaction_sites_count * back_reaction_coefficient) / (reaction_sites_count + reaction_sites_count * back_reaction_coefficient - 2)
    ion_lifetime_brw = (
        bias_factor * (hop_distance**2 / 6)
        * (hopping_species_count * co.e**2 * hopping_species_charge**2)  # type: ignore[operator]
        / (co.k * temperature * volume * conductivity_difference)  # type: ignore[operator]
    )

    sample_count = len(mixture.f_runs)
    mixture.results[f"lifetime {hopping_species}/[s]"] = [ion_lifetime_brw.n, ion_lifetime_brw.s, sample_count]
    mixture.results[f"Ons BRW {hopping_species}/[m^2/s]"] = [onsager_coefficient_brw.n, onsager_coefficient_brw.s, sample_count]
    mixture.results[f"Ons CBRW {hopping_species}/[m^2/s]"] = [(onsager_coefficient + onsager_coefficient_brw).n, (onsager_coefficient + onsager_coefficient_brw).s, sample_count]
    mixture.results[f"Diff BRW {hopping_species}/[m^2/s]"] = [diffusivity_brw.n, diffusivity_brw.s, sample_count]
    mixture.results[f"Diff CBRW {correlation_prefix}{hopping_species}/[m^2/s]"] = [(self_diffusivity + diffusivity_brw).n, (self_diffusivity + diffusivity_brw).s, sample_count]



