# TODO: check the units of the MSD's (ALL)
"""octp_pp — OCTP LAMMPS post-processing with a Rust core and Plotly visualisation."""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import scipy.constants as co
import scipy.integrate as inter
import uncertainties as unc
from plotly.subplots import make_subplots
from scipy.interpolate import Akima1DInterpolator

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


def read_octp_header(path: str | Path) -> dict:
    """Return the OCTP 2.0 header of an output file.

    ``{"title": str | None, "notes": [str, ...], "meta": {KEY: value}}``;
    ``meta`` and ``notes`` are empty for OCTP 1.x files.
    """
    out: dict = {"title": None, "notes": [], "meta": {}}
    with open(path, encoding="utf-8", errors="replace") as fh:
        for raw in fh:
            line = raw.strip()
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
        Timestep in native time units (fs for LAMMPS ``real``).  Converts step
        numbers to time for the thermo plots.
    units:
        Unit system of the simulation: a LAMMPS ``units`` style (``lj``, ``real``,
        ``metal``, ``si``, ``cgs``, ``electron``, ``micro``, ``nano``) or ``gromacs``.
        OCTP 2.0 files state their unit system in the header, which takes precedence;
        ``units`` applies to the thermo, volume and RDF files.  If not given, it is read
        from the simulation log (``units`` command in ``log.lammps``, or a GROMACS
        ``md.log``), else ``real`` is assumed.  OCTP 1.x output is rejected with an
        :class:`OCTPFormatError` (use octp-pp 0.2.7 for it).
    output_units:
        Unit system of :meth:`store` and :meth:`results_in`: ``si`` (default) or any
        name accepted by ``units``.  Results are always computed in SI internally.
    plotting:
        When ``True`` every method that supports it will create and display
        an interactive Plotly figure.
    figures:
        Optional shared figure dictionary.  Pass the same dict to multiple
        ``PP_OCTP`` instances so that their traces are accumulated into the
        same Plotly figures — replicating the matplotlib global-figure
        behaviour of the original class.  If omitted a fresh dict is created
        for this instance.
    """

    def __init__(
        self,
        folder: str | Path,
        f_runs: list[str],
        groups: list[str],
        dt: float = 1.0,
        plotting: bool = False,
        figures: dict | None = None,
        units: str | None = None,
        output_units: str = "si",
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
        self.units_name = self.units_arg or "real"   # resolved in mandatory_properties()
        self.units = unit_system(self.units_name)
        self.units_source = "units argument" if units is not None else "default"
        if output_units.strip().lower() not in ("si",) + UNIT_SYSTEMS:
            raise ValueError(f"Unknown output_units '{output_units}'; expected 'si' or one "
                             f"of {UNIT_SYSTEMS}")
        self.output_units = output_units.strip().lower()

        self.results = pd.DataFrame()
        self.results["Legend"] = ["Mean", "std", "# success"]

        self.mandatory_ran = False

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
        rdf: str | Path | None = "rdf.dat",
        bond_angle: str | Path | None = "bond_angle.dat",
        log: str | Path | None = "log.lammps",
    ) -> None:
        """Set (or reset to default) the output-file names used by each method.

        The thermo files (``thermo_prop_npt/nvt/nve``) default to ``<ensemble>_prod.dat``
        (LAMMPS ``fix ave/time`` output) or, for GROMACS output, ``<ensemble>_prod.xvg``
        (``gmx energy`` output); ``.xvg`` files are recognised by their extension.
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
        self.f_rdf = Path(rdf if rdf is not None else "rdf.dat")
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

    def check_successful(self, minimum_duration_ns: float) -> None:
        """Drop runs whose production phase is shorter than *minimum_duration_ns* ns."""
        self._resolve_units()
        successful_runs = []
        for i, run in enumerate(self.f_runs):
            data = self._parse_thermo(self._thermo_path(i, "nvt"))
            time = np.array(data["time"])
            if time[-1] * self.units["time_s"] > minimum_duration_ns * 1e-9:
                successful_runs.append(run)
        print(len(successful_runs), "statistically successful runs for", self.f_folder)
        self.f_runs = successful_runs
        self.f_file = [self.f_folder / run for run in self.f_runs]

    # ── mandatory properties ──────────────────────────────────────────────────

    def mandatory_properties(self, filter_time: float | None = None, plotting: bool = False) -> None:
        """Compute volume, box size, temperature, and particle counts.

        This is called automatically by every optional method if it has not
        yet been run.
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
            temperature[i] = float(np.mean(temperature_i))

            if self.plotting or plotting:
                plot_data = np.copy(temperature_i)
                time = np.array(data["time"])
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
        return [self.f_file[i] / n for n in names if (self.f_file[i] / n).is_file()]

    def _header_species_counts(self, i: int) -> dict:
        for path in (self.f_file[i] / self.f_Ds, self.f_file[i] / self.f_DO,
                     self.f_file[i] / self.f_soret):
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
        """
        # every OCTP MSD file must be OCTP 2.0 output (OCTP 1.x -> OCTPFormatError)
        headers = [read_octp2_header(path) for i in range(len(self.f_file))
                   for path in self._octp_files(i)]
        from_header = header_unit_system(headers[0]) if headers else None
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
        self.units = unit_system(name)
        if self.units["reduced"]:
            warnings.warn("LAMMPS lj (reduced) units: results are reported in reduced units, "
                          "the SI unit labels of the result keys do not apply.")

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

        Adds ``time`` (native time units).  For .xvg files the GROMACS terms are also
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
            data["time"] = np.array(data["TimeStep"]) * self.dt
        return data

    def _time_filter(self, time: np.ndarray, values: np.ndarray,
                     filter_time: float | None) -> np.ndarray:
        """Exponentially weighted moving average over a window of *filter_time* ps.

        The window is converted to the native time unit of the data (``time`` is in
        native units, e.g. fs for LAMMPS real, ps for GROMACS; for lj units the window is
        taken in tau) and then to a number of samples; windows shorter than one sample
        leave the data unchanged.  Used for plotted data only.
        """
        values = np.asarray(values, dtype=float)
        if filter_time is None or len(time) < 2:
            return values
        spacing = float(time[1] - time[0])
        window = filter_time * self._native_per_ps()
        if spacing <= 0 or window <= spacing:
            return values
        return pd.DataFrame(values).ewm(span=window / spacing).mean().values.flatten()

    @staticmethod
    def _ensemble_key(name: str, unit: str, ensemble: str) -> str:
        """Result key; non-NVT ensembles get a suffix (e.g. ``Tot Energy NVE/[kJ]``)."""
        return f"{name}/[{unit}]" if ensemble == "nvt" else f"{name} {ensemble.upper()}/[{unit}]"

    def _file_units(self, header: dict) -> dict:
        """Unit system of one OCTP file (its own header, else the resolved system)."""
        return unit_system(header_unit_system(header) or self.units_name)

    def _run_volume(self, i: int) -> float:
        """Box volume (m^3) of run *i*."""
        if (self.f_file[i] / self.f_V).is_file():
            return _core.parse_volume_density(str(self.f_file[i] / self.f_V)) * self.units["volume_m3"]
        for path in self._octp_files(i):
            meta = read_octp2_header(path)["meta"]
            if "MEAN_VOLUME_NM3" in meta:
                return float(meta["MEAN_VOLUME_NM3"].split()[0]) * 1e-27
            if "MEAN_VOLUME_SIGMA3" in meta:  # lj units
                return float(meta["MEAN_VOLUME_SIGMA3"].split()[0])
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
        filter_time: float | None = None,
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
        filter_time : float or None
            Time window in ps for exponential weighted moving average filtering of the plotted data; converted to the native time unit of the data (tau for lj units).
            If None, no filtering is applied. Default is None.
            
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
                time = np.array(data["time"])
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
        filter_time: float | None = None,
        print_per_run: bool = False,
    ) -> None:
        """Compute average pressure (Pa) over the production run.
        
        Parameters
        ----------
        filter_time : float or None
            Time window in ps for exponential weighted moving average filtering of the plotted data; converted to the native time unit of the data (tau for lj units).
            If None, no filtering is applied. Default is None.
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
                time = np.array(data["time"])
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
        filter_time: float | None = None,
        unit_conversion: float | None = None,
        print_per_run: bool = False,
    ) -> None:
        """Compute average total energy (kJ).
        
        Parameters
        ----------
        filter_time : float or None
            Time window in ps for exponential weighted moving average filtering of the plotted data; converted to the native time unit of the data (tau for lj units).
            If None, no filtering is applied. Default is None.
        print_per_run : bool
            Whether to print the total energy for each run. Default is False.
        """
        if not self.mandatory_ran:
            self.mandatory_properties(filter_time=filter_time, plotting=plotting)

        conversion_factor = self.units["energy_kj_per_mol"] if unit_conversion is None else unit_conversion
        total_energy_list = []
        for i in range(len(self.f_file)):
            data = self._parse_thermo(self._thermo_path(i, ensemble))
            total_energy_i = np.array(data["v_TotEn"])
            total_energy_list.append(float(np.mean(total_energy_i) * conversion_factor))

            if print_per_run:
                print(f"Total energy for run {self.f_runs[i]}: {total_energy_list[-1]:.6e} kJ")

            if self.plotting or plotting:
                time = np.array(data["time"])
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
        filter_time: float | None = None,
        unit_conversion: float | None = None,
        print_per_run: bool = False,
    ) -> None:
        """Compute average potential energy (kJ).
        
        Parameters
        ----------
        filter_time : float or None
            Time window in ps for exponential weighted moving average filtering of the plotted data; converted to the native time unit of the data (tau for lj units).
            If None, no filtering is applied. Default is None.
        print_per_run : bool
            Whether to print the potential energy for each run. Default is False.
        """
        if not self.mandatory_ran:
            self.mandatory_properties(filter_time=filter_time, plotting=plotting)

        conversion_factor = self.units["energy_kj_per_mol"] if unit_conversion is None else unit_conversion
        potential_energy_list = []
        for i in range(len(self.f_file)):
            data = self._parse_thermo(self._thermo_path(i, ensemble))
            potential_energy_i = np.array(data["v_PotEn"])
            potential_energy_list.append(float(np.mean(potential_energy_i) * conversion_factor))

            if print_per_run:
                print(f"Potential energy for run {self.f_runs[i]}: {potential_energy_list[-1]:.6e} kJ")

            if self.plotting or plotting:
                time = np.array(data["time"])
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

    def molality(self, group: str, solvent_group: str, molecular_weight_solvent: float, print_per_run: bool = False) -> None:
        """Compute molality of *group* in mol/kg_solvent.
        
        Parameters
        ----------
        group : str
            The group name to compute molality for.
        solvent_group : str
            The solvent group name.
        molecular_weight_solvent : float
            Molecular weight of the solvent in g/mol.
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
        molality = particle_count / (solvent_particle_count * (molecular_weight_solvent / 1000.0))
        
        if print_per_run:
            print(f"Molality of {group} for run {self.f_runs[0]}: {molality:.6e} mol/kg")
        
        self.results[f"Molality {group}/[mol/kg]"] = [float(molality), 0, len(self.f_file)]

    # ── structural properties ─────────────────────────────────────────────────

    def coord_number(
        self,
        solvent: str = "wat",
        plotting: bool = False,
        neighbor_count: int = 3,
        interpolate_spline: int | None = None,
        min_value: float = 1e-6,
        print_per_run: bool = False,
    ) -> None:
        """Compute the coordination number for each group around *solvent*.
        
        Also creates and stores a DataFrame with RDF and coordination data for all pairs.
        The DataFrame is stored as self.rdf_df with columns:
        - r: Radius in Angstroms
        - g(r)_m {pair}: Mean RDF for each pair
        - g(r)_e {pair}: Std RDF for each pair
        - coor_m {pair}: Mean coordination number for solvent pairs
        - coor_e {pair}: Std coordination number for solvent pairs
        
        Note: Interpolation is used even on the same number of points for addressing
        small differences in total box dimensions.
        
        Parameters
        ----------
        solvent : str
            Solvent group name. Default is "wat".
        plotting : bool
            Whether to create plots. Default is False.
        neighbor_count : int
            Number of neighbors to consider for local maximum finding. A point is
            only considered a local maximum if all neighbor_count points next to it
            are decreasing in both directions. Check and scale appropriately with 
            interpolation spline. Default is 3.
        interpolate_spline : int or None
            Number of subdivisions per original interval for Akima1DInterpolator.
            If None, 0, or 1: no interpolation is applied.
            If > 1: interpolate onto a denser grid with that many subdivisions.
            Default is None.
        min_value : float
            Minimum value threshold for interpolation handling. Default is 1e-6.
        print_per_run : bool
            Whether to print the coordination number for each run. Default is False.
        """
        if not self.mandatory_ran:
            self.mandatory_properties()

        if solvent not in self.groups:
            raise ValueError(f"Solvent '{solvent}' not in groups: {self.groups}")

        # Collect all unique pairs from RDF data and verify radius consistency
        all_pairs = set()
        all_radii = []
        
        for k in range(len(self.f_file)):
            data = _core.parse_octp_file(str(self.f_file[k] / self.f_rdf))
            radius = np.array(data["Radius"])
            all_radii.append(radius)
            
            # Find all rdf columns
            for key in data:
                if key.startswith("rdf__"):
                    parts = key.split("__")
                    if len(parts) == 2 and parts[0] == "rdf":
                        pair_parts = parts[1].split("_")
                        if len(pair_parts) == 2:
                            pair = f"{pair_parts[0]}-{pair_parts[1]}"
                            all_pairs.add(pair)
        
        # Use first run's radius as reference
        radius_common = all_radii[0]
        
        # Interpolate radius grid if requested
        if interpolate_spline is not None and interpolate_spline > 1 and len(radius_common) > 1:
            n_new = (len(radius_common) - 1) * interpolate_spline + 1
            radius_common = np.linspace(radius_common[0], radius_common[-1], n_new)
        
        # Initialize data storage for all pairs
        rdf_values_dict = {}
        coord_values_dict = {}
        
        for pair in all_pairs:
            rdf_values_dict[pair] = []
            coord_values_dict[pair] = []


        for i, group in enumerate(self.groups):
            figure_name = f"RDF {group}-{solvent}"

            coordination_position = np.zeros(len(self.f_file))
            coordination_value = np.zeros(len(self.f_file))

            if (self.plotting or plotting) and figure_name not in self.figures:
                self.figures[figure_name] = make_subplots(
                    specs=[[{"secondary_y": True}]]
                )
                self.figures[figure_name].update_layout(
                    title=figure_name,
                    xaxis_title=f"Radius ({self.units['length_label']})",
                )
                self.figures[figure_name].update_yaxes(
                    title_text="g(r)", secondary_y=False
                )
                self.figures[figure_name].update_yaxes(
                    title_text="Coordination Number", secondary_y=True
                )

            for k in range(len(self.f_file)):
                data = _core.parse_octp_file(str(self.f_file[k] / self.f_rdf))
                radius = np.array(data["Radius"])

                key = f"rdf__{group}_{solvent}"
                alt = f"rdf__{solvent}_{group}"
                if key in data:
                    radial_distribution = np.array(data[key])
                elif alt in data:
                    radial_distribution = np.array(data[alt])
                else:
                    raise KeyError(f"RDF column not found for {group}-{solvent}")

                # Interpolate RDF onto denser grid if requested
                if interpolate_spline is not None and interpolate_spline > 1 and len(radius) > 1:
                    # Create new dense radius grid
                    n_new = (len(radius) - 1) * interpolate_spline + 1
                    radius_new = np.linspace(radius[0], radius[-1], n_new)
                    
                    # Use Akima1DInterpolator for smooth interpolation
                    akima = Akima1DInterpolator(radius, radial_distribution)
                    radial_distribution_new = akima(radius_new)
                    
                    # Handle edge case: force values below first positive point to zero
                    positive_idx = np.flatnonzero(radial_distribution > min_value)
                    if positive_idx.size > 0:
                        first_positive_x = radius[positive_idx[0]]
                        # Linear interpolation for points before first positive
                        below_mask = radius_new < first_positive_x
                        if np.any(below_mask):
                            y_lin = np.interp(radius_new[below_mask], radius, radial_distribution)
                            radial_distribution_new[below_mask] = y_lin
                    
                    # Use interpolated data for further analysis
                    radius = radius_new
                    radial_distribution = radial_distribution_new

                number_density = self.N_per_group[self.groups.index(solvent)] / (
                    self.volume[k] / self.units["volume_m3"])

                coordination_run = 4.0 * np.pi * number_density * inter.cumulative_simpson(
                    radius ** 2 * radial_distribution, x=radius
                )

                radius_min_search = int(np.argmin(np.abs(radius - 0.8)))
                start = _core.local_maximum_finder(radial_distribution.tolist(), radius_min_search, neighbor_count)
                stop = _core.local_maximum_finder(radial_distribution.tolist(), start, neighbor_count)

                imin = start + int(np.argmin(radial_distribution[start:stop]))
                coordination_position[k] = radius[imin]
                coordination_value[k] = coordination_run[imin]

                if print_per_run:
                    print(f"Coordination number {group}-{solvent} in run {self.f_runs[k]}: position={coordination_position[k]:.6e}, value={coordination_value[k]:.6e}")

                if self.plotting or plotting:
                    fig = self.figures[figure_name]
                    fig.add_trace(
                        go.Scatter(x=radius, y=radial_distribution, name=self.f_runs[k],
                                   line={"color": _color(k)}),
                        secondary_y=False,
                    )
                    fig.add_trace(
                        go.Scatter(x=radius, y=coordination_run, name=self.f_runs[k],
                                   showlegend=False, line={"color": _color(k)}),
                        secondary_y=True,
                    )

            position_rep = self.repacking_results(coordination_position)
            value_rep = self.repacking_results(coordination_value)
            self.results[f"Coord Number location {group}-{solvent} in m"] = [
                position_rep[0] * self.units["length_m"], position_rep[1] * self.units["length_m"],
                len(self.f_file)
            ]
            self.results[f"Coord Number value {group}-{solvent}"] = value_rep

            if self.plotting or plotting:
                fig = self.figures[figure_name]
                fig.add_trace(
                    go.Scatter(
                        x=[position_rep[0]], y=[value_rep[0]],
                        error_x={"value": position_rep[1], "visible": True},
                        error_y={"value": value_rep[1], "visible": True},
                        mode="markers",
                        marker={"color": "red", "size": 10},
                        name="Mean ± std",
                    ),
                    secondary_y=True,
                )
                fig.update_xaxes(range=[2, 8])
                fig.update_yaxes(range=[0, None], secondary_y=False)
                fig.update_yaxes(range=[0, round(2.5*value_rep[0])], secondary_y=True)
                self._show(figure_name)

        # After processing all groups, collect data for all pairs
        # We need to re-read the data to collect all pairs
        for k in range(len(self.f_file)):
            data = _core.parse_octp_file(str(self.f_file[k] / self.f_rdf))
            radius_orig = np.array(data["Radius"])
            
            for pair in all_pairs:
                group1, group2 = pair.split("-")
                
                # Try both orderings
                key = f"rdf__{group1}_{group2}"
                alt = f"rdf__{group2}_{group1}"
                
                if key in data:
                    radial_distribution_orig = np.array(data[key])
                elif alt in data:
                    radial_distribution_orig = np.array(data[alt])
                else:
                    radial_distribution_orig = np.zeros_like(radius_orig)
                
                # Always interpolate to common radius grid for consistency
                if len(radius_common) != len(radius_orig) or interpolate_spline is not None:
                    if interpolate_spline is not None and interpolate_spline > 1 and len(radius_orig) > 1:
                        akima = Akima1DInterpolator(radius_orig, radial_distribution_orig)
                        radial_distribution = akima(radius_common)
                        
                        positive_idx = np.flatnonzero(radial_distribution_orig > min_value)
                        if positive_idx.size > 0:
                            first_positive_x = radius_orig[positive_idx[0]]
                            below_mask = radius_common < first_positive_x
                            if np.any(below_mask):
                                y_lin = np.interp(radius_common[below_mask], radius_orig, radial_distribution_orig)
                                radial_distribution[below_mask] = y_lin
                    else:
                        radial_distribution = np.interp(radius_common, radius_orig, radial_distribution_orig, left=0.0, right=0.0)
                else:
                    # Same length but potentially different radius values - still interpolate
                    radial_distribution = np.interp(radius_common, radius_orig, radial_distribution_orig, left=0.0, right=0.0)
                
                rdf_values_dict[pair].append(radial_distribution)
                
                # Calculate coordination number for solvent pairs
                if solvent in [group1, group2]:
                    solvent_group = group1 if group1 == solvent else group2
                    number_density = self.N_per_group[self.groups.index(solvent_group)] / (
                        self.volume[k] / self.units["volume_m3"])
                    
                    coord_run = 4.0 * np.pi * number_density * inter.cumulative_trapezoid(
                        radius_common ** 2 * radial_distribution, x=radius_common, initial=0.0
                    )
                    coord_values_dict[pair].append(coord_run)
                else:
                    coord_values_dict[pair].append(np.zeros_like(radius_common))
        
        # Build RDF DataFrame with all pairs
        # Calculate mean and std for RDF
        rdf_mean_dict = {}
        rdf_std_dict = {}
        for pair in all_pairs:
            rdf_values = np.array(rdf_values_dict[pair])
            rdf_mean_dict[pair] = np.mean(rdf_values, axis=0)
            rdf_std_dict[pair] = np.std(rdf_values, axis=0)
        
        # Calculate mean and std for coordination numbers
        coord_mean_dict = {}
        coord_std_dict = {}
        for pair in all_pairs:
            coord_values = np.array(coord_values_dict[pair])
            coord_mean_dict[pair] = np.mean(coord_values, axis=0)
            coord_std_dict[pair] = np.std(coord_values, axis=0)
        
        # Build the DataFrame
        df = pd.DataFrame()
        df["r"] = radius_common
        
        for pair in sorted(all_pairs):
            df[f"g(r)_m_{pair}"] = rdf_mean_dict[pair]
            df[f"g(r)_e_{pair}"] = rdf_std_dict[pair]
        
        for pair in sorted(all_pairs):
            if solvent in pair:
                df[f"coor_m_{pair}"] = coord_mean_dict[pair]
                df[f"coor_e_{pair}"] = coord_std_dict[pair]
        
        # Store the DataFrame
        self.rdf_df = df


    def bond_angles(
        self,
        start: float | None = None,
        stop: float | None = None,
        plotting: bool = False,
        smoothing_width: float | None = None,
    ) -> None:
        """Plot and store bond-angle distributions.
        
        Parameters
        ----------
        smoothing_width : float or None
            Smoothing width for angle distribution in degrees.
            If None, no smoothing is applied. Default is None.
        """
        if not self.mandatory_ran:
            self.mandatory_properties()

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

    def viscosity(self, plotting: bool = False, msd_type: str = "all", min_displacement: float = 0.0, print_per_run: bool = False) -> None:
        """Compute viscosity (Pa·s) using specified MSD type.
        
        Args:
            plotting: Whether to generate plots
            msd_type: Type of MSD to use. Options: xx, yy, zz, xy, xz, yz, off, all, all2, bulkvisc
                     Default: 'all', which uses a traceless pressure tensor as in:
                     Jamali et al. 2019 https://doi.org/10.1021/acs.jcim.8b00939
                     all2 uses the method taken from:
                     Franco & Firoozabadi 2023 https://doi.org/10.1021/acs.jpcb.3c04994
            min_displacement: Minimum root-MSD threshold in native file units for MSD filtering.
                     MSD values below min_displacement^2 are ignored in the fitting procedure.
                     If fitting fails with this value, it will retry with min_displacement=0.0.
                     Default: 0.0 (no filtering).
            print_per_run : bool
                Whether to print the viscosity for each run. Default is False.


        """
        if not self.mandatory_ran:
            self.mandatory_properties()
            
        valid_msd_types = {"xx", "yy", "zz", "xy", "xz", "yz", "off", "all", "all2", "bulkvisc"}
        if msd_type not in valid_msd_types:
            raise ValueError(
                f"Invalid msd_type {msd_type!r}. Expected one of: "
                f"{', '.join(sorted(valid_msd_types))}."
            )
            
        

        viscosity = np.zeros(len(self.f_file))

        for i in range(len(self.f_file)):
            data = _core.parse_octp_file(str(self.f_file[i] / self.f_visc))
            time = np.array(data["Time"])
            # OCTP LAMMPS: slope/T in pressure*time units; the OCTP GROMACS module
            # already applies the SI prefactor (slope/T in Pa*s)
            file_units = self._file_units(read_octp2_header(self.f_file[i] / self.f_visc))
            conversion_factor = (1.0 if file_units["name"] == "gromacs"
                                 else file_units["viscosity"]) / self.temperature[i]

            msd_key = msd_type
            if not msd_key.startswith("MSD_"):
                msd_key = f"MSD_{msd_type}"
            
            msd_data = np.array(data[msd_key])
            diffusion_coefficient, time_fit, fit = self.diff_calculator(time, msd_data, min_displacement=min_displacement)
            viscosity[i] = diffusion_coefficient * conversion_factor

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
        self.results[f"Viscosity {msd_type}/[Pa*s]"] = self.repacking_results(viscosity)

    def thermal_conductivity(self, plotting: bool = False, min_displacement: float = 0.0, print_per_run: bool = False) -> None:
        """Compute thermal conductivity (W/(m·K)).
        
        Parameters
        ----------
        plotting : bool
            Whether to generate plots. Default is False.
        min_displacement : float
            Minimum root-MSD threshold in native file units for MSD filtering.
            MSD values below min_displacement^2 are ignored in the fitting procedure.
            If fitting fails with this value, it will retry with min_displacement=0.0.
            Default: 0.0 (no filtering).
        print_per_run : bool
            Whether to print the thermal conductivity for each run. Default is False.
        """
        if not self.mandatory_ran:
            self.mandatory_properties()

        thermal_conductivity = np.zeros(len(self.f_file))

        for i in range(len(self.f_file)):
            data = _core.parse_octp_file(str(self.f_file[i] / self.f_conT))
            time = np.array(data["Time"])
            msd_all = np.array(data["MSD_all"])
            file_units = self._file_units(read_octp2_header(self.f_file[i] / self.f_conT))
            conversion_factor = file_units["thermal_conductivity"] / (self.temperature[i] ** 2)

            diffusion_coefficient, time_fit, fit = self.diff_calculator(time, msd_all, min_displacement=min_displacement)
            thermal_conductivity[i] = diffusion_coefficient * conversion_factor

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

        self.results["Thermal conductivity/[W/(m*K)]"] = self.repacking_results(thermal_conductivity)

    def soret(
        self,
        convective: bool = False,
        min_displacement: float = 0.0,
        plotting: bool = False,
        print_per_run: bool = False,
    ) -> None:
        """Compute unprimed heat-mass Onsager coefficients L_iq (K/(m·s)) from ``soret.dat``."""
        if not self.mandatory_ran:
            self.mandatory_properties()

        prefix = "MSDconvect__" if convective else "MSD__"
        for group in self.groups:
            l_iq = np.zeros(len(self.f_file))
            for i in range(len(self.f_file)):
                path = self.f_file[i] / self.f_soret
                file_units = self._file_units(read_octp2_header(path))
                data = _core.parse_octp_file(str(path))
                time = np.array(data["Time"])
                msd_iq = np.array(data[f"{prefix}{group}_q"])
                slope, time_fit, fit = self.diff_calculator(
                    time, msd_iq, min_displacement=min_displacement
                )
                factor = (1.0 if file_units["reduced"]
                          else 1.0 / (file_units["length_m"] * file_units["time_s"]))
                l_iq[i] = slope * factor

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

            self.results[f"Soret L_{group}q/[K/(m*s)]"] = self.repacking_results(l_iq)

    def self_diffusivity(
        self,
        YH_correction: bool = False,
        min_displacement: float = 0.0,
        plotting: bool = False,
        print_per_run: bool = False,
    ) -> None:
        """Compute self-diffusion coefficients (m²/s) for every group.
        
        Parameters
        ----------
        YH_correction : bool
            Whether to apply Yeh-Hummer correction. Default is False.
        min_displacement : float
            Minimum displacement threshold (in meters) for MSD filtering in the fitting procedure.
            If fitting fails with this value, it will retry with min_displacement=0.0.
            Default is 0.0.
        plotting : bool
            Whether to create plots. Default is False.
        print_per_run : bool
            Whether to print the self-diffusivity for each run. Default is False.
        """
        if not self.mandatory_ran:
            self.mandatory_properties()

        yh_correction = np.zeros(len(self.f_file))
        if YH_correction:
            if not hasattr(self, "visc"):
                self.viscosity()
            xi = 2.837297
            yh_correction = xi * co.k * self.temperature / (6.0 * np.pi * self.visc * self.box_length)

        for j, group in enumerate(self.groups):
            particle_count = self.N_per_group[j]
            self_diffusivity = np.zeros(len(self.f_file))

            for i in range(len(self.f_file)):
                data = _core.parse_octp_file(str(self.f_file[i] / self.f_Ds))
                header = read_octp2_header(self.f_file[i] / self.f_Ds)
                file_units = self._file_units(header)
                time = np.array(data["Time"])
                # OCTP 2.0 MSDs are per molecule (#MSD_DIVIDED_BY: N_i)
                divisor = 1.0 if header["meta"].get("MSD_DIVIDED_BY") == "N_i" else particle_count
                mean_squared_displacement = np.array(data[f"MSD__{group}"]) / divisor

                conversion_factor = file_units["diffusivity"]
                diffusion_coefficient, time_fit, fit = self.diff_calculator(
                    time, mean_squared_displacement,
                    min_displacement=min_displacement / file_units["length_m"])
                self_diffusivity[i] = diffusion_coefficient * conversion_factor + yh_correction[i]

                if print_per_run:
                    print(f"Self diffusivity for {group} in run {self.f_runs[i]}: {self_diffusivity[i]:.6e} m^2/s")

                if self.plotting or plotting:
                    fig_name = f"D_self {group}"
                    fig = self._get_fig(fig_name)
                    fig.add_trace(go.Scatter(
                        x=time, y=mean_squared_displacement,
                        mode="markers", name=self.f_runs[i],
                        marker={"color": _color(i), "size": 4},
                    ))
                    fig.add_trace(go.Scatter(
                        x=time_fit, y=fit,
                        mode="lines", showlegend=False,
                        line={"color": _color(i), "dash": "dot"},
                    ))

            if self.plotting or plotting:
                fig_name = f"D_self {group}"
                fig = self._get_fig(fig_name)
                fig.update_layout(
                    title=fig_name,
                    xaxis_title=f"time ({self.units['time_label']})",
                    yaxis_title=f"msd {group} ({self.units['length_label']}^2)",
                    xaxis_type="log",
                    yaxis_type="log",
                )
                self._show(fig_name)

            label = (
                f"Self diffusivity YH_cor {group}/[m^2/s]"
                if YH_correction
                else f"Self diffusivity {group}/[m^2/s]"
            )
            self.results[label] = self.repacking_results(self_diffusivity)

    def onsager_coeff(
        self,
        min_displacement: float = 0.0,
        plotting: bool = False,
        print_per_run: bool = False,
    ) -> None:
        """Compute Onsager coefficients (m²/s) for all group pairs.
        
        Parameters
        ----------
        min_displacement : float
            Minimum displacement threshold (in meters) for MSD filtering in the fitting procedure.
            If fitting fails with this value, it will retry with min_displacement=0.0.
            Default is 0.0.
        plotting : bool
            Whether to create plots. Default is False.
        print_per_run : bool
            Whether to print the Onsager coefficient for each run. Default is False.
        """
        if not self.mandatory_ran:
            self.mandatory_properties()

        total_particle_count = self.N_tot

        for i, group1 in enumerate(self.groups):
            for j_offset in range(len(self.groups) - i):
                group2 = self.groups[i + j_offset]
                onsager_coefficient = np.zeros(len(self.f_file))

                for k in range(len(self.f_file)):
                    data = _core.parse_octp_file(str(self.f_file[k] / self.f_DO))
                    header = read_octp2_header(self.f_file[k] / self.f_DO)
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
                    diffusion_coefficient, time_fit, fit = self.diff_calculator(
                        time, diffusivity_data,
                        min_displacement=min_displacement / file_units["length_m"])
                    onsager_coefficient[k] = diffusion_coefficient * conversion_factor

                    if print_per_run:
                        print(f"Onsager coefficient for {group1}-{group2} in run {self.f_runs[k]}: {onsager_coefficient[k]:.6e} m^2/s")

                    if self.plotting or plotting:
                        fig_name = f"D_Onsag {group1} {group2}"
                        fig = self._get_fig(fig_name)
                        fig.add_trace(go.Scatter(
                            x=time, y=np.abs(diffusivity_data),
                            mode="markers", name=self.f_runs[k],
                            marker={"color": _color(k), "size": 4},
                        ))
                        fig.add_trace(go.Scatter(
                            x=time_fit, y=fit,
                            mode="lines", showlegend=False,
                            line={"color": _color(k), "dash": "dot"},
                        ))

                if self.plotting or plotting:
                    fig_name = f"D_Onsag {group1} {group2}"
                    fig = self._get_fig(fig_name)
                    fig.update_layout(
                        title=fig_name,
                        xaxis_title=f"time ({self.units['time_label']})",
                        yaxis_title=f"msd {group1} {group2} ({self.units['length_label']}^2)",
                        xaxis_type="log",
                        yaxis_type="log",
                    )
                    self._show(fig_name)

                self.results[f"Onsager {group1}{group2}/[m^2/s]"] = self.repacking_results(onsager_coefficient)

    # ── output ────────────────────────────────────────────────────────────────

    def results_in(self, output_units: str | None = None) -> pd.DataFrame:
        """Return the results converted to *output_units* (default: ``self.output_units``).

        ``si`` returns the internal SI results.  Any other unit system relabels and
        rescales every ``name/[SI unit]`` column (mean and std); dimensionless and
        concentration columns are unchanged.  ``lj`` output is only possible for
        simulations in lj units (and lj simulations can only be reported in lj).
        """
        target = (output_units or self.output_units).strip().lower()
        sim_reduced = bool(self.units["reduced"])
        if target == "si":
            if not sim_reduced:
                return self.results.copy()
            target = "lj"  # reduced results carry no SI meaning
        u = unit_system(target)
        if u["reduced"] != sim_reduced:
            raise ValueError("lj (reduced) output requires a simulation in lj units, and an "
                             "lj simulation can only be reported in lj units.")
        labels = {k[:-6]: v for k, v in u.items() if k.endswith("_label")}
        out = pd.DataFrame({"Legend": self.results["Legend"]})
        for col in self.results.columns:
            if col == "Legend":
                continue
            values = list(self.results[col])
            name, sep, unit = col.rpartition("/[")
            unit = unit.rstrip("]")
            if sep and unit == "K" and u["reduced"]:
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
        """Save the results to CSV (default) or Excel in *output_units* (default: SI)."""
        if location is None:
            location = self.f_folder
        else:
            location = Path(location)
        table = self.results_in(output_units)
        if for_excel:
            table.to_excel(str(location / f"{name}.xlsx"))
        else:
            table.to_csv(str(location / f"{name}.csv"), index=False)

    # ── core numerical methods ────────────────────────────────────────────────

    def diff_calculator(
        self,
        time: np.ndarray,
        mean_squared_displacement: np.ndarray,
        min_displacement: float = 0.0,
    ) -> tuple[float, np.ndarray, np.ndarray]:
        """Fit MSD data to extract a transport coefficient.

        Thin wrapper around the Rust implementation. Passes min_displacement to the
        Rust function which applies the filtering internally. If fitting fails with
        min_displacement > 0, it will retry with min_displacement=0.0 and issue a warning.
        
        The `min_displacement` parameter allows filtering out unphysical small-displacement
        data points that can arise from particle caging, numerical noise, or insufficient
        sampling at short timescales. By setting min_displacement > 0, all MSD values
        below min_displacement^2 are excluded from the fitting procedure, ensuring that
        only the physically meaningful diffusive regime is considered.
        
        Parameters
        ----------
        time : np.ndarray
            Time values for MSD data.
        mean_squared_displacement : np.ndarray
            MSD values corresponding to time.
        min_displacement : float
            Minimum displacement threshold (in meters). The Rust function will square this
            and filter out all MSD data points below this threshold before attempting
            the fit. If the filtered dataset is empty or fitting fails, and min_displacement > 0,
            a warning is issued and the function retries with min_displacement=0.0.
            Default is 0.0 (no filtering).
            
        Returns
        -------
        tuple[float, np.ndarray, np.ndarray]
            diffusion_coefficient : float
                The fitted diffusion coefficient (slope of MSD vs time).
            time_fit : np.ndarray
                The time values used in the final fit.
            fit : np.ndarray
                The fitted MSD values corresponding to time_fit.
        """
        # Try with the given min_displacement
        diffusion_coefficient, time_fit, fit = _core.diff_calculator(
            time.tolist(), mean_squared_displacement.tolist(),
            self.margin, self.min_window, self.max_window, self.max_error,
            min_displacement,
        )
        
        # If it failed (NaN) and min_displacement > 0, retry with 0.0
        if np.isnan(diffusion_coefficient) and min_displacement > 0:
            warnings.warn(f"Fitting failed with min_displacement={min_displacement}, retrying with min_displacement=0.0")
            diffusion_coefficient, time_fit, fit = _core.diff_calculator(
                time.tolist(), mean_squared_displacement.tolist(),
                self.margin, self.min_window, self.max_window, self.max_error,
                0.0,
            )
        
        return diffusion_coefficient, np.array(time_fit), np.array(fit)

    def repacking_results(self, transport_property_array: np.ndarray) -> list:
        """Return [nanmean, nanstd, n_finite] for an array of transport properties."""
        mean, std, n = _core.repacking_results(transport_property_array.tolist())
        return [mean, std, n]

    def electrical_conductivity(
        self,
        min_displacement: float = 0.0,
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
        plotting : bool
            Whether to plot the dipole MSDs and fits. Default is False.
        print_per_run : bool
            Whether to print the conductivity of each run. Default is False.
        """
        if not self.mandatory_ran:
            self.mandatory_properties()

        conductivity = np.zeros(len(self.f_file))
        for i in range(len(self.f_file)):
            path = self.f_file[i] / self.f_econd
            file_units = self._file_units(read_octp2_header(path))
            data = _core.parse_octp_file(str(path))
            time = np.array(data["Time"])
            msd_all = np.array(data["MSD_all"])
            slope, time_fit, fit = self.diff_calculator(
                time, msd_all, min_displacement=min_displacement
            )
            volume_native = self.volume[i] / file_units["volume_m3"]
            conductivity[i] = (slope * file_units["electrical_conductivity"]
                               / (volume_native * self.temperature[i]))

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

        self.results["Electrical conductivity/[S/m]"] = self.repacking_results(conductivity)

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

        # Common setup
        volume = unc.ufloat(
            self.results["Volume/[m^3]"][0],  # type: ignore[arg-type]
            self.results["Volume/[m^3]"][1],  # type: ignore[arg-type]
        )
        temperature = unc.ufloat(
            self.results["Temperature/[K]"][0],  # type: ignore[arg-type]
            self.results["Temperature/[K]"][1],  # type: ignore[arg-type]
        )

        if method == "direct":
            # Onsager method
            total_particle_count = sum(self.N_per_group)
            prefactor = co.e ** 2 * total_particle_count / (co.k * temperature * volume)  # type: ignore[operator]

            conductivity = unc.ufloat(0, 0)
            for i, (name_i, charge_i) in enumerate(zip(ion_names, ion_charges)):
                for j, (name_j, charge_j) in enumerate(zip(ion_names, ion_charges)):
                    if j < i:
                        continue
                    key = f"Onsager {name_i}{name_j}/[m^2/s]"
                    alt = f"Onsager {name_j}{name_i}/[m^2/s]"
                    if key in self.results.columns:
                        row = self.results[key]
                    elif alt in self.results.columns:
                        row = self.results[alt]
                    else:
                        raise KeyError(f"Onsager coefficient not found: '{key}'")

                    onsager_coefficient = unc.ufloat(row[0], row[1])  # type: ignore[arg-type]
                    partial_conductivity = onsager_coefficient * charge_i * charge_j * prefactor  # type: ignore[operator]
                    label = f"sig {name_i}{name_j}/[S/m]"
                    self.results[label] = [partial_conductivity.n, partial_conductivity.s, len(self.f_runs)]

                    if i == j:
                        conductivity += partial_conductivity  # type: ignore[operator]
                    else:
                        conductivity += 2 * partial_conductivity  # type: ignore[operator]

            self.results["E conduct Ons/[S/m]"] = [
                conductivity.n, conductivity.s, len(self.f_runs)
            ]

        elif method in ("nernst-einstein", "nernst-einstein-YH"):
            # Nernst-Einstein method
            particle_counts = [self.N_per_group[self.groups.index(n)] for n in ion_names]

            # For nernst-einstein-YH method, force YH_correction=True
            use_yh = method == "nernst-einstein-YH"
            correction_suffix = "YH_cor " if use_yh else ""

            electrical_conductivity = unc.ufloat(0, 0)
            for i, ion_name in enumerate(ion_names):
                key = f"Self diffusivity {correction_suffix}{ion_name}/[m^2/s]"
                diffusion_coefficient = unc.ufloat(self.results[key][0], self.results[key][1])  # type: ignore[arg-type]
                electrical_conductivity += diffusion_coefficient * particle_counts[i] * (ion_charges[i] * co.e) ** 2 / (co.k * temperature * volume)  # type: ignore[operator]

            self.results[f"E conduct NE{correction_suffix}/[S/m]"] = [
                electrical_conductivity.n, electrical_conductivity.s, len(self.f_runs)
            ]


# ─── module-level helpers (mirror original API) ──────────────────────────────

def local_maximum_finder(data: np.ndarray, search_start: int, neighbor_count: int) -> int:
    """Find the first local maximum in *data* starting from *search_start*."""
    return _core.local_maximum_finder(data.tolist(), search_start, neighbor_count)


def read(datafile: str | Path, export: str) -> pd.DataFrame:
    """Read an OCTP MSD output file and return a DataFrame.

    The *export* argument is accepted for API compatibility but is unused
    (the Rust parser avoids temporary files entirely).
    """
    return pd.DataFrame(_core.parse_octp_file(str(datafile)))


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



