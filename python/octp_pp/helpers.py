"""
Helper functions for solution physical properties, concentration conversions,
and experimental data readers.

Global constants (MOLECULAR_WEIGHTS, ION_CHARGES, DELTA_HOP, Q_BACK,
REACTION_SITES) are loaded from the bundled constants.jsonl at import time.
Call `load_constants()` to reload or customise them at runtime.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import TYPE_CHECKING

import h5py as h5
import numpy as np
import pandas as pd
from scipy.optimize import fsolve

from octp_pp import _octp_pp as _core   # type: ignore[import-untyped]

if TYPE_CHECKING:
    from octp_pp import PP_OCTP

# ─── constants ────────────────────────────────────────────────────────────────

_DEFAULT_CONSTANTS = Path(__file__).parent / "constants.jsonl"

MOLECULAR_WEIGHTS: dict = {}
ION_CHARGES: dict = {}
DELTA_HOP: float = 2.46e-10
Q_BACK: dict = {}
REACTION_SITES: dict = {}


def load_constants(path: str | Path | None = None, updates: dict | None = None) -> None:
    """Reload global constants from a JSONL file.

    Parameters
    ----------
    path:
        Path to a JSONL file.  Each line must be a JSON object with ``"name"``
        and ``"value"`` keys.  Defaults to the bundled ``constants.jsonl``.
    updates:
        Optional dict of overrides applied *after* loading the file.  Keys are
        constant names (``"MOLECULAR_WEIGHTS"``, ``"ION_CHARGES"``,
        ``"DELTA_HOP"``, ``"Q_BACK"``, ``"REACTION_SITES"``); values replace the
        loaded value entirely (dicts) or overwrite individual sub-keys when the
        constant is itself a dict and ``value`` is also a dict.

    Examples
    --------
    # Add a custom salt in the notebook:
    load_constants(updates={"MOLECULAR_WEIGHTS": {"MYCUSTOM": 123.45}})
    """
    global MOLECULAR_WEIGHTS, ION_CHARGES, DELTA_HOP, Q_BACK, REACTION_SITES

    src = Path(path) if path is not None else _DEFAULT_CONSTANTS
    with open(src) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            name, value = obj["name"], obj["value"]
            if name == "MOLECULAR_WEIGHTS":
                MOLECULAR_WEIGHTS = value
            elif name == "ION_CHARGES":
                ION_CHARGES = value
            elif name == "DELTA_HOP":
                DELTA_HOP = float(value)
            elif name == "Q_BACK":
                Q_BACK = value
            elif name == "REACTION_SITES":
                REACTION_SITES = value

    if updates:
        _apply_updates(updates)


def _apply_updates(updates: dict) -> None:
    global MOLECULAR_WEIGHTS, ION_CHARGES, DELTA_HOP, Q_BACK, REACTION_SITES
    for name, value in updates.items():
        if name == "MOLECULAR_WEIGHTS":
            if isinstance(value, dict):
                MOLECULAR_WEIGHTS.update(value)
            else:
                MOLECULAR_WEIGHTS = value
        elif name == "ION_CHARGES":
            if isinstance(value, dict):
                ION_CHARGES.update(value)
            else:
                ION_CHARGES = value
        elif name == "DELTA_HOP":
            DELTA_HOP = float(value)
        elif name == "Q_BACK":
            if isinstance(value, dict):
                Q_BACK.update(value)
            else:
                Q_BACK = value
        elif name == "REACTION_SITES":
            if isinstance(value, dict):
                REACTION_SITES.update(value)
            else:
                REACTION_SITES = value
        else:
            raise KeyError(f"Unknown constant name: {name!r}")


# Load defaults at import time
load_constants()


def export_constants(dest: str | Path | None = None) -> Path:
    """Copy the bundled ``constants.jsonl`` to *dest* (default: current working directory).

    Use this to obtain an editable copy of the default constants, then reload
    with :func:`load_constants`::

        import octp_pp
        octp_pp.export_constants()          # writes constants.jsonl to CWD
        # edit the file …
        octp_pp.load_constants("constants.jsonl")

    Parameters
    ----------
    dest:
        Destination path.  If a directory (or ``None``) the file is placed
        there as ``constants.jsonl``.  If a file path, that exact name is used.

    Returns
    -------
    Path
        The path of the written file.
    """
    import shutil

    target = Path(dest) if dest is not None else Path.cwd() / "constants.jsonl"
    if target.is_dir():
        target = target / "constants.jsonl"
    shutil.copy2(_DEFAULT_CONSTANTS, target)
    print(f"constants.jsonl written to {target}")
    return target


# ─── Laliberte (2007) density / viscosity ────────────────────────────────────

def statepoint_Laliberte(
    T: np.ndarray,
    m: np.ndarray,
    salt_name: str,
    file: str | Path,
) -> tuple[np.ndarray, np.ndarray]:
    """Density (kg/m³) and molarity (mol/L) via the Laliberte (2007) model.

    Parameters
    ----------
    T : np.ndarray   Temperature in Kelvin.
    m : np.ndarray   Molality in mol/kg water.
    salt_name : str  Salt key (e.g. ``"KOH"``).  Case-insensitive.
    file : str       Path to a Laliberte fits JSON file (see ``fits_laliberte.json``).
    
    Returns
    ----------
    rho : np.ndarray   Density in kg/m³.
    M : np.ndarray     Molarity in mol/L.
    """
    key = salt_name.upper()
    u_salt = MOLECULAR_WEIGHTS[key]

    with open(str(file)) as f:
        params = json.load(f)[key]["density"]

    rho_list, M_list = _core.laliberte_density(
        _to_list(T),
        _to_list(m),
        u_salt,
        params["C0"], params["C1"], params["C2"], params["C3"], params["C4"],
    )
    return np.asarray(rho_list), np.asarray(M_list)


def viscosity_Laliberte(
    T: np.ndarray,
    m: np.ndarray,
    salt_name: str,
    file: str | Path,
) -> np.ndarray:
    """Dynamic viscosity (Pa·s) via the Laliberte (2007) model.

    Parameters
    ----------
    T : np.ndarray   Temperature in Kelvin.
    m : np.ndarray   Molality in mol/kg water.
    salt_name : str  Salt key (e.g. ``"KOH"``).  Case-insensitive.
    file : str       Path to a Laliberte fits JSON file.
    """
    key = salt_name.upper()
    u_salt = MOLECULAR_WEIGHTS[key]

    with open(str(file)) as f:
        params = json.load(f)[key]["viscosity"]

    visc_list = _core.laliberte_viscosity(
        _to_list(T),
        _to_list(m),
        u_salt,
        params["V1"], params["V2"], params["V3"],
        params["V4"], params["V5"], params["V6"],
    )
    return np.asarray(visc_list)


# ─── conductivity models ──────────────────────────────────────────────────────

def dewane_conductivity(
    T: float,
    m: np.ndarray,
    salt_name: str,
    file_dewane: str | Path,
    file_density: str | Path,
    density_function=None,
) -> np.ndarray:
    """Dewane segmented polynomial conductivity model (S/m).

    JSON layout expected under ``data[SALT][temperature_C]``:
    ``"concentration_limits"`` — 5 floats defining 4 molarity segments;
    ``"fits"`` — list of 4 dicts with keys L0, S, e, A, B, C, D, E, F, G.
    """
    if density_function is None:
        density_function = statepoint_Laliberte

    with open(str(file_dewane)) as f:
        data = json.load(f)

    temp = round(T - 273.15)
    seg_data = data[salt_name.upper()][f"{temp}"]
    limits = list(seg_data["concentration_limits"])  # 5 floats

    _KEY_ORDER = ("L0", "S", "e", "A", "B", "C", "D", "E", "F", "G")
    coeffs = [float(seg[k]) for seg in seg_data["fits"] for k in _KEY_ORDER]

    m_arr = np.atleast_1d(np.asarray(m, dtype=float))
    _, c = density_function(np.array([T]), m_arr, salt_name, str(file_density))  # type: ignore[arg-type]
    return np.asarray(_core.dewane_eval(c.tolist(), limits, coeffs))


def KOH_conductivity_Gilliam_combined(
    T: np.ndarray,
    m: np.ndarray,
    salt_name: str,
    file_density: str | Path,
    density_function=None,
) -> np.ndarray:
    """Gilliam combined conductivity model for KOH (S/m).

    Uses Laliberte density below 80 °C (polynomial in molarity) and a
    mass-fraction polynomial above 80 °C.  The ``density_function`` argument
    is accepted for API compatibility but ignored — the Laliberte parameters
    are read from *file_density* directly and passed to the Rust kernel.
    """
    key = salt_name.upper()
    u_salt = MOLECULAR_WEIGHTS[key]

    with open(str(file_density)) as f:
        p = json.load(f)[key]["density"]

    return np.asarray(_core.koh_gilliam_eval(
        _to_list(T), _to_list(m), u_salt,
        p["C0"], p["C1"], p["C2"], p["C3"], p["C4"],
    ))


# ─── concentration conversions ────────────────────────────────────────────────

def mass_fraction_to_molality(
    mass_f: np.ndarray, salt_name: str, percentage: bool = False
) -> np.ndarray:
    """Mass fraction (or %) → molality (mol/kg)."""
    mass_f = np.asarray(mass_f, dtype=float)
    if percentage:
        mass_f = mass_f / 100
    u_salt = MOLECULAR_WEIGHTS[salt_name.upper()]  # g/mol — Rust converts to kg/mol internally
    return np.asarray(_core.mass_fraction_to_molality(_to_list(mass_f), u_salt))


def molality_to_mass_fraction(
    m: np.ndarray, salt_name: str, percentage: bool = False
) -> np.ndarray:
    """Molality (mol/kg) → mass fraction (or %)."""
    m = np.asarray(m, dtype=float)
    u_salt = MOLECULAR_WEIGHTS[salt_name.upper()]  # g/mol
    frac = np.asarray(_core.molality_to_mass_fraction(_to_list(m), u_salt))
    return frac * 100 if percentage else frac


def mol_fraction_to_molality(
    mol_f: np.ndarray, solvent_name: str, percentage: bool = False
) -> np.ndarray:
    """Mole fraction → molality (mol/kg solvent)."""
    mol_f = np.asarray(mol_f, dtype=float)
    if percentage:
        mol_f = mol_f / 100
    u_sol = MOLECULAR_WEIGHTS[solvent_name.upper()]  # g/mol
    return np.asarray(_core.mol_fraction_to_molality(_to_list(mol_f), u_sol))


def molality_to_mol_fraction(
    m: np.ndarray, solvent_name: str, percentage: bool = False
) -> np.ndarray:
    """Molality (mol/kg) → mole fraction of solute."""
    m = np.asarray(m, dtype=float)
    u_sol = MOLECULAR_WEIGHTS[solvent_name.upper()]  # g/mol
    frac = np.asarray(_core.molality_to_mol_fraction(_to_list(m), u_sol))
    return frac * 100 if percentage else frac


def molarity_to_molality(
    c: np.ndarray,
    T: float,
    salt_name: str,
    file_density: str | Path,
    density_function=None,
    tol: float = 1e-10,
    max_iter: int = 200,
) -> np.ndarray:
    """Molarity (mol/L) → molality (mol/kg) by inverting the Laliberte density model.

    Uses the Brent–Dekker algorithm in Rust (same convergence guarantee as
    ``scipy.optimize.brentq``).  Typically converges in 40–60 iterations per
    element.

    If a custom *density_function* is supplied the inversion falls back to
    ``scipy.optimize.fsolve`` (Python path).
    """
    if density_function is not None:
        # Custom density model: fall back to scipy element-by-element
        def residual(m_guess, c_val):
            _, c_new = density_function(np.array([T]), np.atleast_1d(m_guess), salt_name, str(file_density))  # type: ignore[arg-type]
            return c_new - c_val
        c_arr = np.atleast_1d(np.asarray(c, dtype=float))
        m_result = np.zeros_like(c_arr)
        for i, c_val in enumerate(c_arr):
            sol = fsolve(residual, x0=np.array([c_val]), args=(c_val,), xtol=tol, maxfev=max_iter)
            m_result[i] = sol[0]
        return m_result

    key = salt_name.upper()
    u_salt = MOLECULAR_WEIGHTS[key]
    with open(str(file_density)) as f:
        p = json.load(f)[key]["density"]
    return np.asarray(_core.molarity_to_molality(
        _to_list(c), float(T), u_salt,
        p["C0"], p["C1"], p["C2"], p["C3"], p["C4"],
        tol, int(max_iter),
    ))


# ─── biased random-walk utilities ────────────────────────────────────────────

def tau_calculator(
    sig_exp: float,
    sig_MD: float,
    T: float,
    Lbox: float,
    N: float,
    hop_distance: float,
) -> float:
    """Mean time between proton-transfer events τ (s)."""
    return _core.tau_calculator(sig_exp, sig_MD, T, Lbox, N, hop_distance)


def diffusion_adjustment(tau: float, delta_hop: float | None = None) -> float:
    """Diffusion-coefficient adjustment D_hop = δ²/(6τ) in m²/s."""
    if delta_hop is None:
        delta_hop = DELTA_HOP
    return _core.diffusion_adjustment(tau, delta_hop)


# ─── data readers ─────────────────────────────────────────────────────────────

def read_data(path: str | Path, name: str, for_windows: bool = False) -> pd.DataFrame:
    """Read a CSV file; use semicolon delimiter and comma decimal on Windows."""
    path = Path(path)
    if for_windows:
        return pd.read_csv(str(path / name), delimiter=";", decimal=",")
    return pd.read_csv(str(path / name))


def read_density(path: str | Path, salt_name: str) -> tuple[np.ndarray, np.ndarray]:
    """Read density data from an Excel sheet named *salt_name*."""
    data = pd.read_excel(str(path), salt_name.upper()).to_numpy()
    return data[:, 0], data[:, 1:]


def read_conductivity(
    path: str | Path,
    salt_name: str,
    temperatures: np.ndarray,
    concentrations: list[float],
    correction: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Read conductivity from an HDF5 file.

    Expected structure: /{SALT}/{T}C/{c}/measurements with datasets
    ``measured_temperature_c``, ``mol_per_kg``, ``electrical_conductivity_s_per_m``.

    Returns
    -------
    conc_real : mean measured molality per concentration slot.
    conductivity : 2-D array [n_conc × n_temp] in S/m.
    """
    conductivity = np.zeros((len(concentrations), temperatures.shape[0]))
    conc_real = np.zeros(len(concentrations))

    with h5.File(str(path), "r") as f:
        for i, temp in enumerate(temperatures):
            for j, conc in enumerate(concentrations):
                dset_path = f"{salt_name.upper()}/{int(temp)}C/{conc:.1f}/measurements"
                if dset_path in f:
                    dset = f[dset_path]
                    if isinstance(dset, h5.Dataset):
                        conc_real[j] = dset["mol_per_kg"].mean()
                        conductivity[j, i] = dset["electrical_conductivity_s_per_m"].mean() * correction
                else:
                    print(f"Path {dset_path} not found.")

    return conc_real, conductivity


def retrieve_property(
    temp: float,
    base_folder: str | Path,
    property: str,
    group: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Collect a scalar property across molality sub-directories."""
    base_folder = Path(base_folder)
    molality_dirs = [d for d in os.listdir(base_folder) if d.startswith("molality_")]
    molality, result, result_unc = [], [], []

    for d in molality_dirs:
        fp = base_folder / d / f"T_{int(temp)}" / "postprocessed.csv"
        if fp.exists():
            df = pd.read_csv(str(fp))
            mol_key = f"Molality {group}/[mol/kg]"
            if property in df.columns:
                molality.append(df[mol_key].iloc[0])
                result.append(df[property].iloc[0])
                result_unc.append(df[property].iloc[1])

    return np.array(molality), np.array(result), np.array(result_unc)


# ─── internal ─────────────────────────────────────────────────────────────────

def _to_list(x: float | int | np.ndarray) -> list[float]:
    """Convert scalar or numpy array to a plain Python list for Rust FFI."""
    if isinstance(x, (int, float, np.floating, np.integer)):
        return [float(x)]  # type: ignore[misc]
    return np.asarray(x, dtype=float).tolist()
