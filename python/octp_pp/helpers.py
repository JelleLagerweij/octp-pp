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
    temperature: np.ndarray,
    molality: np.ndarray,
    salt_name: str,
    file: str | Path,
) -> tuple[np.ndarray, np.ndarray]:
    """Density (kg/m³) and molarity (mol/L) via the Laliberte (2007) model.

    Parameters
    ----------
    temperature : np.ndarray   Temperature in Kelvin.
    molality : np.ndarray   Molality in mol/kg water.
    salt_name : str  Salt key (e.g. ``"KOH"``).  Case-insensitive.
    file : str       Path to a Laliberte fits JSON file (see ``fits_laliberte.json``).
    
    Returns
    ----------
    density : np.ndarray   Density in kg/m³.
    molarity : np.ndarray     Molarity in mol/L.
    """
    key = salt_name.upper()
    if key not in MOLECULAR_WEIGHTS:
        raise ValueError(
            f"Salt name '{salt_name}' not found. Available salts: "
            f"{', '.join(sorted(MOLECULAR_WEIGHTS.keys()))}."
        )
    molecular_weight = MOLECULAR_WEIGHTS[key]

    with open(str(file)) as f:
        params = json.load(f)[key]["density"]

    density_list, molarity_list = _core.laliberte_density(
        _to_list(temperature),
        _to_list(molality),
        molecular_weight,
        params["C0"], params["C1"], params["C2"], params["C3"], params["C4"],
    )
    return np.asarray(density_list), np.asarray(molarity_list)


def viscosity_Laliberte(
    temperature: np.ndarray,
    molality: np.ndarray,
    salt_name: str,
    file: str | Path,
) -> np.ndarray:
    """Dynamic viscosity (Pa·s) via the Laliberte (2007) model.

    Parameters
    ----------
    temperature : np.ndarray   Temperature in Kelvin.
    molality : np.ndarray   Molality in mol/kg water.
    salt_name : str  Salt key (e.g. ``"KOH"``).  Case-insensitive.
    file : str       Path to a Laliberte fits JSON file.
    """
    key = salt_name.upper()
    if key not in MOLECULAR_WEIGHTS:
        raise ValueError(
            f"Salt name '{salt_name}' not found. Available salts: "
            f"{', '.join(sorted(MOLECULAR_WEIGHTS.keys()))}."
        )
    molecular_weight = MOLECULAR_WEIGHTS[key]

    with open(str(file)) as f:
        params = json.load(f)[key]["viscosity"]

    viscosity_list = _core.laliberte_viscosity(
        _to_list(temperature),
        _to_list(molality),
        molecular_weight,
        params["V1"], params["V2"], params["V3"],
        params["V4"], params["V5"], params["V6"],
    )
    return np.asarray(viscosity_list)


# ─── conductivity models ──────────────────────────────────────────────────────

def dewane_conductivity(
    temperature: float,
    molality: np.ndarray,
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
    key = salt_name.upper()
    if key not in MOLECULAR_WEIGHTS:
        raise ValueError(
            f"Salt name '{salt_name}' not found. Available salts: "
            f"{', '.join(sorted(MOLECULAR_WEIGHTS.keys()))}."
        )
    
    if density_function is None:
        density_function = statepoint_Laliberte

    with open(str(file_dewane)) as f:
        data = json.load(f)

    temperature_c = round(temperature - 273.15)
    seg_data = data[salt_name.upper()][f"{temperature_c}"]
    limits = list(seg_data["concentration_limits"])  # 5 floats

    _KEY_ORDER = ("L0", "S", "e", "A", "B", "C", "D", "E", "F", "G")
    coefficients = [float(seg[k]) for seg in seg_data["fits"] for k in _KEY_ORDER]

    molality_array = np.atleast_1d(np.asarray(molality, dtype=float))
    _, molarity = density_function(np.array([temperature]), molality_array, salt_name, str(file_density))  # type: ignore[arg-type]
    return np.asarray(_core.dewane_eval(molarity.tolist(), limits, coefficients))


def KOH_conductivity_Gilliam_combined(
    temperature: np.ndarray,
    molality: np.ndarray,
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
    if key not in MOLECULAR_WEIGHTS:
        raise ValueError(
            f"Salt name '{salt_name}' not found. Available salts: "
            f"{', '.join(sorted(MOLECULAR_WEIGHTS.keys()))}."
        )
    molecular_weight = MOLECULAR_WEIGHTS[key]

    with open(str(file_density)) as f:
        parameters = json.load(f)[key]["density"]

    return np.asarray(_core.koh_gilliam_eval(
        _to_list(temperature), _to_list(molality), molecular_weight,
        parameters["C0"], parameters["C1"], parameters["C2"], parameters["C3"], parameters["C4"],
    ))


# ─── concentration conversions ────────────────────────────────────────────────

def mass_fraction_to_molality(
    mass_fraction: np.ndarray, salt_name: str, percentage: bool = False
) -> np.ndarray:
    """Mass fraction (or %) → molality (mol/kg)."""
    key = salt_name.upper()
    if key not in MOLECULAR_WEIGHTS:
        raise ValueError(
            f"Salt name '{salt_name}' not found. Available salts: "
            f"{', '.join(sorted(MOLECULAR_WEIGHTS.keys()))}."
        )
    mass_fraction = np.asarray(mass_fraction, dtype=float)
    if percentage:
        mass_fraction = mass_fraction / 100
    molecular_weight = MOLECULAR_WEIGHTS[key]  # g/mol — Rust converts to kg/mol internally
    return np.asarray(_core.mass_fraction_to_molality(_to_list(mass_fraction), molecular_weight))


def molality_to_mass_fraction(
    molality: np.ndarray, salt_name: str, percentage: bool = False
) -> np.ndarray:
    """Molality (mol/kg) → mass fraction (or %)."""
    key = salt_name.upper()
    if key not in MOLECULAR_WEIGHTS:
        raise ValueError(
            f"Salt name '{salt_name}' not found. Available salts: "
            f"{', '.join(sorted(MOLECULAR_WEIGHTS.keys()))}."
        )
    molality = np.asarray(molality, dtype=float)
    molecular_weight = MOLECULAR_WEIGHTS[key]
    mass_fraction = np.asarray(_core.molality_to_mass_fraction(_to_list(molality), molecular_weight))
    return mass_fraction * 100 if percentage else mass_fraction


def mole_fraction_to_molality(
    mole_fraction: np.ndarray, solvent_name: str, percentage: bool = False
) -> np.ndarray:
    """Mole fraction → molality (mol/kg solvent)."""
    key = solvent_name.upper()
    if key not in MOLECULAR_WEIGHTS:
        raise ValueError(
            f"Solvent name '{solvent_name}' not found. Available solvents: "
            f"{', '.join(sorted(MOLECULAR_WEIGHTS.keys()))}."
        )
    mole_fraction = np.asarray(mole_fraction, dtype=float)
    if percentage:
        mole_fraction = mole_fraction / 100
    molecular_weight = MOLECULAR_WEIGHTS[key]
    return np.asarray(_core.mole_fraction_to_molality(_to_list(mole_fraction), molecular_weight))


def molality_to_mole_fraction(
    molality: np.ndarray, solvent_name: str, percentage: bool = False
) -> np.ndarray:
    """Molality (mol/kg) → mole fraction of solute."""
    key = solvent_name.upper()
    if key not in MOLECULAR_WEIGHTS:
        raise ValueError(
            f"Solvent name '{solvent_name}' not found. Available solvents: "
            f"{', '.join(sorted(MOLECULAR_WEIGHTS.keys()))}."
        )
    molality = np.asarray(molality, dtype=float)
    molecular_weight = MOLECULAR_WEIGHTS[key]
    mole_fraction = np.asarray(_core.molality_to_mole_fraction(_to_list(molality), molecular_weight))
    return mole_fraction * 100 if percentage else mole_fraction


def molarity_to_molality(
    molarity: np.ndarray,
    temperature: float,
    salt_name: str,
    file_density: str | Path,
    density_function=None,
    tolerance: float = 1e-10,
    maximum_iterations: int = 200,
) -> np.ndarray:
    """Molarity (mol/L) → molality (mol/kg) by inverting the Laliberte density model.

    Uses the Brent–Dekker algorithm in Rust (same convergence guarantee as
    ``scipy.optimize.brentq``).  Typically converges in 40–60 iterations per
    element.

    If a custom *density_function* is supplied the inversion falls back to
    ``scipy.optimize.fsolve`` (Python path).
    """
    key = salt_name.upper()
    if key not in MOLECULAR_WEIGHTS:
        raise ValueError(
            f"Salt name '{salt_name}' not found. Available salts: "
            f"{', '.join(sorted(MOLECULAR_WEIGHTS.keys()))}."
        )
    
    if density_function is not None:
        # Custom density model: fall back to scipy element-by-element
        def residual(molality_guess, target_molarity):
            _, molarity_from_density = density_function(np.array([temperature]), np.atleast_1d(molality_guess), salt_name, str(file_density))  # type: ignore[arg-type]
            return molarity_from_density - target_molarity
        molarity_array = np.atleast_1d(np.asarray(molarity, dtype=float))
        molality_result = np.zeros_like(molarity_array)
        for i, target_molarity in enumerate(molarity_array):
            # Use target_molarity as initial guess for molality (reasonable approximation)
            sol = fsolve(residual, x0=np.array([target_molarity]), args=(target_molarity,), xtol=tolerance, maxfev=maximum_iterations)
            molality_result[i] = sol[0]
        return molality_result

    key = salt_name.upper()
    molecular_weight = MOLECULAR_WEIGHTS[key]
    with open(str(file_density)) as f:
        parameters = json.load(f)[key]["density"]
    return np.asarray(_core.molarity_to_molality(
        _to_list(molarity), float(temperature), molecular_weight,
        parameters["C0"], parameters["C1"], parameters["C2"], parameters["C3"], parameters["C4"],
        tolerance, int(maximum_iterations),
    ))


# ─── biased random-walk utilities ────────────────────────────────────────────

def tau_calculator(
    experimental_conductivity: float,
    md_conductivity: float,
    temperature: float,
    box_length: float,
    particle_count: float,
    hop_distance: float,
) -> float:
    """Mean time between proton-transfer events τ (s)."""
    return _core.tau_calculator(experimental_conductivity, md_conductivity, temperature, box_length, particle_count, hop_distance)


def diffusion_adjustment(time_between_hops: float, hop_distance: float | None = None) -> float:
    """Diffusion-coefficient adjustment D_hop = δ²/(6τ) in m²/s."""
    if hop_distance is None:
        hop_distance = DELTA_HOP
    return _core.diffusion_adjustment(time_between_hops, hop_distance)


# ─── data readers ─────────────────────────────────────────────────────────────

def read_data(path: str | Path, name: str, for_windows: bool = False) -> pd.DataFrame:
    """Read a CSV file; use semicolon delimiter and comma decimal on Windows."""
    path = Path(path)
    if for_windows:
        return pd.read_csv(str(path / name), delimiter=";", decimal=",")
    return pd.read_csv(str(path / name))


def read_density(path: str | Path, salt_name: str) -> tuple[np.ndarray, np.ndarray]:
    """Read density data from an Excel sheet named *salt_name*."""
    key = salt_name.upper()
    if key not in MOLECULAR_WEIGHTS:
        raise ValueError(
            f"Salt name '{salt_name}' not found. Available salts: "
            f"{', '.join(sorted(MOLECULAR_WEIGHTS.keys()))}."
        )
    data = pd.read_excel(str(path), key).to_numpy()
    return data[:, 0], data[:, 1:]


def read_conductivity(
    path: str | Path,
    salt_name: str,
    temperatures: np.ndarray,
    molalities: list[float],
    correction_factor: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Read conductivity from an HDF5 file.

    Expected structure: /{SALT}/{T}C/{molality}/measurements with datasets
    ``measured_temperature_c``, ``mol_per_kg``, ``electrical_conductivity_s_per_m``.

    Returns
    -------
    molality_real : mean measured molality per molality slot.
    conductivity : 2-D array [n_molality × n_temp] in S/m.
    """
    conductivity = np.zeros((len(molalities), temperatures.shape[0]))
    molality_real = np.zeros(len(molalities))

    with h5.File(str(path), "r") as f:
        for i, temperature in enumerate(temperatures):
            for j, molality in enumerate(molalities):
                dset_path = f"{salt_name.upper()}/{int(temperature)}C/{molality:.1f}/measurements"
                if dset_path in f:
                    dset = f[dset_path]
                    if isinstance(dset, h5.Dataset):
                        molality_real[j] = dset["mol_per_kg"].mean()
                        conductivity[j, i] = dset["electrical_conductivity_s_per_m"].mean() * correction_factor
                else:
                    print(f"Path {dset_path} not found.")

    return molality_real, conductivity


def retrieve_property(
    temperature: float,
    base_folder: str | Path,
    property_name: str,
    group: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Collect a scalar property across molality sub-directories."""
    base_folder = Path(base_folder)
    molality_dirs = [d for d in os.listdir(base_folder) if d.startswith("molality_")]
    molality_values, property_values, property_uncertainties = [], [], []

    for d in molality_dirs:
        fp = base_folder / d / f"T_{int(temperature)}" / "postprocessed.csv"
        if fp.exists():
            df = pd.read_csv(str(fp))
            molality_key = f"Molality {group}/[mol/kg]"
            if property_name in df.columns:
                molality_values.append(df[molality_key].iloc[0])
                property_values.append(df[property_name].iloc[0])
                property_uncertainties.append(df[property_name].iloc[1])

    return np.array(molality_values), np.array(property_values), np.array(property_uncertainties)


# ─── internal ─────────────────────────────────────────────────────────────────

def _to_list(x: float | int | np.ndarray) -> list[float]:
    """Convert scalar or numpy array to a plain Python list for Rust FFI."""
    if isinstance(x, (int, float, np.floating, np.integer)):
        return [float(x)]  # type: ignore[misc]
    return np.asarray(x, dtype=float).tolist()


# ─── Tests ─────────────────────────────────────────────────────────────────────

import pytest


def test_load_constants():
    """Test that constants load correctly from bundled JSONL."""
    load_constants()
    assert "NAOH" in MOLECULAR_WEIGHTS
    assert "NASCN" in MOLECULAR_WEIGHTS
    assert "WAT" in MOLECULAR_WEIGHTS
    assert "KOH" in MOLECULAR_WEIGHTS
    assert DELTA_HOP > 0


def test_export_constants():
    """Test that constants can be exported to a file."""
    import tempfile
    import os
    with tempfile.TemporaryDirectory() as tmpdir:
        path = export_constants(dest=tmpdir)
        assert os.path.exists(path)
        assert path.name == "constants.jsonl"


def test_mass_fraction_to_molality_scalar():
    """Test mass fraction to molality conversion with scalar input."""
    result = mass_fraction_to_molality(np.array([0.1]), "NAOH")
    assert isinstance(result, (float, np.ndarray))
    assert result[0] > 0


def test_molality_to_mass_fraction_scalar():
    """Test molality to mass fraction conversion with scalar input."""
    result = molality_to_mass_fraction(np.array([1.0]), "NAOH")
    assert 0 < result[0] < 1


def test_conversion_roundtrip_mass_fraction():
    """Test that mass_fraction <-> molality conversions are consistent."""
    mf = 0.05
    mol = mass_fraction_to_molality(np.array([mf]), "NAOH")
    mf_back = molality_to_mass_fraction(mol, "NAOH")
    assert abs(mf - mf_back[0]) < 1e-10


def test_conversion_roundtrip_mole_fraction():
    """Test that mole_fraction <-> molality conversions are consistent."""
    x = 0.1
    mol = mole_fraction_to_molality(np.array([x]), "WAT")
    x_back = molality_to_mole_fraction(mol, "WAT")
    assert abs(x - x_back[0]) < 1e-10


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
