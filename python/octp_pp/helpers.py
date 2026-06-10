"""
Helper functions for solution physical properties, concentration conversions,
biased random-walk analysis, and experimental data readers.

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
import uncertainties as unc
from scipy.optimize import fsolve

from octp_pp import _octp_pp as _core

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


# ─── Laliberte (2007) density / viscosity ────────────────────────────────────

def statepoint_Laliberte(
    T: np.ndarray,
    m: np.ndarray,
    salt_name: str,
    file: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Density (kg/m³) and molarity (mol/L) via the Laliberte (2007) model.

    Parameters
    ----------
    T : np.ndarray   Temperature in Kelvin.
    m : np.ndarray   Molality in mol/kg water.
    salt_name : str  Salt key (e.g. ``"KOH"``).  Case-insensitive.
    file : str       Path to a Laliberte fits JSON file (see ``fits_laliberte.json``).
    """
    key = salt_name.upper()
    u_salt = MOLECULAR_WEIGHTS[key]

    with open(file) as f:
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
    file: str,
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

    with open(file) as f:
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
    file_dewane: str,
    file_density: str,
    density_function=None,
) -> np.ndarray:
    """Dewane polynomial conductivity model (S/m)."""
    if density_function is None:
        density_function = statepoint_Laliberte

    with open(file_dewane) as f:
        data = json.load(f)

    temp = round(T - 273.15)
    par = (
        tuple(data[salt_name.upper()][f"{temp}"]["concentration_limits"]),
        *data[salt_name.upper()][f"{temp}"]["fits"],
    )

    _, c = density_function(T, m, salt_name, file_density)

    def _poly(p, c_i):
        return (
            p["L0"]
            - p["S"] * c_i ** 0.5
            + p["e"] * c_i * np.log10(c_i)
            + p["A"] * c_i
            + p["B"] * c_i ** 1.5
            + p["C"] * c_i ** 2
            + p["D"] * c_i ** 2.5
            + p["E"] * c_i ** 3
            + p["F"] * c_i ** 4
            + p["G"] * c_i ** 5
        )

    def _eval_one(c_i):
        lims = par[0]
        for seg in range(1, 5):
            if lims[seg - 1] < c_i <= lims[seg]:
                return _poly(par[seg], c_i)
        raise ValueError(
            f"Concentration {c_i:.4g} mol/L out of Dewane bounds "
            f"[{lims[0]}, {lims[4]}]"
        )

    try:
        sig = np.array([_eval_one(c_i) for c_i in c])
        return sig * c / 10
    except TypeError:
        return _eval_one(float(c)) * float(c) / 10


def KOH_conductivity_Gilliam_combined(
    T: np.ndarray,
    m: np.ndarray,
    salt_name: str,
    file_density: str,
    density_function=None,
) -> np.ndarray:
    """Gilliam combined conductivity model for KOH (S/m).

    Uses different polynomial fits below and above 80 °C.
    """
    if density_function is None:
        density_function = statepoint_Laliberte

    T_threshold = 273.15 + 80.0

    if np.isscalar(T):
        if T < T_threshold:
            a, b, c_, d, e, f = -2.041, -0.0028, 0.005332, 207.2, 0.001043, -3e-7
            _, M = density_function(T, m, salt_name, file_density)
            sig = a*M + b*M**2 + c_*M*T + d*M/T + e*M**3 + f*(T*M)**2
        else:
            a, b, c_, d, e, f = 2.2204e-3, -1.3077e-3, 3.3647e-4, -10.7021, 7.0101e-6, -3.2033e-9
            w = molality_to_mass_fraction(m, salt_name.upper(), percentage=True)
            sig = a*w + b*w**2 + c_*w*T + d*w/T + e*w**3 + f*(T*w)**2
        return sig * 1e2

    T = np.asarray(T, dtype=float)
    m = np.asarray(m, dtype=float)
    sig = np.zeros_like(T)

    low = T < T_threshold
    if np.any(low):
        a, b, c_, d, e, f = -2.041, -0.0028, 0.005332, 207.2, 0.001043, -3e-7
        T_l, m_l = T[low], m[low] if m.ndim else m
        _, M = density_function(T_l, m_l, salt_name, file_density)
        sig[low] = a*M + b*M**2 + c_*M*T_l + d*M/T_l + e*M**3 + f*(T_l*M)**2

    high = ~low
    if np.any(high):
        a, b, c_, d, e, f = 2.2204e-3, -1.3077e-3, 3.3647e-4, -10.7021, 7.0101e-6, -3.2033e-9
        T_h, m_h = T[high], m[high] if m.ndim else m
        w = molality_to_mass_fraction(m_h, salt_name.upper(), percentage=True)
        sig[high] = a*w + b*w**2 + c_*w*T_h + d*w/T_h + e*w**3 + f*(T_h*w)**2

    return sig * 1e2


# ─── concentration conversions ────────────────────────────────────────────────

def mass_fraction_to_molality(
    mass_f: np.ndarray, salt_name: str, percentage: bool = False
) -> np.ndarray:
    """Mass fraction (or %) → molality (mol/kg)."""
    if percentage:
        mass_f = mass_f / 100
    u = MOLECULAR_WEIGHTS[salt_name.upper()] / 1000  # kg/mol
    return mass_f / ((1 - mass_f) * u)


def molality_to_mass_fraction(
    m: np.ndarray, salt_name: str, percentage: bool = False
) -> np.ndarray:
    """Molality (mol/kg) → mass fraction (or %)."""
    u = MOLECULAR_WEIGHTS[salt_name.upper()] / 1000  # kg/mol
    frac = 1 / (1 + 1 / (m * u))
    return frac * 100 if percentage else frac


def mol_fraction_to_molality(
    mol_f: np.ndarray, solvent_name: str, percentage: bool = False
) -> np.ndarray:
    """Mole fraction → molality (mol/kg solvent)."""
    if percentage:
        mol_f = mol_f / 100
    u = MOLECULAR_WEIGHTS[solvent_name.upper()] / 1000  # kg/mol
    return mol_f / (u * (1 - mol_f))


def molality_to_mol_fraction(
    m: np.ndarray, solvent_name: str, percentage: bool = False
) -> np.ndarray:
    """Molality (mol/kg) → mole fraction of solute."""
    u = MOLECULAR_WEIGHTS[solvent_name.upper()] / 1000  # kg/mol
    frac = 1 / (1 + 1 / (m * u))
    return frac * 100 if percentage else frac


def molarity_to_molality(
    c: np.ndarray,
    T: float,
    salt_name: str,
    file_density: str,
    density_function=None,
    tol: float = 1e-6,
    max_iter: int = 100,
) -> np.ndarray:
    """Molarity (mol/L) → molality (mol/kg) via numerical inversion of the density model."""
    if density_function is None:
        density_function = statepoint_Laliberte

    def residual(m_guess, c_val):
        _, c_new = density_function(T, np.atleast_1d(m_guess), salt_name, file_density)
        return c_new - c_val

    c = np.atleast_1d(c)
    m_result = np.zeros_like(c)
    for i, c_val in enumerate(c):
        sol = fsolve(residual, x0=np.array([c_val]), args=(c_val,), xtol=tol, maxfev=max_iter)
        m_result[i] = sol[0]
    return m_result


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

def read_data(path: str, name: str, for_windows: bool = False) -> pd.DataFrame:
    """Read a CSV file; use semicolon delimiter and comma decimal on Windows."""
    if for_windows:
        return pd.read_csv(os.path.join(path, name), delimiter=";", decimal=",")
    return pd.read_csv(os.path.join(path, name))


def read_density(path: str, salt_name: str) -> tuple[np.ndarray, np.ndarray]:
    """Read density data from an Excel sheet named *salt_name*."""
    data = pd.read_excel(path, salt_name.upper()).to_numpy()
    return data[:, 0], data[:, 1:]


def read_conductivity(
    path: str,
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

    with h5.File(path, "r") as f:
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
    base_folder: str,
    property: str,
    group: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Collect a scalar property across molality sub-directories."""
    molality_dirs = [d for d in os.listdir(base_folder) if d.startswith("molality_")]
    molality, result, result_unc = [], [], []

    for d in molality_dirs:
        fp = os.path.join(base_folder, d, f"T_{int(temp)}", "postprocessed.csv")
        if os.path.exists(fp):
            df = pd.read_csv(fp)
            mol_key = f"Molality {group}/[mol/kg]"
            if property in df.columns:
                molality.append(df[mol_key].iloc[0])
                result.append(df[property].iloc[0])
                result_unc.append(df[property].iloc[1])

    return np.array(molality), np.array(result), np.array(result_unc)


# ─── biased random walk ───────────────────────────────────────────────────────

def biassed_random_walk(
    mixture: "PP_OCTP",
    exp_data_file: str,
    debug: bool = False,
) -> None:
    """Apply the biased random-walk (BRW) correction to a PP_OCTP result set.

    Reads experimental conductivity from *exp_data_file* (Excel), matches it to
    the simulated molality, computes τ and D_BRW via the Rust core, and writes
    the corrected values back into ``mixture.results``.
    """
    molality_oh = mixture.results.get("Molality OH/[mol/kg]")[0]
    try:
        molality_scn = mixture.results.get("Molality SCN/[mol/kg]")[0]
    except (KeyError, TypeError):
        molality_scn = 0.0

    if molality_scn <= 0.0:
        df_exp = pd.read_excel(exp_data_file, sheet_name="Conductivity_Single_Component")
        exp_m_oh = pd.to_numeric(df_exp.iloc[6:15, 30], errors="coerce")
        exp_cond = df_exp.iloc[6:15, 32]
        exp_cond_unc = df_exp.iloc[6:15, 33]

        mol_oh_val = float(molality_oh)
        exp_m_oh = pd.to_numeric(exp_m_oh, errors="coerce")
        mask = (
            exp_m_oh.round(1) == round(mol_oh_val, 1)
            if mol_oh_val < 1.25
            else exp_m_oh.round(0) == float(round(mol_oh_val))
        )

        if not mask.any():
            if debug:
                print(f"No experimental match for m(OH)={mol_oh_val:.3g}")
            return

        idx = exp_m_oh[mask].index[0]
        sig_exp = unc.ufloat(exp_cond.loc[idx], exp_cond_unc.loc[idx])

        if debug:
            print(
                f"Matched m(OH)_sim={mol_oh_val:.3g}, m(OH)_exp={float(exp_m_oh.loc[idx]):.3g}, "
                f"σ_exp={sig_exp:.4g} S/m"
            )
    else:
        df_exp = pd.read_excel(exp_data_file, sheet_name="Conductivity_Mixed_Component")
        exp_m_oh = pd.to_numeric(df_exp.iloc[5:42, 39], errors="coerce")
        exp_m_scn = pd.to_numeric(df_exp.iloc[5:42, 41], errors="coerce")
        exp_cond = pd.to_numeric(df_exp.iloc[5:42, 43], errors="coerce")
        exp_cond_unc = pd.to_numeric(df_exp.iloc[5:42, 44], errors="coerce")

        mol_oh_val = float(molality_oh)
        mol_scn_val = float(molality_scn)

        mask_oh = (
            exp_m_oh.round(1) == round(mol_oh_val, 1)
            if mol_oh_val < 1.25
            else exp_m_oh.round(0) == float(round(mol_oh_val))
        )
        mask_scn = (
            exp_m_scn.round(1) == round(mol_scn_val, 1)
            if mol_scn_val < 1.25
            else exp_m_scn.round(0) == float(round(mol_scn_val))
        )
        mask = mask_oh & mask_scn

        if not mask.any():
            if debug:
                print(
                    f"No experimental match for m(OH)={mol_oh_val:.3g}, m(SCN)={mol_scn_val:.3g}"
                )
            return

        idx = exp_m_oh[mask].index[0]
        sig_exp = unc.ufloat(exp_cond.loc[idx], exp_cond_unc.loc[idx])

        if debug:
            print(
                f"Matched m(OH)_sim={mol_oh_val:.3g}, m(OH)_exp={float(exp_m_oh.loc[idx]):.3g}, "
                f"m(SCN)_sim={mol_scn_val:.3g}, m(SCN)_exp={float(exp_m_scn.loc[idx]):.3g}, "
                f"σ_exp={sig_exp} S/m"
            )

    chemical_species = mixture.groups
    if "OH" in chemical_species:
        hopping_species = "OH"
    elif "H3O" in chemical_species:
        hopping_species = "H3O"
    else:
        raise ValueError("No hopping species (OH or H3O) found in groups")

    hopping_idx = chemical_species.index(hopping_species)
    N_hop = mixture.N_per_group[hopping_idx]
    hopping_charge = ION_CHARGES.get(hopping_species.upper(), 0)

    q = Q_BACK[hopping_species]
    n = REACTION_SITES[hopping_species]

    V = unc.ufloat(mixture.results["Volume/[m^3]"][0], mixture.results["Volume/[m^3]"][1])
    T = unc.ufloat(mixture.results["Temperature/[K]"][0], mixture.results["Temperature/[K]"][1])
    sig_cmd = unc.ufloat(
        mixture.results["E conduct Ons/[S/m]"][0],
        mixture.results["E conduct Ons/[S/m]"][1],
    )

    cor = "YH_cor "
    diff = unc.ufloat(
        mixture.results[f"Self diffusivity {cor}{hopping_species}/[m^2/s]"][0],
        mixture.results[f"Self diffusivity {cor}{hopping_species}/[m^2/s]"][1],
    )
    ons = unc.ufloat(
        mixture.results[f"Onsager {hopping_species}{hopping_species}/[m^2/s]"][0],
        mixture.results[f"Onsager {hopping_species}{hopping_species}/[m^2/s]"][1],
    )

    import scipy.constants as _const

    ons_BRW = _const.k * T * V * (sig_exp - sig_cmd) / (mixture.N_tot * _const.e**2 * hopping_charge**2)
    diff_BRW = _const.k * T * V * (sig_exp - sig_cmd) / (N_hop * _const.e**2 * hopping_charge**2)

    bias = (n - n * q) / (n + n * q - 2)
    random_walk = DELTA_HOP**2 / 6
    ion_lifetime_BRW = (
        bias * random_walk * (N_hop * _const.e**2 * hopping_charge**2)
        / (_const.k * T * V * (sig_exp - sig_cmd))
    )

    mixture.results[f"lifetime {hopping_species}/[s]"] = [ion_lifetime_BRW.n, ion_lifetime_BRW.s, len(mixture.f_runs)]
    mixture.results[f"Ons BRW {hopping_species}/[m^2/s]"] = [ons_BRW.n, ons_BRW.s, len(mixture.f_runs)]
    mixture.results[f"Ons CBRW {hopping_species}/[m^2/s]"] = [(ons + ons_BRW).n, (ons + ons_BRW).s, len(mixture.f_runs)]
    mixture.results[f"Diff BRW {hopping_species}/[m^2/s]"] = [diff_BRW.n, diff_BRW.s, len(mixture.f_runs)]
    mixture.results[f"Diff CBRW {cor}{hopping_species}/[m^2/s]"] = [(diff + diff_BRW).n, (diff + diff_BRW).s, len(mixture.f_runs)]


# ─── internal ─────────────────────────────────────────────────────────────────

def _to_list(x) -> list:
    """Convert scalar or numpy array to a plain Python list for Rust FFI."""
    if np.isscalar(x):
        return [float(x)]
    return np.asarray(x, dtype=float).tolist()
