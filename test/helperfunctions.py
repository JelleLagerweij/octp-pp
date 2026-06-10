import pandas as pd
import h5py as h5
import numpy as np
import os
from plotly.subplots import make_subplots
import plotly.express as px
import plotly.graph_objects as go
import scipy.constants as const
from scipy.optimize import fsolve
import json
import origional_python_class as octp
import uncertainties as unc

    
### GLOBAL CONSTANTS
# Dictionary of molecular weights in g/mol
MOLECULAR_WEIGHTS = {
    "KOH": 56.1056,    # Potassium hydroxide g/mol
    "NAOH": 39.9971,   # Sodium hydroxide g/mol
    "HCL": 36.4609,    # Hydrochloric acid g/mol
    "NASCN": 81.072,   # Sodium thiocyanate g/mol
    "WAT": 18.01528    # Water g/mol
}

ION_CHARGES: dict = {
    "K": 1,    # Potassium ion charge
    "NA": 1,   # Sodium ion charge
    "OH": -1,  # Hydroxide ion charge
    "H3O": 1,  # Hydronium ion charge
    "H": 1,    # Hydrogen ion charge
    "CL": -1,   # Chloride ion charge
    "SCN": -1   # Thiocyanate ion charge
}

DELTA_HOP: float = 2.46e-10  # from Lagerweij et al. JPCB 2025 and Fischer et al. Chem. Sci. 2018

Q_BACK: dict = {
    "OH": 0.4,    # from Lagerweij et al. JPCB 2025
    "H3O": 0.652     # from Fischer et al.Chem. Sci. 2018
}

REACTION_SITES: dict = {
    "OH":4,    # from Lagerweij et al. JPCB 2025
    "H3O": 3     # from Fischer et al. Chem. Sci. 2018
}

### GENERAL DENSITY, VISCOSITY AND CONDUCTIVITY FUNCTIONS
def statepoint_Laliberte(T: np.ndarray, m: np.ndarray, salt_name: str, file: str) -> tuple[np.ndarray, np.ndarray]:
    """
    Calculate the density of a solution based on the Laliberte et al. (2007) model.

    Parameters
    ----------
    T : np.ndarray
        Temperature in Kelvin.
    m : np.ndarray
        mol/kg water.
    salt_name : str
        Name of the salt (e.g., "KOH", "NaOH", "HCl", "NASCN").
        Must be a key in the MOLECULAR_WEIGHTS dictionary
        and in the json file.
    file : str
        Path to the JSON file containing fit parameters of Laliberte.
    

    Returns
    -------
    np.ndarray
        Density of the solution in kg/m^3.
    np.ndarray
        Molarity of the solution in mol/m^3.
    """

    # compute weight percentage from molality
    # m = molality = mol/kg solvent
    wW = (m * MOLECULAR_WEIGHTS[salt_name.upper()]) / (m * MOLECULAR_WEIGHTS[salt_name.upper()] + 1000)
    
    with open(file, 'r') as f:
        data = json.load(f)
    
    salt_data = data[salt_name.upper()]['density']
    c0 = salt_data['C0']
    c1 = salt_data['C1']
    c2 = salt_data['C2']
    c3 = salt_data['C3']
    c4 = salt_data['C4']

    Tc = T-const.zero_Celsius

    # weird water density fit equation
    rho_wat = (((((-2.8054253e-10*Tc + 1.0556302e-7)*Tc - 4.6170461e-5)*Tc -
                 7.9870401e-3)*Tc + 16.945176)*Tc + 999.83952) / (1 + 0.01687985*Tc)
    
    appvol =  (wW+c2+c3*Tc)/(c0*wW + c1)/np.exp(0.000001*(Tc + c4)**2)

    # combined density is sort of weighted average on weight fraction
    rho = (1/(wW*appvol+(1-wW)/rho_wat))
    M = wW*rho/(MOLECULAR_WEIGHTS[salt_name.upper()])  # molarity in mol/m^3
    return rho, M

def viscosity_Laliberte(T: np.ndarray, m: np.ndarray, salt_name: str, file: str) -> np.ndarray:
    """
    Calculate the density of a solution based on the Laliberte et al. (2007) model.

    Parameters
    ----------
    T : np.ndarray
        Temperature in Kelvin.
    m : np.ndarray
        mol/kg water.
    salt_name : str
        Name of the salt (e.g., "KOH", "NaOH", "HCl").
        Must be a key in the MOLECULAR_WEIGHTS dictionary
        and in the json file.
    file : str
        Path to the JSON file containing fit parameters of Laliberte.
    

    Returns
    -------
    np.ndarray
        viscosity of the solution in Pa.s.
    """

    # compute weight percentage from molality
    # m = molality = mol/kg solvent
    wW = (m * MOLECULAR_WEIGHTS[salt_name.upper()]) / (m * MOLECULAR_WEIGHTS[salt_name.upper()] + 1000)
    
    with open(file, 'r') as f:
        data = json.load(f)
    
    salt_data = data[salt_name.upper()]['viscosity']
    v1 = salt_data['V1']
    v2 = salt_data['V2']
    v3 = salt_data['V3']
    v4 = salt_data['V4']
    v5 = salt_data['V5']
    v6 = salt_data['V6']

    Tc = T-const.zero_Celsius

    # weird water viscosity fit equation
    visc_wat=(Tc+245.9996)/((0.055943*Tc+5.284245)*Tc+137.3664)

    visc_sol = np.exp((v1*wW**v2 + v3)/(Tc*v4+1)) / (v5*wW**v6+1)

    visc = (np.power(visc_sol, wW)*np.power(visc_wat, 1-wW))  # combined viscosity
    return visc*1e-3


def dewane_conductivity(T: float, m: np.ndarray, salt_name: str, file_dewane: str, file_density:str, density_function=statepoint_Laliberte) -> np.ndarray:

    with open(file_dewane) as f:
        data = json.load(f)

    temp = round(T - const.zero_Celsius)  # Convert temperature to Celsius
    par = (tuple(data[salt_name.upper()][f'{temp}']['concentration_limits']), *data[salt_name.upper()][f'{temp}']['fits'])

    
    _, c = density_function(T, m, salt_name, file_density)

    try:
        sig = np.zeros_like(m, dtype=float)
        for i, c_i in enumerate(c):
            if (par[0][0] < c_i <= par[0][1]):
                sig[i] = par[1]['L0'] - par[1]['S']*c_i**(1/2) + par[1]['e']*c_i*np.log10(c_i) + par[1]['A']*c_i + par[1]['B']*c_i**(3/2) + par[1]['C']*c_i**2 + par[1]['D']*c_i**(5/2) + par[1]['E']*c_i**3 + par[1]['F']*c_i**4 + par[1]['G']*c_i**5
            elif (par[0][1] < c_i <= par[0][2]):
                sig[i] = par[2]['L0'] - par[2]['S']*c_i**(1/2) + par[2]['e']*c_i*np.log10(c_i) + par[2]['A']*c_i + par[2]['B']*c_i**(3/2) + par[2]['C']*c_i**2 + par[2]['D']*c_i**(5/2) + par[2]['E']*c_i**3 + par[2]['F']*c_i**4 + par[2]['G']*c_i**5
            elif (par[0][2] < c_i <= par[0][3]):
                sig[i] = par[3]['L0'] - par[3]['S']*c_i**(1/2) + par[3]['e']*c_i*np.log10(c_i) + par[3]['A']*c_i + par[3]['B']*c_i**(3/2) + par[3]['C']*c_i**2 + par[3]['D']*c_i**(5/2) + par[3]['E']*c_i**3 + par[3]['F']*c_i**4 + par[3]['G']*c_i**5
            elif (par[0][3] < c_i <= par[0][4]):
                sig[i] = par[4]['L0'] - par[4]['S']*c_i**(1/2) + par[4]['e']*c_i*np.log10(c_i) + par[4]['A']*c_i + par[4]['B']*c_i**(3/2) + par[4]['C']*c_i**2 + par[4]['D']*c_i**(5/2) + par[4]['E']*c_i**3 + par[4]['F']*c_i**4 + par[4]['G']*c_i**5
            else:
                raise ValueError(f"Concentration {m[i]} mol/kg ({c_i} mol/l) is out of bounds for Dewane conductivity model. (min: {par[0][0]}, max: {par[0][4]} mol/l)")
                
        return sig*c/10

    except TypeError:
        c_i = c
        if (par[0][0] < c_i <= par[0][1]):
            sig = par[1]['L0'] - par[1]['S']*c_i**(1/2) + par[1]['e']*c_i*np.log10(c_i) + par[1]['A']*c_i + par[1]['B']*c_i**(3/2) + par[1]['C']*c_i**2 + par[1]['D']*c_i**(5/2) + par[1]['E']*c_i**3 + par[1]['F']*c_i**4 + par[1]['G']*c_i**5
        elif (par[0][1] < c_i <= par[0][2]):
            sig = par[2]['L0'] - par[2]['S']*c_i**(1/2) + par[2]['e']*c_i*np.log10(c_i) + par[2]['A']*c_i + par[2]['B']*c_i**(3/2) + par[2]['C']*c_i**2 + par[2]['D']*c_i**(5/2) + par[2]['E']*c_i**3 + par[2]['F']*c_i**4 + par[2]['G']*c_i**5
        elif (par[0][2] < c_i <= par[0][3]):
            sig = par[3]['L0'] - par[3]['S']*c_i**(1/2) + par[3]['e']*c_i*np.log10(c_i) + par[3]['A']*c_i + par[3]['B']*c_i**(3/2) + par[3]['C']*c_i**2 + par[3]['D']*c_i**(5/2) + par[3]['E']*c_i**3 + par[3]['F']*c_i**4 + par[3]['G']*c_i**5
        elif (par[0][3] < c_i <= par[0][4]):
            sig = par[4]['L0'] - par[4]['S']*c_i**(1/2) + par[4]['e']*c_i*np.log10(c_i) + par[4]['A']*c_i + par[4]['B']*c_i**(3/2) + par[4]['C']*c_i**2 + par[4]['D']*c_i**(5/2) + par[4]['E']*c_i**3 + par[4]['F']*c_i**4 + par[4]['G']*c_i**5
        else:
            raise ValueError(f"Concentration {m} mol/kg ({c} mol/l) is out of bounds for Dewane conductivity model. (min: {par[0][0]}, max: {par[0][4]} mol/l)")
        return sig*c/10




## CONCENTRATION CONVERSION FUNCTIONS
def mass_fraction_to_molality(mass_f: np.ndarray, salt_name: str, percentage=False) -> np.ndarray:
    """
    Convert mass fraction to molality.

    Parameters
    ----------
    mass_f : np.ndarray
        Mass fraction of the solute in the solution.
    salt_name : str
        Name of the salt (e.g., "KOH", "NaOH", "HCl"), this is case insensitive.
        Must be a key in the MOLECULAR_WEIGHTS dictionary.
    percentage : bool, optional
        If True, treat `mass_f` as a percentage. Defaults to False.

    Returns
    -------
    np.ndarray
        Molality of the solution in mol/kg.
    """
    if percentage:
        mass_f = mass_f / 100
    
    # Look up the molecular weight in the global dictionary
    u_salt = MOLECULAR_WEIGHTS[salt_name.upper()] / 1000  # convert g/mol to kg/mol
    
    return mass_f / ((1-mass_f) * u_salt)

def molality_to_mass_fraction(m: np.ndarray, salt_name: str, percentage=False) -> np.ndarray:
    """
    Convert molality to mass fraction.

    Parameters
    ----------
    m : np.ndarray
        Molality of the solution in mol/kg.
    salt_name : str
        Name of the salt (e.g., "KOH", "NaOH", "HCl").
        Must be a key in the MOLECULAR_WEIGHTS dictionary.

    Returns
    -------
    np.ndarray
        Mass fraction of the solute in the solution.
    """
    u_salt = MOLECULAR_WEIGHTS[salt_name.upper()] / 1000  # convert g/mol to kg/mol
    
    if percentage:
        return 100/(1 + (1/(m* u_salt)))
    else:
        return 1/(1 + (1/(m* u_salt)))  # convert molality to mass fraction

def mol_fraction_to_molality(mol_f: np.ndarray, solvent_name: str, percentage=False) -> np.ndarray:
    """
    Convert mole fraction to molality.
    
    Parameters
    ----------
    m : np.ndarray
        Molality of the solution in mol/kg.
    solvent_name : str
        Name of the solvent (e.g., "WAT").
        Must be a key in the MOLECULAR_WEIGHTS dictionary.
    percentage : bool, optional
        If True, treat `m` as a percentage. Defaults to False.

    Returns
    ---------
    np.ndarray
        Molality of the solution in mol solute / kg solvent.
    """
    if percentage:
        mol_f = mol_f / 100  # convert percentage to fraction
    u_sol = MOLECULAR_WEIGHTS[solvent_name.upper()] / 1000  # convert g/mol to kg/mol
    return mol_f / (u_sol*(1-mol_f))

def molality_to_mol_fraction(m: np.ndarray, solvent_name: str, percentage=False) -> np.ndarray:
    """
    Convert molality to mole fraction.
    
    Parameters
    ----------
    m : np.ndarray
        Molality of the solution in mol/kg.
    solvent_name : str
        Name of the solvent (e.g., "WAT").
        Must be a key in the MOLECULAR_WEIGHTS dictionary.
    percentage : bool, optional
        If True, treat `m` as a percentage. Defaults to False.

    Returns
    -------
    np.ndarray
        Mole fraction of the solute in the solution.
    """
    u_sol = MOLECULAR_WEIGHTS[solvent_name.upper()] / 1000  # convert g/mol to kg/mol
    if percentage:
        return 100/(1 + (1/(m * u_sol)))
    else:
        return 1/(1 + (1/(m * u_sol)))  # convert molality to weight fractionreturn m / (u_sol*(1-x))


def molarity_to_molality(c: np.ndarray, T, salt_name: str, file_density: str, density_function=statepoint_Laliberte, tol=1e-6, max_iter=100) -> np.ndarray:
    """
    Convert molar concentration (molarity) to molal concentration (molality) for a salt solution.
    This function uses a numerical solver to find the molality values that correspond
    to the given molarity values, using a density model to relate the two concentration units.
    Parameters
    ----------
    c : np.ndarray
        Array of molar concentrations (mol/L) to convert to molality
    T : float
        Temperature of the solution (likely in Kelvin)
    salt_name : str
        Name of the salt in the solution
    file_density : str
        Path to the file containing density data
    density_function : callable, optional
        Function that returns density and molarity given T, m, salt_name, and file_density
        Default is statepoint_Laliberte
    tol : float, optional
        Tolerance for convergence of the solver, default is 1e-6
    max_iter : int, optional
        Maximum number of iterations for the solver, default is 100
    Returns
    -------
    np.ndarray
        Array of molal concentrations (mol/kg) corresponding to the input molar concentrations
    Notes
    -----
    The conversion uses a numerical root-finding method (scipy.optimize.fsolve) to
    determine the molality that produces the given molarity value.
    """

    
    def residual(m_guess, c_val):
        _, c_new = density_function(T, m_guess, salt_name, file_density)
        return c_new - c_val  # residual must go to zero
    
    m_result = np.zeros_like(c)
    for i, c_val in enumerate(c):
        m_sol = fsolve(residual, x0=c_val, args=(c_val,), xtol=tol, maxfev=max_iter)
        m_result[i] = m_sol[0]

    return m_result


### READING DATA FROM CSV MD RESULTS
def read_data(path: str, name: str, for_windows: bool=False) -> pd.DataFrame:
    """
    Read the data from a CSV file and return a DataFrame.
    
    Parameters
    ----------
    path : str
        Path to the CSV file.
    name : str
        Name of the CSV file.
    
    Returns
    -------
    pd.DataFrame
        DataFrame containing the data from the CSV file.
    """
    if for_windows:
        df = pd.read_csv(path + '/' + name, delimiter=';', decimal=',')
    else:
        df = pd.read_csv(path + '/' + name)
    return df

def tau_calculator(sig_exp: float, sig_MD: float, T: float, Lbox: float, N: int, hop_distance:float) -> float:
    """
    Calculate the average time between reactions (tau) by comparing experimental and MD conductivities.

    Parameters
    ----------
    sig_exp : float
        Experimental conductivity in S/m.
    sig_MD : float
        Conductivity from molecular dynamics simulations in S/m.
    T : float
        Temperature in Kelvin.
    Lbox : float
        Length of the simulation box in Angstroms.
    N : int
        Number of particles.
    hop_distance : float
        Average hop distance in meters.

    Returns
    -------
    float
        Average time between reactions (tau) in seconds.
    """
    return (hop_distance**2*const.e**2*N)/(6*const.k*T*Lbox**3*(sig_exp-sig_MD))

def diffusion_adjustment(tau:float, delta_hop: float=2.459857e-10) -> float:
    """
    Adjust the diffusion coefficient based on the average time between reactions (tau) and hop distance.

    Parameters
    ----------
    tau : float
        Average time between reactions in seconds.
    delta_hop : float, optional
        Hop distance in meter, by default 2.459857e-10.

    Returns
    -------
    float
        Adjusted diffusion coefficient in m^2/s.
    """
    return delta_hop**2/(6*tau)  # m^2/s, diffusion coefficient adjustment based on tau and hop distance




### READING MY EXPERIMENTAL DATA
def read_density(path: str, salt_name:str) -> tuple[np.ndarray, np.ndarray]:
    """
    Read density data from an Excel file for a specific specie.

    Parameters
    ----------
    path : str
        Path to the Excel file.
    salt_name : str
        Name of the sheet containing the density data.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        A tuple containing:
        - concentrations (np.ndarray): Array of concentrations.
        - densities (np.ndarray): Array of densities corresponding to the concentrations.
    """
    data = pd.read_excel(path, salt_name.upper())

    numpy = data.to_numpy()
    concentrations = numpy[:, 0]
    densities = numpy[:, 1:]
    return concentrations, densities

def read_conductivity(path: str, salt_name: str, temperatures: np.ndarray, concentrations: list[float], correction:float=1.0) -> tuple[np.ndarray, np.ndarray]:
    """
    Reads conductivity measurements from an HDF5 file for a given salt at various temperatures and concentrations.
    This function extracts electrical conductivity data from a structured HDF5 file where measurements are organized
    by salt type, temperature, and concentration. It calculates the mean conductivity for each combination
    of temperature and concentration, and applies an optional correction factor.
    Parameters
    ----------
    path : str
        Path to the HDF5 file containing conductivity measurements.
    salt_name : str
        Name of the salt (will be converted to uppercase when accessing the file).
    temperatures : np.ndarray
        Array of temperature values in Celsius.
    concentrations : list[float]
        List of concentration values in mol/kg.
    correction : float, optional
        Multiplication factor to apply to conductivity values. Default is 1.0.
    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        A tuple containing:
        - conc_real: Array of actual mean concentration values.
        - conductivity: 2D array where rows represent concentrations and columns represent temperatures,
          containing the mean electrical conductivity values in S/m.
    Notes
    -----
    The function expects a specific HDF5 structure: /{SALT_NAME}/{TEMPERATURE}C/{CONCENTRATION}/measurements
    where measurements contains datasets for 'measured_temperature_c', 'mol_per_kg', and 'electrical_conductivity_s_per_m'.
    If a dataset path is not found, a message is printed.
    """
    
    conductivity = np.zeros(shape=[len(concentrations), temperatures.shape[0]], dtype=float)
    conc_real = np.zeros(shape=[len(concentrations)], dtype=float)

    with h5.File(path, 'r') as f:
        for i, temp in enumerate(temperatures):
            for j, concentration in enumerate(concentrations):
                dataset_path = f"{salt_name.upper()}/{int(temp)}C/{concentration:.1f}/measurements"
                
                if dataset_path in f:
                    data = f[dataset_path]
                    if isinstance(data, h5.Dataset):
                        temperature_values = data['measured_temperature_c']
                        t_mean = temperature_values.mean()
                        concentration_values = data['mol_per_kg']
                        c_mean = concentration_values.mean()
                        conductivity_values = data['electrical_conductivity_s_per_m']
                        cond_mean = conductivity_values.mean()
                        
                        conductivity[j, i] = cond_mean*correction
                        conc_real[j] = c_mean
                        

                        # for i in range(len(temperature_values)):
                        #     if abs(temperature_values[i] - temp) <= 1 and abs(temperature_values[i] - t_mean) / t_mean <= 0.05:
                        #         print(f"deviating temperature {dataset_path} with temperature {temperature_values[i]}C and concentration {concentration_values[i]} mol/kg.")

                        #     if abs(concentration_values[i] - concentration) <= 0.1 and abs(concentration_values[i] - c_mean) / c_mean <= 0.05:
                        #         print(f"deviating concentration {dataset_path} with temperature {temperature_values[i]}C and concentration {concentration_values[i]} mol/kg.")

                        #     if abs(conductivity_values[i] - cond_mean) / cond_mean <= 0.05:
                        #         print(f"deviating conductivity {dataset_path} with temperature {temperature_values[i]}C and concentration {concentration_values[i]} mol/kg.")

                else:
                    print(f"Path {dataset_path} not found.")

    return conc_real, conductivity





### KOH SPECIFIC ONLY
def KOH_conductivity_Gilliam_combined(T: np.ndarray, m: np.ndarray, salt_name: str, file_density: str, density_function=statepoint_Laliberte) -> np.ndarray:
    """
    Calculate the electrical conductivity of a solution based on the Gilliam et al. model.
    Uses different models for temperatures below and above 80°C.

    Parameters
    ----------
    T : np.ndarray
        Temperature in Kelvin.
    m : np.ndarray
        Molality of the solution in mol/kg.
    salt_name : str
        Name of the salt (e.g., "KOH", "NaOH", "HCl").
        Must be a key in the MOLECULAR_WEIGHTS dictionary.
    file_density : str
        Path to the JSON file containing fit parameters of density fit curve.
    density_function : function, optional
        Function to calculate the density and molarity of the solution. 
        Defaults to `statepoint_Laliberte`.

    Returns
    -------
    np.ndarray
        Electrical conductivity of the solution in S/m.
    """
    # Temperature threshold: 80°C = 353.15K
    T_threshold = 273.15 + 80
    
    if np.isscalar(T):
        if T < T_threshold:
            # Fit params for lower temperatures
            a = -2.041
            b = -0.0028
            c = 0.005332
            d = 207.2
            e = 0.001043
            f = -3e-7
            
            # Get density from density_function

            rho, M = density_function(T, m, salt_name, file_density)
            sig = a*M + b*M**2 + c*M*T + d*M/T + e*M**3 + f*(T*M)**2  # S/cm
        else:
            # Fit params for higher temperatures
            a = 2.2204e-3
            b = -1.3077e-3
            c = 3.3647e-4
            d = -10.7021
            e = 7.0101e-6
            f = -3.2033e-9
            
            # Convert molality to weight fraction percentage
            w = molality_to_mass_fraction(m, salt_name.upper(), percentage=True)
            sig = a*w + b*w**2 + c*w*T + d*w/T + e*w**3 + f*(T*w)**2  # S/cm
    else:
        # Handle array inputs by creating output array
        sig = np.zeros_like(T, dtype=float)
        
        # Low temperature indices
        low_idx = T < T_threshold
        if np.any(low_idx):
            T_low = T[low_idx]
            m_low = m if np.isscalar(m) else m[low_idx]
            
            # Low temp parameters
            a = -2.041
            b = -0.0028
            c = 0.005332
            d = 207.2
            e = 0.001043
            f = -3e-7
            
            rho, M = density_function(T_low, m_low, u_salt=MOLECULAR_WEIGHTS[salt_name.upper()])
            sig[low_idx] = a*M + b*M**2 + c*M*T_low + d*M/T_low + e*M**3 + f*(T_low*M)**2
        
        # High temperature indices
        high_idx = ~low_idx
        if np.any(high_idx):
            T_high = T[high_idx]
            m_high = m if np.isscalar(m) else m[high_idx]
            
            # High temp parameters
            a = 2.2204e-3
            b = -1.3077e-3
            c = 3.3647e-4
            d = -10.7021
            e = 7.0101e-6
            f = -3.2033e-9
            
            w = molality_to_mass_fraction(m_high, salt_name.upper(), percentage=True)
            sig[high_idx] = a*w + b*w**2 + c*w*T_high + d*w/T_high + e*w**3 + f*(T_high*w)**2
    
    return sig*1e2  # S/m


def retrieve_property(temp: float, base_folder: str, property:str, group: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    folder = base_folder

    molality_dirs = [d for d in os.listdir(folder) if d.startswith("molality_")]

    molality = []
    result = []
    result_unc = []
    
    for molality_dir in molality_dirs:
            file_path = os.path.join(folder, molality_dir, f"T_{int(temp)}", "postprocessed.csv")
            if os.path.exists(file_path):
                df = pd.read_csv(file_path)

                molality_key = f'Molality {group}/[mol/kg]'
                if property in df.columns:
                    molality.append(df[molality_key].iloc[0])
                    result.append(df[property].iloc[0])
                    result_unc.append(df[property].iloc[1])

    molality = np.array(molality, dtype=float)
    result = np.array(result, dtype=float)
    result_unc = np.array(result_unc, dtype=float)

    return molality, result, result_unc


def biassed_random_walk(octp: octp.PP_OCTP, exp_data_file: str, debug: bool = False):
    molality_oh = octp.results.get('Molality OH/[mol/kg]')[0]  # molality in mol/kg, no uncertainty
    try:
        molality_scn = octp.results.get('Molality SCN/[mol/kg]')[0]  # molality in mol/kg, no uncertainty
    except (KeyError, TypeError):
        molality_scn = 0.0
    
    if molality_scn <= 0.0:
        # get experimental conductivity from single component data
        df_exp = pd.read_excel(exp_data_file, sheet_name='Conductivity_Single_Component')
        exp_molality_oh = df_exp.iloc[6:15, 30]  # Column AE (index 30), rows 8-16 (indices 7-15)
        exp_conductivity = df_exp.iloc[6:15, 32]  # Column AG (index 32), rows 8-16 (indices 7-15)
        exp_conductiity_unc = df_exp.iloc[6:15, 33]  # Column AH (index 33), rows 8-16 (indices 7-15)
        
        # Find closest molality match
        mol_oh_val = float(molality_oh)

        exp_molality_oh = pd.to_numeric(exp_molality_oh, errors='coerce')

        if mol_oh_val < 1.25:
            mask = exp_molality_oh.round(1) == round(mol_oh_val, 1)
        else:
            mask = exp_molality_oh.round(0) == float(round(mol_oh_val))


        if not mask.any():
            if debug:
                print(
                    f"No experimental data found for the given molalities."
                    f"m(OH⁻) = {float(molality_oh):.3g} mol/kg, "
                    f"m(SCN⁻) = {float(molality_scn):.3g} mol/kg"
                )
            return

        idx = exp_molality_oh[mask].index[0]
        sig_exp = unc.ufloat(exp_conductivity.loc[idx], exp_conductiity_unc.loc[idx])
        
        exp_oh_match = float(exp_molality_oh.loc[idx])

        # Completed path
        if debug:
            print(
                f"Matched experimental conductivity: "
                f"m(OH⁻) = {float(molality_oh):.3g} mol/kg, experimetnal: {float(exp_oh_match):.3g} mol/kg, "
                f"m(SCN⁻) = {float(molality_scn):.3g} mol/kg "
                f"σ_exp = {sig_exp:.4g} S/m"
            )
        
    else:
        # get experimental conductivity from binary component data
        df_exp = pd.read_excel(exp_data_file, sheet_name='Conductivity_Mixed_Component')
        exp_molality_oh = pd.to_numeric(df_exp.iloc[5:42, 39], errors='coerce')   # AN6:AN42
        exp_molality_scn = pd.to_numeric(df_exp.iloc[5:42, 41], errors='coerce')  # AP6:AP42
        exp_conductivity = pd.to_numeric(df_exp.iloc[5:42, 43], errors='coerce')  # AR6:AR42
        exp_conductiity_unc = pd.to_numeric(df_exp.iloc[5:42, 44], errors='coerce')  # AS6:AS42

        mol_oh_val = float(molality_oh)
        mol_scn_val = float(molality_scn)

        if mol_oh_val < 1.25:
            target_oh = round(mol_oh_val, 1)
            mask_oh = exp_molality_oh.round(1) == target_oh
        else:
            target_oh = int(round(mol_oh_val))
            mask_oh = exp_molality_oh.round(0) == target_oh

        if mol_scn_val < 1.25:
            target_scn = round(mol_scn_val, 1)
            mask_scn = exp_molality_scn.round(1) == target_scn
        else:
            target_scn = int(round(mol_scn_val))
            mask_scn = exp_molality_scn.round(0) == target_scn

        mask = mask_oh & mask_scn

        if not mask.any():
            if debug:
                print(
                    f"No experimental data found for the given molalities."
                    f"m(OH⁻) = {float(molality_oh):.3g} mol/kg, "
                    f"m(SCN⁻) = {float(molality_scn):.3g} mol/kg"
                )
            return

        idx = exp_molality_oh[mask].index[0]
        sig_exp = unc.ufloat(exp_conductivity.loc[idx], exp_conductiity_unc.loc[idx])
    
    
        # Completed path
        exp_oh_match = float(exp_molality_oh.loc[idx])
        exp_scn_match = float(exp_molality_scn.loc[idx])

        if debug:
            print(
                f"Matched experimental conductivity: "
                f"m(OH⁻)_sim = {float(molality_oh):.3g} mol/kg, m(OH⁻)_exp = {exp_oh_match:.3g} mol/kg, "
                f"m(SCN⁻)_sim = {float(molality_scn):.3g} mol/kg, m(SCN⁻)_exp = {exp_scn_match:.3g} mol/kg, "
                f"σ_exp = {sig_exp} S/m"
            )
    
    
    chemical_species = octp.groups

    # Determine the hopping species based on chemical species
    if "OH" in chemical_species:
        hopping_species = "OH"
    elif "H3O" in chemical_species:
        hopping_species = "H3O"
    else:
        raise ValueError("No hopping species (OH or H3O) found in chemical species")
    

    hopping_idx = chemical_species.index(hopping_species)
    N_hop = octp.N_per_group[hopping_idx]
    hopping_charge = ION_CHARGES.get(hopping_species.upper(), 0)
    
    # Get q and n from dictionaries based on salt
    q = Q_BACK.get(hopping_species)
    n = REACTION_SITES.get(hopping_species)
    
    # get general properties required from the OCTP class dataframe 
    V = octp.results['Volume/[m^3]'][0]
    V_err = octp.results['Volume/[m^3]'][1]
    V = unc.ufloat(V, V_err)

    T = octp.results['Temperature/[K]'][0]
    T_err = octp.results['Temperature/[K]'][1]
    T = unc.ufloat(T, T_err)
    
    sig_cmd = octp.results['E conduct Ons/[S/m]'][0]
    sig_cmd_err = octp.results['E conduct Ons/[S/m]'][1]
    sig_cmd = unc.ufloat(sig_cmd, sig_cmd_err)
    
    cor = 'YH_cor '
    diff = octp.results[f'Self diffusivity {cor}{hopping_species}/[m^2/s]'][0]
    diff_err = octp.results[f'Self diffusivity {cor}{hopping_species}/[m^2/s]'][1]
    diff = unc.ufloat(diff, diff_err)
    
    ons = octp.results[f'Onsager {hopping_species}{hopping_species}/[m^2/s]'][0]
    ons_err = octp.results[f'Onsager {hopping_species}{hopping_species}/[m^2/s]'][1]
    ons = unc.ufloat(ons, ons_err)
    
    ons_BRW = const.k*T*V*(sig_exp - sig_cmd)/(octp.N_tot*const.e**2*hopping_charge**2)
    diff_BRW = const.k*T*V*(sig_exp - sig_cmd)/(N_hop*const.e**2*hopping_charge**2)
    
    bias = ((n-n*q)/(n+n*q-2))
    random_walk = (DELTA_HOP**2/6)
    ion_lifetime_BRW = bias*random_walk*((N_hop*const.e**2*hopping_charge**2)/(const.k*T*V*(sig_exp - sig_cmd)))
    
    # store lifetimes
    words = "lifetime " + hopping_species + "/[s]"
    octp.results[words] = [ion_lifetime_BRW.n, ion_lifetime_BRW.s, len(octp.f_runs)]
    
    # store onsager coefficients
    words = "Ons BRW " + hopping_species + "/[m^2/s]"
    octp.results[words] = [ons_BRW.n, ons_BRW.s, len(octp.f_runs)]
    
    words = "Ons CBRW " + hopping_species + "/[m^2/s]"
    ons = ons + ons_BRW
    octp.results[words] = [ons.n, ons.s, len(octp.f_runs)]
    
    # store diffusion coefficients
    words = "Diff BRW " + hopping_species + "/[m^2/s]"
    octp.results[words] = [diff_BRW.n, diff_BRW.s, len(octp.f_runs)]
    
    words = "Diff CBRW " + cor + hopping_species + "/[m^2/s]"
    diff = diff + diff_BRW
    octp.results[words] = [diff.n, diff.s, len(octp.f_runs)]
    
    
