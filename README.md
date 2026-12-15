# octp-pp

Post-processing toolkit for **OCTP** (Order-n Transport Properties) output files from [LAMMPS](https://www.lammps.org/) molecular dynamics simulations.

The computationally intensive work — file parsing, MSD fitting, and all physical-property models — is compiled to native code via a [PyO3](https://pyo3.rs/)/[maturin](https://www.maturin.rs/) Rust extension. Interactive visualisations use [Plotly](https://plotly.com/python/).

## Features

- **Rust core** — parsing, diffusivity fitting, Laliberte density/viscosity, Dewane and Gilliam conductivity models, and concentration conversions all run natively; the Brent–Dekker molarity→molality inversion is ~570× faster than an equivalent `scipy.fsolve` loop
- **Automatic run averaging** — pass a list of parallel-run folders; means and standard deviations are computed automatically
- **Biased Random Walk (BRW) correction** — built-in correction for proton-hopping contributions (OH⁻ / H₃O⁺) matched against experimental conductivity
- **Configurable constants** — ion charges, molecular weights, hop distance, etc. live in a JSONL file and can be overridden at runtime without touching code

## Installation

```bash
pip install octp-pp
```

### From source

```bash
git clone https://github.com/JelleLagerweij/octp-pp
cd octp-pp
pip install maturin
maturin develop            # debug build  (fast compile, slower runtime)
maturin develop --release  # release build (slow compile, fast runtime)
```

> `maturin build` (and `pip install .`) always use the release profile.
> `maturin develop` defaults to debug — ideal during active development.

## Quick start

```python
import octp_pp as octp
import octp_pp.helpers as hf
import si_units as si

# Five parallel NVT runs stored under data/run_1 … data/run_5
mixture = octp.PP_OCTP(
    "data",
    [f"run_{i}" for i in range(1, 6)],
    groups=["wat", "Na", "OH", "SCN"],
    dt=2*si.FEMTO*si.SECOND,   # timestep
    plotting=True,  # interactive Plotly figures
)

# Configure non-default file names (if needed)
mixture.filenames(Diff_Onsag="diffonsag.dat", Diff_self="diffself.dat")
mixture.changefit(Minc=7, Mmax=45, er_max=0.05)

# State properties
mixture.density()
molar_mass_water = hf.MOLECULAR_WEIGHTS["WAT"]*si.GRAM/si.MOL
mixture.molality("OH",  "wat", molar_mass_water)
mixture.molality("SCN", "wat", molar_mass_water)

# 1. Structure: RDFs of the MD engine -> first-shell radius (the length scale)
mixture.coord_number(pairs=["wat-wat", "Na-wat", "OH-wat", "SCN-wat"])  # LAMMPS compute rdf order
mixture.bond_angles(smoothing_width=5*si.DEGREES)  # angular smoothing

# 2. Time scale, without a fit: the time after which the MSD per molecule of every group
#    stays above the squared length scale is the characteristic time (one per run).
t_char = mixture.characteristic_time(solvent="wat")   # or length_scale=3*si.ANGSTROM for all groups

# 3. Viscosity, then the self-diffusivities: the Yeh-Hummer correction uses the viscosity.
#    Every MSD fit starts at min_time (normally t_char; override it with, e.g., 20*si.PICO*si.SECOND).
mixture.viscosity(min_time=t_char)
mixture.self_diffusivity(min_time=t_char, YH_correction=True)

# 4. The other transport properties
mixture.onsager_coeff(min_time=t_char)

# Conductivity: from the OCTP dipole MSD file (electricalconductivity.dat) ...
mixture.electrical_conductivity(min_time=t_char)
# ... or from the Onsager coefficients / self-diffusivities
mixture.electrical_conductivity_from_onsager(ion_names=["Na", "OH", "SCN"], ion_charges=[1, -1, -1], method="nernst-einstein")
mixture.electrical_conductivity_from_onsager(ion_names=["Na", "OH", "SCN"], ion_charges=[1, -1, -1], method="direct")

# BRW correction (requires experimental Excel file)
octp.biassed_random_walk(mixture, "Experiments_total.xlsx")

mixture.store()   # writes postprocessed.csv next to the data folder (names, a unit row, the values)
table = octp.read_results("data/postprocessed.csv")   # table.attrs["units"]: the unit of every column
```

## OCTP 2.0 output files (LAMMPS `ordern/*` fixes and GROMACS)

OCTP 2.0 output files carry a machine-readable header (`#OCTP_VERSION:`, `#ENGINE:`, `#PROPERTY:`,
`#UNITS:`, `#TIME_UNIT:`, `#MSD_UNIT:`, `#MEAN_VOLUME_NM3:`, `#SPECIES_MOLECULES:`,
`#MSD_DIVIDED_BY:`, `#MEAN_PRESSURE_BAR:`, `#ELEC_CHARGES:`, then `#WARNING:`/`#NOTE:` lines).
`PP_OCTP` detects this automatically:

- **Normalisation** — diffusion and Onsager MSDs that are already divided by the number of
  molecules (`#MSD_DIVIDED_BY: N_i` / `N_total`) are not divided again.
- **Molecule counts** — `N_i` (and `N_tot`) come from `#SPECIES_MOLECULES` (molecules per
  species) instead of the atom count of the group in the LAMMPS log; used by
  `cond_NE`, `cond_Ons` and `biassed_random_walk` as well.
- **Units** — the unit system is read from `#UNITS:` (falling back to `#LAMMPS_UNITS:` / GROMACS notes).
- **Volume** — taken from `#MEAN_VOLUME_NM3:` when no `volume.dat` is present.

Thermo data (temperature, pressure, energies, density) comes from the simulation code's
own output, one file per phase (`thermo_prop_npt/nvt/nve`): LAMMPS `fix ave/time` files
(default `<ensemble>_prod.dat`, columns `c_T`, `c_P`, `v_TotEn`, `v_PotEn`) or, for GROMACS
output, `gmx energy` files (default `<ensemble>_prod.xvg`, terms Temperature, Pressure,
Total Energy, Potential, Density; also available under the LAMMPS-style names). For
example, after the GROMACS production run:

```bash
printf "Temperature\nPressure\nPotential\nTotal-Energy\nConserved-En.\nVolume\nDensity\n\n" \
    | gmx energy -f nvt_prod.edr -o nvt_prod.xvg
```
**OCTP 1.x output is not supported by this version.** Every OCTP 2.0 file starts with
`#OCTP_VERSION: 2.0.0`; files without it (and without an OCTP 2.0 unit header) raise an
`OCTPFormatError` explaining that OCTP 1.x LAMMPS output needs octp-pp 0.2.7
(`pip install "octp-pp==0.2.7"`). Output of a newer OCTP major version asks to update
octp-pp. `octp_pp.read_octp_header(path)` returns the parsed header and
`octp_pp.octp_version(header)` the format version.

## Unit systems

All LAMMPS `units` styles (`lj`, `real`, `metal`, `si`, `cgs`, `electron`, `micro`,
`nano`) and `gromacs` (nm, ps, kJ/mol, bar, e) are supported. They are defined in the
Rust core (`src/units.rs`) with the typed SI quantities of the
[`quantity`](https://crates.io/crates/quantity) crate (the units library of FeOs):
every conversion factor (diffusivity, viscosity, thermal and electrical conductivity,
volume, pressure, energy) is derived from the base units of the style, with the
dimensional analysis checked at compile time.

```python
mixture = octp.PP_OCTP("data", runs, groups=["wat", "met"], dt=1*si.FEMTO*si.SECOND, units="metal")
octp.unit_system("real")["viscosity"]   # 1.01325e-10 Pa*s per atm*fs
```

The simulation unit system is chosen in this order: the OCTP 2.0 file headers, the
`units` argument, the simulation log (the `units` command echoed in `log.lammps`, or a
GROMACS `md.log`; see `filenames(log=...)`), and finally `real` with a warning. The thermo, volume and
RDF files state no unit system and are read in this one. A `units` argument that contradicts the headers
gives a warning, and runs with different unit systems in one analysis raise a `TypeError`.

### Inputs with a unit

Inputs with a dimension are [si-units](https://pypi.org/project/si-units/) quantities, as in
FeOs: the value and its unit in one object, so that a number is never read in the wrong unit.

```python
import si_units as si

t_char = mixture.characteristic_time(length_scale=3*si.ANGSTROM)   # or {"wat": 3*si.ANGSTROM, ...}
t_char / (si.PICO*si.SECOND)                                       # one value per run, in ps
mixture.viscosity(min_time=t_char)                                 # the fit starts at t_char
mixture.viscosity(min_time=20*si.PICO*si.SECOND)                   # override: one value for all runs
```

A plain number raises a `TypeError` (`Missing units!`), and so does a quantity of another
dimension (`Wrong units!`).
`characteristic_time` returns a time quantity with one value per run, and every MSD fit
(`viscosity`, `thermal_conductivity`, `soret`, `self_diffusivity`, `onsager_coeff`,
`electrical_conductivity`) takes the start of its fit window as the required argument
`min_time`. The result table stays in SI floats (see below). All inputs with a dimension:

| Input | Quantity | Example |
|---|---|---|
| `PP_OCTP(dt)` | timestep (needed for the time axis of LAMMPS thermo files only) | `2*si.FEMTO*si.SECOND` |
| `check_successful(minimum_duration)` | time | `15*si.NANO*si.SECOND` |
| `filter_time` of the thermo plots | time | `0.5*si.PICO*si.SECOND` |
| `characteristic_time(length_scale)` | length | `3*si.ANGSTROM` |
| `min_time` of every MSD fit | time | `t_char` |
| `min_displacement` of `self_diffusivity` and `onsager_coeff` | length | `2*si.ANGSTROM` |
| `molality(..., molecular_weight_solvent)` | molar mass | `18.015*si.GRAM/si.MOL` |
| `bond_angles(start, stop, smoothing_width)` | angle | `5*si.DEGREES` |

`min_displacement=d` removes the MSD points below `d**2`, with the MSD of one particle as plotted
(6x the value in the OCTP file). Charge numbers of ions are plain numbers. The low-level
`diff_calculator` and the functions of `octp_pp.helpers` work on plain arrays and numbers in the
units given in their documentation.

### Output units

Results are computed in SI. `output_units` (default `"si"`) selects the unit system of
`store()` and `results_in()`; e.g. `mixture.store(output_units="metal")` writes
`Viscosity all` in `bar*ps`, `Self diffusivity wat` in `Angstrom^2/ps`, ...
`store()` writes the names of the results in the first row and their units in the second
(`unit`, with `-` for dimensionless results); `octp.read_results(path)` reads such a table
(CSV or Excel), and older tables with the unit in the column title, into a DataFrame indexed
by `Mean`, `std` and `# success`, with the units in `table.attrs["units"]`.

### LAMMPS lj units

Without more information an `lj` simulation stays in reduced units: inputs are plain numbers
(in sigma and tau, e.g. `length_scale=1.0`, `min_time=t_char`), results are reduced numbers
labelled in lj units, and every conversion to SI (a quantity as input, `output_units="si"`)
raises an error. With the SI value of sigma, epsilon and the particle mass the reduced units
become physical units ([LAMMPS units](https://docs.lammps.org/units.html): time
`tau = sigma sqrt(m/epsilon)`, temperature `epsilon/k_B`, pressure `epsilon/sigma^3`, charge
`sqrt(4 pi epsilon_0 sigma epsilon)`), and the simulation is treated like any other:

```python
argon = {"sigma": 3.405*si.ANGSTROM, "epsilon": 119.8*si.KELVIN, "mass": 39.948*si.GRAM/si.MOL}
mixture = octp.PP_OCTP("data", runs, groups=["ar"], units="lj", lj_scales=argon)
octp.lj_unit_system(**argon)["time_s"]   # tau = 2.156e-12 s
```

`epsilon` may be an energy per particle, per mole or a temperature (`epsilon/k_B`), `mass` the
mass of a particle or the molar mass. `results_in("lj")` converts the SI results back to lj units.

## Physical-property helpers (`octp_pp.helpers`)

All functions are vectorised and delegate to the Rust core.

| Function | Model | Output |
|---|---|---|
| `statepoint_Laliberte(T, m, salt, fits)` | Laliberte (2004) | density (kg/m³), molarity (mol/L) |
| `viscosity_Laliberte(T, m, salt, fits)` | Laliberte (2007) | dynamic viscosity (Pa·s) |
| `dewane_conductivity(T, m, salt, ...)` | Dewane and Hammer | conductivity (S/m) |
| `KOH_conductivity_Gilliam_combined(T, m, salt, fits)` | Gilliam | conductivity (S/m) |
| `molarity_to_molality(c, T, salt, fits)` | Brent–Dekker root finder | molality (mol/kg) |
| `molality_to_mass_fraction(m, salt)` | exact | mass fraction |
| `mass_fraction_to_molality(w, salt)` | exact | molality (mol/kg) |
| `molality_to_mol_fraction(m, solvent)` | exact | mole fraction |
| `mol_fraction_to_molality(x, solvent)` | exact | molality (mol/kg) |
| `tau_calculator(sig_exp, sig_MD, T, L, N, δ)` | Lagerweij | lifetime τ (s) |
| `diffusion_adjustment(tau)` | Lagerweij | D_hop (m²/s) |

Fit parameters are stored in a user-provided JSON file (see `test/fits_laliberte.json` for the expected structure).

### Global constants

Loaded from `octp_pp/constants.jsonl` at import time. Override at runtime without editing any file:

```python
# Add a custom salt for this session
hf.load_constants(updates={"MOLECULAR_WEIGHTS": {"MYMAT": 123.45}})

# Inspect what is loaded
print(hf.MOLECULAR_WEIGHTS)
print(hf.DELTA_HOP)
```

## API reference

### `PP_OCTP` class

| Method | Description |
|---|---|
| `filenames(**kwargs)` | Set LAMMPS output file names |
| `changefit(margin, Minc, Mmax, er_max)` | Tune MSD log-log fitting |
| `check_successful(minimum_duration)` | Drop runs shorter than `minimum_duration` (a time) |
| `mandatory_properties()` | Volume, box size, temperature, particle counts |
| `pressure(plotting, filter_time)` | Pressure (Pa) with time-based filtering |
| `density()` | Density (kg/m³) from NPT run |
| `molarity(group)` | Molarity (mol/L) |
| `molality(group, solvent, MW_solvent)` | Molality (mol/kg), with the molar mass of the solvent |
| `characteristic_time(length_scale, solvent, plotting)` | Characteristic time of every run from the self-diffusion MSDs (no fit); returns it as a time quantity, the `min_time` of the fits |
| `viscosity(min_time, msd_type, plotting)` | Shear + bulk viscosity (Pa·s) |
| `thermal_conductivity(min_time, plotting)` | Thermal conductivity (W/m/K) |
| `self_diffusivity(min_time, YH_correction, ...)` | Self-diffusion coefficients (m²/s); the Yeh-Hummer correction uses the viscosity of `viscosity()`, which must run first |
| `onsager_coeff(min_time, ...)` | Onsager cross-coefficients (m²/s) |
| `coord_number(pairs, atoms, solvent, ...)` | First RDF peak, first-shell radius and coordination number from LAMMPS `compute rdf` or `gmx rdf` output |
| `bond_angles(start, stop, smoothing_width)` | Bond-angle distribution with angular smoothing |
| `read_thermoprop(property, ensemble, plotting, filter_time)` | Read thermo properties (LAMMPS fix ave/time or GROMACS .xvg) with time-based filtering |
| `pressure / tot_energy / pot_energy(ensemble="nvt", ...)` | Mean pressure / total / potential energy of the NPT, NVT or NVE phase (e.g. NVE energy conservation) |
| `electrical_conductivity(min_time, plotting, print_per_run)` | Electrical conductivity (S/m) from the OCTP dipole MSD file (`electricalconductivity.dat`) |
| `electrical_conductivity_from_onsager(ion_names, ion_charges, method)` | Electrical conductivity (S/m) from Onsager coefficients ("direct") or self-diffusivities (Nernst-Einstein) |
| `store(location, name, for_excel, output_units)` | Save the results to CSV / Excel: names, a unit row, then Mean, std and # success |

All optional methods call `mandatory_properties()` automatically if it has not yet been run.

### Time-based Filtering

Several methods support `filter_time` parameter for exponential weighted moving average filtering of time-series data. The filter window is a time quantity and is automatically converted to the appropriate number of data points based on the actual time spacing in the data:

```python
# Apply a 0.5 ps moving average filter to pressure data
mixture.pressure(filter_time=0.5*si.PICO*si.SECOND)

# Filter thermodynamic property data
mixture.read_thermoprop('v_TotEn', 'nvt', filter_time=5*si.PICO*si.SECOND)

# Filter energy data
mixture.tot_energy(filter_time=1*si.PICO*si.SECOND)
mixture.pot_energy(filter_time=1*si.PICO*si.SECOND)
```

Filtering is applied only to plotted data, not to the computed averages stored in `results`.

### RDFs and coordination numbers

OCTP 2 computes no RDF of its own. `coord_number` reads the RDF output of the MD engine:

- **LAMMPS**: `rdf_lammps.dat`, written by `compute rdf` and `fix ave/time ... c_rdf[*] mode vector`.
  The file names no pairs, so pass them in the order of the `compute rdf` command. With `ave running`
  the last block (the average over the run) is used. The coordination number is the one of LAMMPS.

  ```
  compute rdf all rdf 200 1 1 3 1 4 1     # Ow-Ow Na-Ow Cl-Ow
  fix rdfout all ave/time 500 100 50000 c_rdf[*] file rdf_lammps.dat mode vector ave running
  ```
  ```python
  mixture.coord_number(pairs=["wat-wat", "na-wat", "cl-wat"])
  ```
- **GROMACS**: `rdf_gmx_*.xvg`, written by `gmx rdf -ref ... -sel ...`. The pairs are named from the
  reference (`@ subtitle`) and the selections (legends). Map atom names to groups (a name equal to a
  group needs no entry). The coordination number is 4π ρ_B ∫ g(r) r² dr with ρ_B = N_B / V, so the
  selected atom must occur once per molecule.

  ```bash
  gmx rdf -f nvt_prod.xtc -s nvt_prod.tpr -ref 'name NA' -sel 'name OW' 'name CL' -o rdf_gmx_NA.xvg
  ```
  ```python
  mixture.coord_number(atoms={"OW": "SOL"})   # pairs NA-SOL, NA-CL
  ```

Other names or glob patterns: `mixture.filenames(rdf="my_rdf_*.xvg")`. A pair `A-B` is the distribution
of B around A. Per pair, `results` holds `RDF peak location A-B/[m]`, `RDF peak height A-B`,
`Coord Number location A-B/[m]` (the first minimum after the first peak: the first-shell radius) and
`Coord Number value A-B` (B within the first shell of an A), as mean and std over the runs;
`rdf_df` holds the mean and std of g(r) and of the coordination number. `solvent="wat"` keeps only the
pairs with the solvent, the RDFs that show the characteristic lengths.

The search for the first shell ignores noise. It runs on g(r) smoothed over `smoothing` (default
`0.1*si.ANGSTROM`), and a maximum is the first peak only once g(r) drops `min_drop` (default 0.1) below
it, a minimum only once g(r) rises `min_drop` above it. The peak can be lower than 1, as for ions of
equal charge. A pair without such a peak and minimum gives NaN. Check dilute pairs (ion-ion) by eye:
with few samples the noise can exceed `min_drop`.

`characteristic_time(solvent="wat")` takes the first-shell radius of every group around the solvent
(`Coord Number location <group>-wat/[m]`) as its characteristic length; pass `length_scale=...` to
set it by hand, e.g. `3*si.ANGSTROM` from the RDFs by eye.

`interpolate_spline=n` (n > 1) interpolates g(r) with an Akima spline on a grid n times finer
before the search.

### Module-level functions

| Function | Description |
|---|---|
| `read_results(path)` | Read a table of `store()` (CSV or Excel); the units in `table.attrs["units"]` |
| `unit_system(name)` / `lj_unit_system(sigma, epsilon, mass)` | SI conversion factors of a unit system |
| `biassed_random_walk(mixture, exp_file)` | BRW correction; writes back to `mixture.results` |
| `read(datafile, export)` | Read OCTP MSD file → DataFrame |
| `local_maximum_finder(data, start, n)` | First local maximum in g(r) |


## License

MIT
