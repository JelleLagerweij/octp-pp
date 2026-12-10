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

# Five parallel NVT runs stored under data/run_1 … data/run_5
mixture = octp.PP_OCTP(
    "data",
    [f"run_{i}" for i in range(1, 6)],
    groups=["wat", "Na", "OH", "SCN"],
    dt=2,           # timestep in fs
    plotting=True,  # interactive Plotly figures
)

# Configure non-default file names (if needed)
mixture.filenames(Diff_Onsag="diffonsag.dat", Diff_self="diffself.dat")
mixture.changefit(Minc=7, Mmax=45, er_max=0.05)

# State properties
mixture.density()
mixture.molality("OH",  "wat", hf.MOLECULAR_WEIGHTS["WAT"])
mixture.molality("SCN", "wat", hf.MOLECULAR_WEIGHTS["WAT"])

# 1. Structure: RDFs of the MD engine -> first-shell radius (the length scale)
mixture.coord_number(pairs=["wat-wat", "Na-wat", "OH-wat", "SCN-wat"])  # LAMMPS compute rdf order
mixture.bond_angles(smoothing_width=5.0)  # Angular smoothing in degrees

# 2. Self-diffusivity first: the time after which every MSD stays above the squared
#    first-shell radius is the characteristic time; no fit starts before it.
#    With YH_correction it also fits the viscosity (3.) for the Yeh-Hummer correction.
mixture.self_diffusivity(solvent="wat", YH_correction=True)

# 4. The other transport properties (fits after the characteristic time)
mixture.onsager_coeff()

# Conductivity: from the OCTP dipole MSD file (electricalconductivity.dat) ...
mixture.electrical_conductivity()
# ... or from the Onsager coefficients / self-diffusivities
mixture.electrical_conductivity_from_onsager(ion_names=["Na", "OH", "SCN"], ion_charges=[1, -1, -1], method="nernst-einstein")
mixture.electrical_conductivity_from_onsager(ion_names=["Na", "OH", "SCN"], ion_charges=[1, -1, -1], method="direct")

# BRW correction (requires experimental Excel file)
octp.biassed_random_walk(mixture, "Experiments_total.xlsx")

mixture.store()   # writes postprocessed.csv next to the data folder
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
mixture = octp.PP_OCTP("data", runs, groups=["wat", "met"], dt=1, units="metal")
octp.unit_system("real")["viscosity"]   # 1.01325e-10 Pa*s per atm*fs
```

The simulation unit system is chosen in this order: the OCTP 2.0 file headers, the
`units` argument, the simulation log (the `units` command echoed in `log.lammps`, or a
GROMACS `md.log`; see `filenames(log=...)`), and finally `real` with a warning.

Results are computed in SI. `output_units` (default `"si"`) selects the unit system of
`store()` and `results_in()`; e.g. `mixture.store(output_units="metal")` writes
`Viscosity shear/[bar*ps]`, `Self diffusivity wat/[Angstrom^2/ps]`, ... For `lj`
simulations the results stay in reduced units (and are labelled as such).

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
| `check_successful(T_min)` | Drop runs shorter than T_min ns |
| `mandatory_properties()` | Volume, box size, temperature, particle counts |
| `pressure(plotting, filter_time)` | Pressure (Pa) with time-based filtering |
| `density()` | Density (kg/m³) from NPT run |
| `molarity(group)` | Molarity (mol/L) |
| `molality(group, solvent, MW_solvent)` | Molality (mol/kg) |
| `viscosity(plotting)` | Shear + bulk viscosity (Pa·s) |
| `thermal_conductivity(plotting)` | Thermal conductivity (W/m/K) |
| `self_diffusivity(YH_correction, ...)` | Self-diffusion coefficients (m²/s) |
| `onsager_coeff(box_size_check, ...)` | Onsager cross-coefficients (m²/s) |
| `coord_number(pairs, atoms, interpolate_spline, ...)` | First RDF peak, first-shell radius and coordination number from LAMMPS `compute rdf` or `gmx rdf` output |
| `bond_angles(start, stop, smoothing_width)` | Bond-angle distribution with angular smoothing |
| `read_thermoprop(property, ensemble, plotting, filter_time)` | Read thermo properties (LAMMPS fix ave/time or GROMACS .xvg) with time-based filtering |
| `pressure / tot_energy / pot_energy(ensemble="nvt", ...)` | Mean pressure / total / potential energy of the NPT, NVT or NVE phase (e.g. NVE energy conservation) |
| `electrical_conductivity(plotting, print_per_run)` | Electrical conductivity (S/m) from the OCTP dipole MSD file (`electricalconductivity.dat`) |
| `electrical_conductivity_from_onsager(ion_names, ion_charges, method)` | Electrical conductivity (S/m) from Onsager coefficients ("direct") or self-diffusivities (Nernst-Einstein) |
| `store(location, name, for_excel)` | Save `results` DataFrame to CSV / Excel |

All optional methods call `mandatory_properties()` automatically if it has not yet been run.

### Time-based Filtering

Several methods support `filter_time` parameter for exponential weighted moving average filtering of time-series data. The filter window is specified in **femtoseconds (fs)** and is automatically converted to the appropriate number of data points based on the actual time spacing in the data:

```python
# Apply 500 fs moving average filter to pressure data
mixture.pressure(filter_time=500)

# Filter thermodynamic property data
mixture.read_thermoprop('v_TotEn', 'nvt', filter_time=5000)

# Filter energy data
mixture.tot_energy(filter_time=1000)
mixture.pot_energy(filter_time=1000)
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
`rdf_df` holds the mean and std of g(r) and of the coordination number. The first peak must rise
above `peak_min` (default g = 1), so noise before the first shell is not taken for it; a pair
without one gives NaN. Check dilute pairs (ion-ion) by eye.

`self_diffusivity(solvent="wat")` takes the first-shell radius of every group around the solvent
(`Coord Number location <group>-wat/[m]`) as its characteristic length; pass `length_scale=...` to
set it by hand.

`interpolate_spline=n` (n > 1) interpolates g(r) with an Akima spline on a grid n times finer
before the search (scale `neighbor_count` with it).

### Module-level functions

| Function | Description |
|---|---|
| `biassed_random_walk(mixture, exp_file)` | BRW correction; writes back to `mixture.results` |
| `read(datafile, export)` | Read OCTP MSD file → DataFrame |
| `local_maximum_finder(data, start, n)` | First local maximum in g(r) |


## License

MIT
