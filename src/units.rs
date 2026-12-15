//! Unit systems of the MD engines supported by OCTP.
//!
//! LAMMPS `units` styles (lj, real, metal, si, cgs, electron, micro, nano) and GROMACS
//! (nm, ps, kJ/mol, bar, e) are defined by the SI value of their base units, using the
//! typed quantities of the [`quantity`] crate (as in FeOs). All conversion factors
//! used for post-processing are *derived* from these base units, so the dimensional
//! analysis is checked at compile time (e.g. `length^2/time` must be a `Diffusivity`).
//!
//! Base units follow the LAMMPS `units` documentation.

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use quantity::{
    MassDensity,
    AMU, ANGSTROM, BAR, CALORIE, COULOMB, Charge, Diffusivity, Energy, GRAM, JOULE, KB,
    KELVIN, KILO, KILOGRAM, Length, MICRO, MOL, Mass, METER, NANO, NAV, PASCAL, PICO,
    Pressure, QE, SECOND, SIEMENS, Temperature, ThermalConductivity, Time, Viscosity, VOLT,
    WATT, ATM, CENTI, EPSILON0, FEMTO,
};
use std::f64::consts::PI;

/// SI value of one Bohr radius (CODATA 2018).
const BOHR_M: f64 = 5.291_772_109_03e-11;
/// SI value of one Hartree (CODATA 2018).
const HARTREE_J: f64 = 4.359_744_722_207_1e-18;
/// SI value of one statcoulomb (= 0.1 C / c).
const STATCOULOMB_C: f64 = 3.335_640_951_981_52e-10;
/// SI value of one atto (prefix).
const ATTO: f64 = 1e-18;

/// Base units of one MD unit system (typed SI values of one native unit).
pub struct UnitSystem {
    pub name: &'static str,
    /// LAMMPS `lj`: dimensionless reduced units, no SI conversion possible.
    pub reduced: bool,
    pub time: Time,
    pub length: Length,
    pub mass: Mass,
    pub energy: Energy,
    pub temperature: Temperature,
    pub pressure: Pressure,
    pub charge: Charge,
    pub labels: [&'static str; 6], // time, length, mass, energy, pressure, charge
}

/// Energy of one "per mole" unit (e.g. kcal/mol) for a single particle.
fn per_mole(energy_per_mol: Energy) -> Energy {
    energy_per_mol / MOL / NAV
}

impl UnitSystem {
    /// Look up a unit system by name (LAMMPS `units` style or `gromacs`).
    pub fn from_name(name: &str) -> Option<Self> {
        let style = name.trim().to_ascii_lowercase();
        let s = match style.as_str() {
            "lj" => UnitSystem {
                name: "lj",
                reduced: true,
                time: SECOND,
                length: METER,
                mass: KILOGRAM,
                energy: JOULE,
                temperature: KELVIN,
                pressure: PASCAL,
                charge: COULOMB,
                labels: ["tau", "sigma", "m", "epsilon", "epsilon/sigma^3", "q"],
            },
            "real" => UnitSystem {
                name: "real",
                reduced: false,
                time: FEMTO * SECOND,
                length: ANGSTROM,
                mass: GRAM / MOL / NAV,
                energy: per_mole(KILO * CALORIE),
                temperature: KELVIN,
                pressure: ATM,
                charge: QE,
                labels: ["fs", "Angstrom", "g/mol", "kcal/mol", "atm", "e"],
            },
            "metal" => UnitSystem {
                name: "metal",
                reduced: false,
                time: PICO * SECOND,
                length: ANGSTROM,
                mass: GRAM / MOL / NAV,
                energy: QE * VOLT,
                temperature: KELVIN,
                pressure: BAR,
                charge: QE,
                labels: ["ps", "Angstrom", "g/mol", "eV", "bar", "e"],
            },
            "si" => UnitSystem {
                name: "si",
                reduced: false,
                time: SECOND,
                length: METER,
                mass: KILOGRAM,
                energy: JOULE,
                temperature: KELVIN,
                pressure: PASCAL,
                charge: COULOMB,
                labels: ["s", "m", "kg", "J", "Pa", "C"],
            },
            "cgs" => {
                let (m, l, t) = (GRAM, CENTI * METER, SECOND);
                UnitSystem {
                    name: "cgs",
                    reduced: false,
                    time: t,
                    length: l,
                    mass: m,
                    energy: m * l * l / (t * t), // erg
                    temperature: KELVIN,
                    pressure: m / (l * t * t), // dyne/cm^2
                    charge: STATCOULOMB_C * COULOMB,
                    labels: ["s", "cm", "g", "erg", "dyne/cm^2", "statC"],
                }
            }
            "electron" => UnitSystem {
                name: "electron",
                reduced: false,
                time: FEMTO * SECOND,
                length: BOHR_M * METER,
                mass: AMU,
                energy: HARTREE_J * JOULE,
                temperature: KELVIN,
                pressure: PASCAL,
                charge: QE,
                labels: ["fs", "Bohr", "amu", "Hartree", "Pa", "e"],
            },
            "micro" => {
                let (m, l, t) = (PICO * GRAM, MICRO * METER, MICRO * SECOND);
                UnitSystem {
                    name: "micro",
                    reduced: false,
                    time: t,
                    length: l,
                    mass: m,
                    energy: m * l * l / (t * t),
                    temperature: KELVIN,
                    pressure: m / (l * t * t),
                    charge: PICO * COULOMB,
                    labels: ["us", "um", "pg", "pg*um^2/us^2", "pg/(um*us^2)", "pC"],
                }
            }
            "nano" => {
                let (m, l, t) = (ATTO * GRAM, NANO * METER, NANO * SECOND);
                UnitSystem {
                    name: "nano",
                    reduced: false,
                    time: t,
                    length: l,
                    mass: m,
                    energy: m * l * l / (t * t),
                    temperature: KELVIN,
                    pressure: m / (l * t * t),
                    charge: QE,
                    labels: ["ns", "nm", "ag", "ag*nm^2/ns^2", "ag/(nm*ns^2)", "e"],
                }
            }
            "gromacs" => UnitSystem {
                name: "gromacs",
                reduced: false,
                time: PICO * SECOND,
                length: NANO * METER,
                mass: AMU,
                energy: per_mole(KILO * JOULE),
                temperature: KELVIN,
                pressure: BAR,
                charge: QE,
                labels: ["ps", "nm", "u", "kJ/mol", "bar", "e"],
            },
            _ => return None,
        };
        Some(s)
    }

    /// LAMMPS `lj` units with the SI value of sigma, epsilon and the mass of a particle.
    ///
    /// The reduced units become physical units (https://docs.lammps.org/units.html, with
    /// m, sigma, epsilon and k_B set to 1): length sigma, energy epsilon, mass m, time
    /// tau = sigma sqrt(m/epsilon), temperature epsilon/k_B, pressure epsilon/sigma^3 and
    /// charge sqrt(4 pi epsilon_0 sigma epsilon).
    pub fn lj_scaled(sigma: Length, epsilon: Energy, mass: Mass) -> Self {
        let time: Time = sigma * (mass / epsilon).sqrt();
        let charge: Charge = (4.0 * PI * EPSILON0 * sigma * epsilon).sqrt();
        UnitSystem {
            name: "lj",
            reduced: false,
            time,
            length: sigma,
            mass,
            energy: epsilon,
            temperature: epsilon / KB,
            pressure: epsilon / (sigma * sigma * sigma),
            charge,
            labels: ["tau", "sigma", "m", "epsilon", "epsilon/sigma^3", "q"],
        }
    }

    /// m^2/s per native length^2/time (self-diffusivity, Onsager Lambda_ij).
    pub fn diffusivity(&self) -> f64 {
        if self.reduced {
            return 1.0;
        }
        let d: Diffusivity = self.length * self.length / self.time;
        d.convert_into(METER * METER / SECOND)
    }

    /// Pa*s per native pressure*time (viscosity from the OCTP LAMMPS MSD slope / T).
    pub fn viscosity(&self) -> f64 {
        if self.reduced {
            return 1.0;
        }
        let v: Viscosity = self.pressure * self.time;
        v.convert_into(PASCAL * SECOND)
    }

    /// W/(m K) per native energy/(length*time*temperature) (OCTP LAMMPS L_qq/T^2).
    pub fn thermal_conductivity(&self) -> f64 {
        if self.reduced {
            return 1.0;
        }
        let k: ThermalConductivity = self.energy / (self.length * self.time * self.temperature);
        k.convert_into(WATT / (METER * KELVIN))
    }

    /// F with sigma [S/m] = F * slope / (V * T), slope of the dipole MSD in native
    /// (charge*length)^2/time, V in native length^3 and T in native temperature.
    pub fn electrical_conductivity(&self) -> f64 {
        if self.reduced {
            return 1.0;
        }
        let f = self.charge * self.charge * self.length * self.length
            / (self.time * self.length * self.length * self.length * KB * self.temperature);
        f.convert_into(SIEMENS / METER)
    }

    /// S/m per native charge^2/(energy*time*length) (electrical conductivity unit).
    pub fn conductivity_unit(&self) -> f64 {
        let f = self.charge * self.charge / (self.energy * self.time * self.length);
        f.convert_into(SIEMENS / METER)
    }

    /// kg/m^3 per native mass/length^3.
    pub fn mass_density(&self) -> f64 {
        let rho: MassDensity = self.mass / (self.length * self.length * self.length);
        rho.convert_into(KILOGRAM / (METER * METER * METER))
    }

    /// m^3 per native length^3.
    pub fn volume(&self) -> f64 {
        (self.length * self.length * self.length).convert_into(METER * METER * METER)
    }

    /// kJ/mol per native energy.
    pub fn energy_kj_per_mol(&self) -> f64 {
        if self.reduced {
            return 1.0;
        }
        (self.energy * NAV).convert_into(KILO * JOULE / MOL)
    }
}

/// Detect the unit system from a simulation log file.
///
/// LAMMPS echoes the input script into its log (`units real`, ...); the last `units`
/// command before the first `run` wins (it cannot change afterwards). A GROMACS
/// `md.log` (or captured mdrun output) identifies itself as GROMACS, which always uses
/// nm/ps/kJ/mol. Returns `None` if the file gives no clue.
#[pyfunction]
pub fn read_unit_style(log_path: &str) -> PyResult<Option<String>> {
    let content = std::fs::read_to_string(log_path)
        .map_err(|e| pyo3::exceptions::PyIOError::new_err(format!("{log_path}: {e}")))?;
    let mut style: Option<String> = None;
    for (i, raw) in content.lines().enumerate() {
        let line = raw.split('#').next().unwrap_or("").trim();
        let mut words = line.split_whitespace();
        match (words.next(), words.next()) {
            (Some("units"), Some(s)) if UnitSystem::from_name(s).is_some() && s != "gromacs" => {
                style = Some(s.to_ascii_lowercase());
            }
            (Some("run"), _) if style.is_some() => break,
            _ => {}
        }
        if i < 200 && style.is_none() && raw.contains("GROMACS") && raw.contains("mdrun") {
            return Ok(Some("gromacs".to_string()));
        }
    }
    Ok(style)
}

/// Return the SI conversion factors of a LAMMPS `units` style or `gromacs`.
///
/// Keys: `time_s`, `length_m`, `mass_kg`, `energy_j`, `temperature_k`, `pressure_pa`,
/// `charge_c`, `volume_m3`, `energy_kj_per_mol`, `diffusivity`, `viscosity`,
/// `thermal_conductivity`, `electrical_conductivity`, `reduced`, `name` and the
/// `*_label` unit names.
#[pyfunction]
pub fn unit_system(py: Python, name: &str) -> PyResult<Py<PyDict>> {
    let u = UnitSystem::from_name(name).ok_or_else(|| {
        PyValueError::new_err(format!(
            "Unknown unit system '{name}'; expected one of lj, real, metal, si, cgs, \
             electron, micro, nano, gromacs"
        ))
    })?;
    unit_dict(py, &u)
}

/// Return the SI conversion factors of LAMMPS `lj` units for a given sigma, epsilon and
/// particle mass (si-units quantities: a length, an energy per particle and a mass per
/// particle), with the keys of :func:`unit_system`.
#[pyfunction]
pub fn lj_unit_system(py: Python, sigma: Length, epsilon: Energy, mass: Mass) -> PyResult<Py<PyDict>> {
    let positive = [
        sigma.convert_into(METER),
        epsilon.convert_into(JOULE),
        mass.convert_into(KILOGRAM),
    ];
    if positive.iter().any(|x| !(x.is_finite() && *x > 0.0)) {
        return Err(PyValueError::new_err(
            "lj units need a positive, finite sigma, epsilon and mass",
        ));
    }
    unit_dict(py, &UnitSystem::lj_scaled(sigma, epsilon, mass))
}

fn unit_dict(py: Python, u: &UnitSystem) -> PyResult<Py<PyDict>> {
    let d = PyDict::new(py);
    d.set_item("name", u.name)?;
    d.set_item("reduced", u.reduced)?;
    d.set_item("time_s", u.time.convert_into(SECOND))?;
    d.set_item("length_m", u.length.convert_into(METER))?;
    d.set_item("mass_kg", u.mass.convert_into(KILOGRAM))?;
    d.set_item("energy_j", u.energy.convert_into(JOULE))?;
    d.set_item("temperature_k", u.temperature.convert_into(KELVIN))?;
    d.set_item("pressure_pa", u.pressure.convert_into(PASCAL))?;
    d.set_item("charge_c", u.charge.convert_into(COULOMB))?;
    d.set_item("volume_m3", u.volume())?;
    d.set_item("energy_kj_per_mol", u.energy_kj_per_mol())?;
    d.set_item("diffusivity", u.diffusivity())?;
    d.set_item("viscosity", u.viscosity())?;
    d.set_item("thermal_conductivity", u.thermal_conductivity())?;
    d.set_item("electrical_conductivity", u.electrical_conductivity())?;
    d.set_item("conductivity_unit", u.conductivity_unit())?;
    d.set_item("mass_density", u.mass_density())?;
    let keys = ["time", "length", "mass", "energy", "pressure", "charge"];
    for (k, label) in keys.iter().zip(u.labels.iter()) {
        d.set_item(format!("{k}_label"), *label)?;
    }
    Ok(d.unbind())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(a: f64, b: f64, rel: f64) -> bool {
        ((a - b) / b).abs() < rel
    }

    #[test]
    fn real_units_match_octp_1x_factors() {
        let u = UnitSystem::from_name("real").unwrap();
        assert!(close(u.diffusivity(), 1e-5, 1e-12)); // Angstrom^2/fs
        assert!(close(u.viscosity(), 1.01325e-10, 1e-12)); // atm*fs
        assert!(close(u.thermal_conductivity(), 6.9477e4, 1e-4)); // kcal/mol/(A fs K)
        assert!(close(u.volume(), 1e-30, 1e-12));
        assert!(close(u.energy_kj_per_mol(), 4.184, 1e-12));
        // OCTP LAMMPS header factor 18592487.78 refers to V in nm^3 (1 nm^3 = 1000 A^3)
        assert!(close(u.electrical_conductivity() / 1000.0, 18_592_487.78, 1e-8));
    }

    #[test]
    fn gromacs_and_metal_units() {
        let g = UnitSystem::from_name("gromacs").unwrap();
        assert!(close(g.diffusivity(), 1e-6, 1e-12)); // nm^2/ps
        assert!(close(g.electrical_conductivity(), 1_859_248.778, 1e-8)); // OCTP GROMACS
        assert!(close(g.energy_kj_per_mol(), 1.0, 1e-12));
        let m = UnitSystem::from_name("metal").unwrap();
        assert!(close(m.diffusivity(), 1e-8, 1e-12)); // Angstrom^2/ps
        assert!(close(m.viscosity(), 1e-7, 1e-12)); // bar*ps
        assert!(close(m.energy_kj_per_mol(), 96.485_332_12, 1e-8)); // eV
    }

    #[test]
    fn conductivity_and_density_units() {
        let r = UnitSystem::from_name("real").unwrap();
        // e^2/(kcal/mol * fs * Angstrom) in S/m
        let expected = 1.602176634e-19_f64.powi(2) / (4184.0 / 6.02214076e23 * 1e-15 * 1e-10);
        assert!(close(r.conductivity_unit(), expected, 1e-12));
        // g/mol per Angstrom^3 = 1.66054 g/cm^3 = 1660.54 kg/m^3
        assert!(close(r.mass_density(), 1660.539_066_6, 1e-8));
    }

    #[test]
    fn derived_mechanical_units() {
        let c = UnitSystem::from_name("cgs").unwrap();
        assert!(close(c.energy.convert_into(JOULE), 1e-7, 1e-12)); // erg
        assert!(close(c.pressure.convert_into(PASCAL), 0.1, 1e-12)); // dyne/cm^2
        let mi = UnitSystem::from_name("micro").unwrap();
        assert!(close(mi.pressure.convert_into(PASCAL), 1e3, 1e-12));
        let na = UnitSystem::from_name("nano").unwrap();
        assert!(close(na.energy.convert_into(JOULE), 1e-21, 1e-12));
        assert!(close(na.pressure.convert_into(PASCAL), 1e6, 1e-12));
        assert!(UnitSystem::from_name("lj").unwrap().reduced);
        assert!(UnitSystem::from_name("atom").is_none());
    }

    #[test]
    fn lj_units_of_argon() {
        // sigma = 3.405 A, epsilon/k_B = 119.8 K, m = 39.948 u
        let u = UnitSystem::lj_scaled(3.405 * ANGSTROM, 119.8 * KELVIN * KB, 39.948 * AMU);
        assert!(!u.reduced);
        assert!(close(u.time.convert_into(SECOND), 2.1563e-12, 1e-4)); // sigma sqrt(m/epsilon)
        assert!(close(u.temperature.convert_into(KELVIN), 119.8, 1e-12));
        assert!(close(u.pressure.convert_into(PASCAL), 4.1899e7, 1e-4)); // epsilon/sigma^3
        // q* = q / sqrt(4 pi epsilon_0 sigma epsilon)
        let q = (4.0 * PI * 8.8541878188e-12 * 3.405e-10 * 119.8 * 1.380649e-23_f64).sqrt();
        assert!(close(u.charge.convert_into(COULOMB), q, 1e-10));
        assert!(close(u.diffusivity(), 3.405e-10_f64.powi(2) / 2.1563e-12, 1e-4));
    }
}
