use ndarray::{Array1, Zip};
use pyo3::prelude::*;
use pyo3::types::PyDict;
use std::fs;

// ─── helpers ────────────────────────────────────────────────────────────────

/// Ordinary-least-squares slope and intercept for (x, y) pairs.
fn linreg(x: &[f64], y: &[f64]) -> (f64, f64) {
    let n = x.len() as f64;
    let sx: f64 = x.iter().sum();
    let sy: f64 = y.iter().sum();
    let sxy: f64 = x.iter().zip(y.iter()).map(|(xi, yi)| xi * yi).sum();
    let sxx: f64 = x.iter().map(|xi| xi * xi).sum();
    let denom = n * sxx - sx * sx;
    if denom == 0.0 {
        return (f64::NAN, f64::NAN);
    }
    let slope = (n * sxy - sx * sy) / denom;
    let intercept = (sy - slope * sx) / n;
    (slope, intercept)
}

/// Strip '#', replace tabs with spaces, and trim leading whitespace.
fn clean_line(line: &str) -> String {
    line.replace('#', "").replace('\t', " ").trim_start().to_string()
}

// ─── file parsers ────────────────────────────────────────────────────────────

/// Parse OCTP MSD output files (viscosity.dat, diffself.dat, diffonsag.dat,
/// thermconductivity.dat, rdf.dat).
///
/// Locates the header by finding the last line whose lstrip() starts with
/// "#Time" (same heuristic as the original Python `read()` function).
/// For rdf.dat the first line already IS the header so the default row=0
/// is kept when no "#Time" line is present.
///
/// Returns a Python dict mapping column name → list[float].
#[pyfunction]
fn parse_octp_file(py: Python, path: &str) -> PyResult<Py<PyDict>> {
    let content = fs::read_to_string(path)
        .map_err(|e| PyErr::new::<pyo3::exceptions::PyIOError, _>(format!("{path}: {e}")))?;

    let raw: Vec<&str> = content.lines().collect();

    let mut header_row = 0usize;
    for (i, &line) in raw.iter().enumerate() {
        if line.trim_start().starts_with("#Time") {
            header_row = i;
        }
    }

    let cleaned: Vec<String> = raw.iter().map(|&l| clean_line(l)).collect();
    let headers: Vec<String> = cleaned[header_row]
        .split_whitespace()
        .map(str::to_string)
        .collect();

    if headers.is_empty() {
        return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
            format!("No header found in {path}"),
        ));
    }

    let ncols = headers.len();
    let mut columns: Vec<Vec<f64>> = vec![Vec::new(); ncols];

    for line in &cleaned[header_row + 1..] {
        let parts: Vec<&str> = line.split_whitespace().collect();
        if parts.len() < ncols {
            continue;
        }
        let mut vals = vec![0f64; ncols];
        let mut ok = true;
        for (j, part) in parts[..ncols].iter().enumerate() {
            match part.parse::<f64>() {
                Ok(v) => vals[j] = v,
                Err(_) => {
                    ok = false;
                    break;
                }
            }
        }
        if ok {
            for (j, v) in vals.into_iter().enumerate() {
                columns[j].push(v);
            }
        }
    }

    let dict = PyDict::new(py);
    for (header, col) in headers.iter().zip(columns.iter()) {
        dict.set_item(header, col.clone())?;
    }
    Ok(dict.into())
}

/// Parse a thermodynamic properties file (e.g. nvt_prod.dat).
///
/// Line 0 is a title comment and is skipped.
/// Line 1 has the column names after stripping the leading '#'.
/// Lines 2 onwards are data.
///
/// Returns a Python dict mapping column name → list[float].
#[pyfunction]
fn parse_thermoprop(py: Python, path: &str) -> PyResult<Py<PyDict>> {
    let content = fs::read_to_string(path)
        .map_err(|e| PyErr::new::<pyo3::exceptions::PyIOError, _>(format!("{path}: {e}")))?;

    let mut lines = content.lines();
    lines.next(); // skip title line

    let header_raw = lines.next().ok_or_else(|| {
        PyErr::new::<pyo3::exceptions::PyValueError, _>(format!("{path}: file too short"))
    })?;
    let header_cleaned = clean_line(header_raw);
    let headers: Vec<String> = header_cleaned
        .split_whitespace()
        .map(str::to_string)
        .collect();

    let ncols = headers.len();
    let mut columns: Vec<Vec<f64>> = vec![Vec::new(); ncols];

    for line in lines {
        let parts: Vec<&str> = line.split_whitespace().collect();
        if parts.len() < ncols {
            continue;
        }
        let mut vals = vec![0f64; ncols];
        let mut ok = true;
        for (j, part) in parts[..ncols].iter().enumerate() {
            match part.parse::<f64>() {
                Ok(v) => vals[j] = v,
                Err(_) => {
                    ok = false;
                    break;
                }
            }
        }
        if ok {
            for (j, v) in vals.into_iter().enumerate() {
                columns[j].push(v);
            }
        }
    }

    let dict = PyDict::new(py);
    for (header, col) in headers.iter().zip(columns.iter()) {
        dict.set_item(header, col.clone())?;
    }
    Ok(dict.into())
}

/// Parse volume.dat or density.dat.
///
/// Format: 2 header lines, then rows with [timestep, value].
/// Returns the value (column 1) from the first data row.
#[pyfunction]
fn parse_volume_density(path: &str) -> PyResult<f64> {
    let content = fs::read_to_string(path)
        .map_err(|e| PyErr::new::<pyo3::exceptions::PyIOError, _>(format!("{path}: {e}")))?;

    let mut lines = content.lines();
    lines.next();
    lines.next();

    for line in lines {
        let parts: Vec<&str> = line.split_whitespace().collect();
        if parts.len() >= 2 {
            if let Ok(v) = parts[1].parse::<f64>() {
                return Ok(v);
            }
        }
    }

    Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
        format!("No numeric data found in {path}"),
    ))
}

/// Parse a bond-angle histogram file (e.g. npt_prod_angle.dat).
///
/// Line layout:
///   0  title comment             → skip
///   1  stats comment             → skip
///   2  column-name comment       → use as header (strip '#')
///   3  per-timestep stats line   → skip
///   4+ data rows
///
/// Returns a Python dict mapping column name → list[float].
/// Column names include "Coord" and "Count/Total".
#[pyfunction]
fn parse_bond_angle(py: Python, path: &str) -> PyResult<Py<PyDict>> {
    let content = fs::read_to_string(path)
        .map_err(|e| PyErr::new::<pyo3::exceptions::PyIOError, _>(format!("{path}: {e}")))?;

    let raw: Vec<&str> = content.lines().collect();
    if raw.len() < 5 {
        return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
            format!("{path}: file too short"),
        ));
    }

    let header_line = clean_line(raw[2]);
    let headers: Vec<String> = header_line
        .split_whitespace()
        .map(str::to_string)
        .collect();

    let ncols = headers.len();
    let mut columns: Vec<Vec<f64>> = vec![Vec::new(); ncols];

    for &line in &raw[4..] {
        let parts: Vec<&str> = line.split_whitespace().collect();
        if parts.len() < ncols {
            continue;
        }
        let mut vals = vec![0f64; ncols];
        let mut ok = true;
        for (j, part) in parts[..ncols].iter().enumerate() {
            match part.parse::<f64>() {
                Ok(v) => vals[j] = v,
                Err(_) => {
                    ok = false;
                    break;
                }
            }
        }
        if ok {
            for (j, v) in vals.into_iter().enumerate() {
                columns[j].push(v);
            }
        }
    }

    let dict = PyDict::new(py);
    for (header, col) in headers.iter().zip(columns.iter()) {
        dict.set_item(header, col.clone())?;
    }
    Ok(dict.into())
}

/// Read the number of atoms assigned to a LAMMPS group from a log file.
///
/// Searches for the first line containing "group <name>" and reads the first
/// integer on the immediately following line (which LAMMPS writes as
/// "<N> atoms in group <name>").
#[pyfunction]
fn read_group_count(log_path: &str, group_name: &str) -> PyResult<u64> {
    let content = fs::read_to_string(log_path)
        .map_err(|e| PyErr::new::<pyo3::exceptions::PyIOError, _>(format!("{log_path}: {e}")))?;

    let search = format!("group {group_name}");
    let lines: Vec<&str> = content.lines().collect();

    for (i, &line) in lines.iter().enumerate() {
        if line.contains(&search) {
            if let Some(&next) = lines.get(i + 1) {
                if let Some(word) = next.split_whitespace().next() {
                    if let Ok(n) = word.parse::<u64>() {
                        return Ok(n);
                    }
                }
            }
        }
    }

    Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(format!(
        "Group '{group_name}' count not found in '{log_path}'"
    )))
}

// ─── numerical routines ──────────────────────────────────────────────────────

/// Find the index of the first local maximum in `data` starting from
/// `search_start`, where "local" means strictly greater than the `n_maxi`
/// neighbours on each side.  Returns `n_maxi + search_start` if no maximum
/// is found (same fallback as the original Python implementation).
#[pyfunction]
fn local_maximum_finder(data: Vec<f64>, search_start: usize, n_maxi: usize) -> usize {
    let fallback = n_maxi + search_start;
    let len = data.len();

    if len < 2 * n_maxi + 1 {
        return fallback;
    }

    let lo = n_maxi + search_start;
    let hi = len.saturating_sub(n_maxi);

    for idx in lo..hi {
        let v = data[idx];
        if (1..=n_maxi).all(|k| v > data[idx - k] && v > data[idx + k]) {
            return idx;
        }
    }
    fallback
}

/// Compute nanmean, nanstd (population), and the count of finite values.
#[pyfunction]
fn repacking_results(d_array: Vec<f64>) -> (f64, f64, usize) {
    let valid: Vec<f64> = d_array.into_iter().filter(|x| x.is_finite()).collect();
    let n = valid.len();
    if n == 0 {
        return (f64::NAN, f64::NAN, 0);
    }
    let mean = valid.iter().sum::<f64>() / n as f64;
    let var = valid.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / n as f64;
    (mean, var.sqrt(), n)
}

/// Fit MSD vs time data to extract a transport coefficient.
///
/// Searches all start/length windows (i, j) within the margin-trimmed
/// region whose log-log slope is within `er_max` of 1.  Among qualifying
/// windows, picks the one whose slope is closest to 1, then performs a
/// final linear regression on the raw (non-log) data to extract the slope D.
///
/// Returns `(D, t_fit, fit)`.  On failure returns `(NaN, [t[0]], [msd[0]])`.
///
/// This is a direct translation of the original `diff_calculator` method.
#[pyfunction]
fn diff_calculator(
    t: Vec<f64>,
    msd_in: Vec<f64>,
    margin: f64,
    minc: usize,
    mmax: usize,
    er_max: f64,
) -> (f64, Vec<f64>, Vec<f64>) {
    let n = t.len();
    if n == 0 || msd_in.len() != n {
        return (f64::NAN, Vec::new(), Vec::new());
    }

    let t_log: Vec<f64> = t.iter().map(|x| x.log10()).collect();
    let msd_log: Vec<f64> = msd_in.iter().map(|x| x.abs().log10()).collect();

    let i_min = (margin * n as f64) as usize;
    let i_max = ((1.0 - margin) * n as f64) as usize;

    let outer_end = i_max.saturating_sub(minc);

    let mut ibest: Option<usize> = None;
    let mut jbest: Option<usize> = None;
    let mut mbest = 0.0f64;

    for i in i_min..outer_end {
        // original: skip if t[i] == t[i+1]
        if i + 1 < n && (t[i] - t[i + 1]).abs() < f64::EPSILON * t[i].abs().max(1.0) {
            continue;
        }

        // j_upper = int((1-margin)*n) - Minc - i
        let j_upper = i_max.saturating_sub(minc).saturating_sub(i);
        let j_end = mmax.min(j_upper);

        for j in minc..j_end {
            if i + j > n {
                break;
            }
            let (slope, _) = linreg(&t_log[i..i + j], &msd_log[i..i + j]);
            if slope.is_nan() || slope.is_infinite() {
                continue;
            }
            if slope > 1.0 - er_max && slope < 1.0 + er_max {
                if ibest.is_none() || (slope - 1.0).abs() < (mbest - 1.0).abs() {
                    mbest = slope;
                    ibest = Some(i);
                    jbest = Some(j);
                }
            }
        }
    }

    match (ibest, jbest) {
        (Some(i), Some(j)) => {
            let t_fit = t[i..i + j].to_vec();
            let msd_fit = msd_in[i..i + j].to_vec();
            let (d, b) = linreg(&t_fit, &msd_fit);
            let fit: Vec<f64> = t_fit.iter().map(|&ti| d * ti + b).collect();
            (d, t_fit, fit)
        }
        _ => (f64::NAN, vec![t[0]], vec![msd_in[0]]),
    }
}

// ─── physical constants ───────────────────────────────────────────────────────

const E_CHARGE: f64 = 1.602176634e-19;
const K_BOLTZMANN: f64 = 1.380649e-23;

// ─── Brent–Dekker root finder ─────────────────────────────────────────────────

/// Scalar Brent–Dekker root-finding algorithm (same convergence guarantee
/// as scipy's `brentq`).
///
/// Finds `x ∈ [a, b]` such that `f(x) ≈ 0`.  `f(a)` and `f(b)` must have
/// opposite signs.  Returns `None` when the bracket condition is not met.
fn brent_root<F>(f: F, mut a: f64, mut b: f64, tol: f64, max_iter: usize) -> Option<f64>
where
    F: Fn(f64) -> f64,
{
    let mut fa = f(a);
    let mut fb = f(b);
    if fa * fb > 0.0 {
        return None; // not bracketed
    }
    // Keep |f(a)| ≥ |f(b)|  (b is always the better end-point)
    if fa.abs() < fb.abs() {
        std::mem::swap(&mut a, &mut b);
        std::mem::swap(&mut fa, &mut fb);
    }
    let mut c = a;
    let mut fc = fa;
    let mut mflag = true;
    let mut d = 0.0_f64;
    let mut s;

    for _ in 0..max_iter {
        if fb.abs() <= tol || (b - a).abs() <= tol {
            return Some(b);
        }
        if fa != fc && fb != fc {
            // Inverse quadratic interpolation
            s = a * fb * fc / ((fa - fb) * (fa - fc))
              + b * fa * fc / ((fb - fa) * (fb - fc))
              + c * fa * fb / ((fc - fa) * (fc - fb));
        } else {
            s = b - fb * (b - a) / (fb - fa); // secant step
        }
        let mid = (3.0 * a + b) / 4.0;
        let cond1 = !((mid < s && s < b) || (b < s && s < mid));
        let cond2 =  mflag && (s - b).abs() >= (b - c).abs() * 0.5;
        let cond3 = !mflag && (s - b).abs() >= (c - d).abs() * 0.5;
        let cond4 =  mflag && (b - c).abs() < tol;
        let cond5 = !mflag && (c - d).abs() < tol;
        if cond1 || cond2 || cond3 || cond4 || cond5 {
            s = (a + b) * 0.5; // fall back to bisection
            mflag = true;
        } else {
            mflag = false;
        }
        let fs = f(s);
        d = c;
        c = b;
        fc = fb;
        if fa * fs < 0.0 {
            b = s;
            fb = fs;
        } else {
            a = s;
            fa = fs;
        }
        if fa.abs() < fb.abs() {
            std::mem::swap(&mut a, &mut b);
            std::mem::swap(&mut fa, &mut fb);
        }
    }
    Some(b) // best estimate after max_iter
}

// ─── internal scalar helpers ──────────────────────────────────────────────────

/// Kell (1975) water density in kg/m³ as a function of temperature in °C.
#[inline]
fn kell_water_density(tc: f64) -> f64 {
    (((((-2.8054253e-10 * tc + 1.0556302e-7) * tc - 4.6170461e-5) * tc
        - 7.9870401e-3)
        * tc
        + 16.945176)
        * tc
        + 999.83952)
        / (1.0 + 0.01687985 * tc)
}

/// Salt mass fraction from molality (mol/kg water) and MW (g/mol).
#[inline]
fn ww_from_molality(m: f64, u_salt: f64) -> f64 {
    (m * u_salt) / (m * u_salt + 1000.0)
}

/// Laliberte (2007) solution density (kg/m³) for a single (tc [°C], ww) point.
#[inline]
fn laliberte_rho_scalar(tc: f64, ww: f64, c0: f64, c1: f64, c2: f64, c3: f64, c4: f64) -> f64 {
    let rho_wat = kell_water_density(tc);
    let appvol =
        (ww + c2 + c3 * tc) / ((c0 * ww + c1) * (1e-6 * (tc + c4).powi(2)).exp());
    1.0 / (ww * appvol + (1.0 - ww) / rho_wat)
}

/// Dewane molar-conductivity polynomial Λ(c).
/// Coefficients order: [L0, S, e, A, B, C, D, E, F, G].
#[inline]
fn dewane_poly(p: &[f64], c: f64) -> f64 {
    p[0] - p[1] * c.sqrt()
        + p[2] * c * c.log10()
        + p[3] * c
        + p[4] * c.powf(1.5)
        + p[5] * c * c
        + p[6] * c.powf(2.5)
        + p[7] * c * c * c
        + p[8] * c * c * c * c
        + p[9] * c * c * c * c * c
}

// ─── Laliberte (2007) density / viscosity ────────────────────────────────────

/// Density (kg/m³) and molarity (mol/L) of a salt solution via Laliberte (2007).
///
/// Arrays `t_k` and `m_mol_kg` must have the same length.
/// `c0`–`c4` are the Laliberte density fit parameters.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn laliberte_density(
    t_k: Vec<f64>,
    m_mol_kg: Vec<f64>,
    u_salt: f64,
    c0: f64,
    c1: f64,
    c2: f64,
    c3: f64,
    c4: f64,
) -> PyResult<(Vec<f64>, Vec<f64>)> {
    if t_k.len() != m_mol_kg.len() {
        return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
            "T and m must have the same length",
        ));
    }
    let t = Array1::from(t_k);
    let m = Array1::from(m_mol_kg);
    let n = t.len();
    let mut rho = Array1::<f64>::zeros(n);
    let mut molarity = Array1::<f64>::zeros(n);

    Zip::from(&mut rho)
        .and(&mut molarity)
        .and(&t)
        .and(&m)
        .for_each(|r, mol, &ti, &mi| {
            let tc = ti - 273.15;
            let ww = ww_from_molality(mi, u_salt);
            *r = laliberte_rho_scalar(tc, ww, c0, c1, c2, c3, c4);
            *mol = ww * *r / u_salt; // mol/L: (g_salt/g_soln)*(g_soln/L)/(g_salt/mol)
        });

    Ok((rho.into_raw_vec_and_offset().0, molarity.into_raw_vec_and_offset().0))
}

/// Dynamic viscosity (Pa·s) of a salt solution via Laliberte (2007).
///
/// `v1`–`v6` are the Laliberte viscosity fit parameters.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn laliberte_viscosity(
    t_k: Vec<f64>,
    m_mol_kg: Vec<f64>,
    u_salt: f64,
    v1: f64,
    v2: f64,
    v3: f64,
    v4: f64,
    v5: f64,
    v6: f64,
) -> PyResult<Vec<f64>> {
    if t_k.len() != m_mol_kg.len() {
        return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
            "T and m must have the same length",
        ));
    }
    let t = Array1::from(t_k);
    let m = Array1::from(m_mol_kg);
    let n = t.len();
    let mut result = Array1::<f64>::zeros(n);

    Zip::from(&mut result)
        .and(&t)
        .and(&m)
        .for_each(|r, &ti, &mi| {
            let tc = ti - 273.15;
            let ww = ww_from_molality(mi, u_salt);
            let visc_wat = (tc + 245.9996) / ((0.055943 * tc + 5.284245) * tc + 137.3664);
            let visc_sol =
                ((v1 * ww.powf(v2) + v3) / (tc * v4 + 1.0)).exp() / (v5 * ww.powf(v6) + 1.0);
            *r = visc_sol.powf(ww) * visc_wat.powf(1.0 - ww) * 1e-3; // Pa·s
        });

    Ok(result.into_raw_vec_and_offset().0)
}


// ─── Dewane conductivity ──────────────────────────────────────────────────────

/// Evaluate the Dewane segmented molar-conductivity polynomial and return
/// electrical conductivity in S/m.
///
/// # Arguments
/// * `c`      – molarity values in mol/L (same length as the desired output)
/// * `limits` – 5 concentration limits defining 4 contiguous segments
/// * `coeffs` – 40 polynomial coefficients, row-major:
///              4 segments × 10 coefficients each [L0, S, e, A, B, C, D, E, F, G]
///
/// # Returns
/// σ = Λ(c) × c / 10  in S/m.
#[pyfunction]
fn dewane_eval(c: Vec<f64>, limits: Vec<f64>, coeffs: Vec<f64>) -> PyResult<Vec<f64>> {
    if limits.len() != 5 {
        return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
            "limits must have exactly 5 values (defining 4 segments)",
        ));
    }
    if coeffs.len() != 40 {
        return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
            "coeffs must have exactly 40 values (4 segments × 10 coefficients)",
        ));
    }
    let c_arr = Array1::from(c);
    let n = c_arr.len();
    let mut result = Array1::<f64>::zeros(n);

    for (s, &ci) in result.iter_mut().zip(c_arr.iter()) {
        let mut found = false;
        for seg in 0..4usize {
            if limits[seg] < ci && ci <= limits[seg + 1] {
                let p = &coeffs[seg * 10..(seg + 1) * 10];
                *s = dewane_poly(p, ci) * ci / 10.0;
                found = true;
                break;
            }
        }
        if !found {
            return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(format!(
                "concentration {ci:.4e} mol/L is outside Dewane bounds \
                 [{:.4e}, {:.4e}]",
                limits[0], limits[4]
            )));
        }
    }

    Ok(result.into_raw_vec_and_offset().0)
}

// ─── KOH Gilliam combined conductivity ───────────────────────────────────────

/// Electrical conductivity of a KOH solution (S/m) using the Gilliam combined
/// model (below 80 °C: Gilliam low-T polynomial of molarity; above 80 °C:
/// Gilliam high-T polynomial of mass-fraction percentage).
///
/// The low-temperature branch computes molarity internally via the Laliberte
/// density model using the supplied parameters `c0`–`c4`.
///
/// All arrays must have the same length.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn koh_gilliam_eval(
    t_k: Vec<f64>,
    m_mol_kg: Vec<f64>,
    u_salt: f64,
    c0: f64,
    c1: f64,
    c2: f64,
    c3: f64,
    c4: f64,
) -> PyResult<Vec<f64>> {
    if t_k.len() != m_mol_kg.len() {
        return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
            "T and m must have the same length",
        ));
    }
    const T_THRESHOLD: f64 = 273.15 + 80.0;

    let t = Array1::from(t_k);
    let m = Array1::from(m_mol_kg);
    let n = t.len();
    let mut result = Array1::<f64>::zeros(n);

    Zip::from(&mut result)
        .and(&t)
        .and(&m)
        .for_each(|r, &ti, &mi| {
            let ww = ww_from_molality(mi, u_salt);
            let sig_cm = if ti < T_THRESHOLD {
                // Low-T: Gilliam polynomial in molarity M [mol/L]
                let tc = ti - 273.15;
                let rho = laliberte_rho_scalar(tc, ww, c0, c1, c2, c3, c4);
                let big_m = ww * rho / u_salt; // mol/L
                const A: f64 = -2.041;
                const B: f64 = -0.0028;
                const C: f64 = 0.005332;
                const D: f64 = 207.2;
                const E: f64 = 0.001043;
                const F: f64 = -3e-7;
                A * big_m
                    + B * big_m * big_m
                    + C * big_m * ti
                    + D * big_m / ti
                    + E * big_m * big_m * big_m
                    + F * (ti * big_m).powi(2)
            } else {
                // High-T: Gilliam polynomial in mass-fraction percentage w%
                let w_pct = ww * 100.0;
                const A: f64 = 2.2204e-3;
                const B: f64 = -1.3077e-3;
                const C: f64 = 3.3647e-4;
                const D: f64 = -10.7021;
                const E: f64 = 7.0101e-6;
                const F: f64 = -3.2033e-9;
                A * w_pct
                    + B * w_pct * w_pct
                    + C * w_pct * ti
                    + D * w_pct / ti
                    + E * w_pct * w_pct * w_pct
                    + F * (ti * w_pct).powi(2)
            };
            *r = sig_cm * 1e2; // S/cm → S/m
        });

    Ok(result.into_raw_vec_and_offset().0)
}

// ─── molarity → molality inversion ───────────────────────────────────────────

/// Convert molarity values (mol/L) to molality (mol/kg water) by numerically
/// inverting the Laliberte density model via the Brent–Dekker algorithm.
///
/// Each element is solved independently; convergence is O(log((hi-lo)/tol))
/// iterations — typically 40–60 for `tol = 1e-10`.
///
/// # Arguments
/// * `c`        – molarity values in mol/L
/// * `t_k`      – temperature in K (scalar, shared across all elements)
/// * `u_salt`   – molecular weight of the salt in g/mol
/// * `c0`–`c4` – Laliberte density fit parameters
/// * `tol`      – absolute tolerance on molality (default: 1e-10 mol/kg)
/// * `max_iter` – maximum Brent iterations per element (default: 200)
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn molarity_to_molality(
    c: Vec<f64>,
    t_k: f64,
    u_salt: f64,
    c0: f64,
    c1: f64,
    c2: f64,
    c3: f64,
    c4: f64,
    tol: f64,
    max_iter: usize,
) -> PyResult<Vec<f64>> {
    let tc = t_k - 273.15;
    let c_arr = Array1::from(c);
    let n = c_arr.len();
    let mut result = Array1::<f64>::zeros(n);

    for (r, &c_val) in result.iter_mut().zip(c_arr.iter()) {
        if c_val <= 0.0 {
            *r = 0.0;
            continue;
        }
        // Residual: M(m) - c_val, where M is the Laliberte molarity
        let residual = |m: f64| -> f64 {
            let ww = ww_from_molality(m, u_salt);
            let rho = laliberte_rho_scalar(tc, ww, c0, c1, c2, c3, c4);
            ww * rho / u_salt - c_val
        };

        // Lower bracket: m → 0  ⟹  M → 0  ⟹  residual < 0
        let lo = 1e-12_f64;

        // Upper bracket: expand until M(m) > c_val
        let mut hi = c_val.max(1.0) * 2.0;
        let mut n_expand = 0usize;
        while residual(hi) < 0.0 && n_expand < 64 {
            hi *= 2.0;
            n_expand += 1;
        }

        *r = brent_root(residual, lo, hi, tol, max_iter).ok_or_else(|| {
            PyErr::new::<pyo3::exceptions::PyValueError, _>(format!(
                "molarity_to_molality: could not bracket root for \
                 c = {c_val:.4e} mol/L at T = {t_k:.2} K"
            ))
        })?;
    }

    Ok(result.into_raw_vec_and_offset().0)
}

// ─── biased random-walk utilities ────────────────────────────────────────────

/// Mean time between proton-transfer events τ (s).
///
/// Derived from the difference between experimental and MD conductivity:
/// τ = δ² e² N / (6 k T L³ Δσ)
#[pyfunction]
fn tau_calculator(
    sig_exp: f64,
    sig_md: f64,
    t_k: f64,
    l_box: f64,
    n: f64,
    hop_distance: f64,
) -> f64 {
    (hop_distance.powi(2) * E_CHARGE.powi(2) * n)
        / (6.0 * K_BOLTZMANN * t_k * l_box.powi(3) * (sig_exp - sig_md))
}

/// Diffusion-coefficient adjustment D_hop = δ² / (6τ) in m²/s.
#[pyfunction]
fn diffusion_adjustment(tau: f64, delta_hop: f64) -> f64 {
    delta_hop.powi(2) / (6.0 * tau)
}


// ─── concentration conversions ────────────────────────────────────────────────

/// Mass fraction (or %, if divided by 100 beforehand) → molality in mol/kg.
/// `u_salt` is the molecular weight of the salt in g/mol.
#[pyfunction]
fn mass_fraction_to_molality(w: Vec<f64>, u_salt: f64) -> Vec<f64> {
    let u = u_salt / 1000.0; // g/mol → kg/mol
    Array1::from(w)
        .mapv(|wi| wi / ((1.0 - wi) * u))
        .into_raw_vec_and_offset()
        .0
}

/// Molality (mol/kg) → mass fraction [0, 1].
/// `u_salt` is the molecular weight of the salt in g/mol.
#[pyfunction]
fn molality_to_mass_fraction(m: Vec<f64>, u_salt: f64) -> Vec<f64> {
    let u = u_salt / 1000.0;
    Array1::from(m)
        .mapv(|mi| 1.0 / (1.0 + 1.0 / (mi * u)))
        .into_raw_vec_and_offset()
        .0
}

/// Mole fraction of solute → molality (mol/kg solvent).
/// `u_solvent` is the molecular weight of the solvent in g/mol.
#[pyfunction]
fn mol_fraction_to_molality(x: Vec<f64>, u_solvent: f64) -> Vec<f64> {
    let u = u_solvent / 1000.0;
    Array1::from(x)
        .mapv(|xi| xi / (u * (1.0 - xi)))
        .into_raw_vec_and_offset()
        .0
}

/// Molality (mol/kg) → mole fraction of solute.
/// `u_solvent` is the molecular weight of the solvent in g/mol.
#[pyfunction]
fn molality_to_mol_fraction(m: Vec<f64>, u_solvent: f64) -> Vec<f64> {
    let u = u_solvent / 1000.0;
    Array1::from(m)
        .mapv(|mi| 1.0 / (1.0 + 1.0 / (mi * u)))
        .into_raw_vec_and_offset()
        .0
}


// ─── module ──────────────────────────────────────────────────────────────────

#[pymodule]
fn _octp_pp(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(parse_octp_file, m)?)?;
    m.add_function(wrap_pyfunction!(parse_thermoprop, m)?)?;
    m.add_function(wrap_pyfunction!(parse_volume_density, m)?)?;
    m.add_function(wrap_pyfunction!(parse_bond_angle, m)?)?;
    m.add_function(wrap_pyfunction!(read_group_count, m)?)?;
    m.add_function(wrap_pyfunction!(local_maximum_finder, m)?)?;
    m.add_function(wrap_pyfunction!(repacking_results, m)?)?;
    m.add_function(wrap_pyfunction!(diff_calculator, m)?)?;
    m.add_function(wrap_pyfunction!(laliberte_density, m)?)?;
    m.add_function(wrap_pyfunction!(laliberte_viscosity, m)?)?;
    m.add_function(wrap_pyfunction!(mass_fraction_to_molality, m)?)?;
    m.add_function(wrap_pyfunction!(molality_to_mass_fraction, m)?)?;
    m.add_function(wrap_pyfunction!(mol_fraction_to_molality, m)?)?;
    m.add_function(wrap_pyfunction!(molality_to_mol_fraction, m)?)?;
    m.add_function(wrap_pyfunction!(dewane_eval, m)?)?;
    m.add_function(wrap_pyfunction!(koh_gilliam_eval, m)?)?;
    m.add_function(wrap_pyfunction!(molarity_to_molality, m)?)?;
    m.add_function(wrap_pyfunction!(tau_calculator, m)?)?;
    m.add_function(wrap_pyfunction!(diffusion_adjustment, m)?)?;
    Ok(())
}
