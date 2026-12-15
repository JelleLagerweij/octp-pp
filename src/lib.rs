use ndarray::{Array1, Zip};
use pyo3::prelude::*;
use pyo3::types::PyDict;
use std::fs;

mod units;

// ─── helpers ────────────────────────────────────────────────────────────────

/// Ordinary-least-squares slope and intercept for (x, y) pairs.
#[allow(clippy::many_single_char_names, clippy::cast_precision_loss)]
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

/// Standard error of the OLS slope of `y = slope * x + intercept`:
/// `sqrt(sum(residual^2) / (n - 2) / sum((x - mean(x))^2))`.  NaN for fewer than 3 points.
/// The residuals of neighbouring MSD points are correlated, so this is a lower bound of the
/// statistical error of the slope.
#[allow(clippy::cast_precision_loss)]
fn slope_standard_error(x: &[f64], y: &[f64], slope: f64, intercept: f64) -> f64 {
    let n = x.len();
    if n < 3 || !slope.is_finite() {
        return f64::NAN;
    }
    let mean_x = x.iter().sum::<f64>() / n as f64;
    let sxx: f64 = x.iter().map(|xi| (xi - mean_x).powi(2)).sum();
    if sxx == 0.0 {
        return f64::NAN;
    }
    let ss_res: f64 = x
        .iter()
        .zip(y.iter())
        .map(|(xi, yi)| (yi - slope * xi - intercept).powi(2))
        .sum();
    (ss_res / (n as f64 - 2.0) / sxx).sqrt()
}

/// Strip '#', replace tabs with spaces, and trim leading whitespace.
fn clean_line(line: &str) -> String {
    line.replace('#', "").replace('\t', " ").trim_start().to_string()
}

// ─── file parsers ────────────────────────────────────────────────────────────

/// Parse OCTP MSD output files (viscosity.dat, diffself.dat, diffonsag.dat,
/// thermconductivity.dat, rdf.dat).
///
/// Locates the header by finding the last line whose `lstrip()` starts with
/// `"#Time"` (same heuristic as the original Python `read()` function).
/// For rdf.dat the first line already IS the header so the default row=0
/// is kept when no `"#Time"` line is present.
///
/// Returns a Python dict mapping column name → list[float].
#[pyfunction]
#[allow(clippy::cast_precision_loss)]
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
        for (j, part) in parts.iter().take(ncols).enumerate() {
            if let Ok(v) = part.parse::<f64>() {
                vals[j] = v;
            } else {
                ok = false;
                break;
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

/// Parse a GROMACS `.xvg` file (e.g. written by `gmx energy`).
///
/// Lines starting with `#` are comments; the first data column is stored as `"Time"`,
/// and `@ sN legend "Temperature"` lines name the data columns (unnamed columns become
/// `col<N>`). Returns a Python dict mapping column name to list[float].
#[pyfunction]
fn parse_xvg(py: Python, path: &str) -> PyResult<Py<PyDict>> {
    let content = fs::read_to_string(path)
        .map_err(|e| PyErr::new::<pyo3::exceptions::PyIOError, _>(format!("{path}: {e}")))?;

    let mut legends: Vec<(usize, String)> = Vec::new();
    let mut columns: Vec<Vec<f64>> = Vec::new();
    for line in content.lines() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        if let Some(rest) = line.strip_prefix('@') {
            // e.g. `@ s0 legend "Temperature"`
            if let Some(series) = rest.trim().strip_prefix('s') {
                let mut it = series.splitn(2, char::is_whitespace);
                if let (Some(idx), Some(tail)) = (it.next(), it.next())
                    && let (Ok(i), Some(name)) =
                        (idx.parse::<usize>(), tail.trim().strip_prefix("legend"))
                {
                    legends.push((i, name.trim().trim_matches('"').to_string()));
                }
            }
            continue;
        }
        let Ok(vals) = line
            .split_whitespace()
            .map(str::parse::<f64>)
            .collect::<Result<Vec<f64>, _>>()
        else {
            continue;
        };
        if columns.is_empty() {
            columns = vec![Vec::new(); vals.len()];
        }
        if vals.len() != columns.len() {
            continue;
        }
        for (c, v) in columns.iter_mut().zip(vals) {
            c.push(v);
        }
    }
    if columns.is_empty() {
        return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(format!(
            "{path}: no data rows found"
        )));
    }

    let dict = PyDict::new(py);
    for (j, col) in columns.into_iter().enumerate() {
        let name = if j == 0 {
            "Time".to_string()
        } else {
            legends
                .iter()
                .find(|(i, _)| *i == j - 1)
                .map_or_else(|| format!("col{j}"), |(_, n)| n.clone())
        };
        dict.set_item(name, col)?;
    }
    Ok(dict.unbind())
}

/// Parse a thermodynamic properties file (e.g. `nvt_prod.dat`).
///
/// Line 0 is a title comment and is skipped.
/// Line 1 has the column names after stripping the leading '#'.
/// Lines 2 onwards are data.
///
/// Returns a Python dict mapping column name → list[float].
#[pyfunction]
#[allow(clippy::cast_precision_loss)]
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
        for (j, part) in parts.iter().take(ncols).enumerate() {
            if let Ok(v) = part.parse::<f64>() {
                vals[j] = v;
            } else {
                ok = false;
                break;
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
        if parts.len() >= 2 && parts[1].parse::<f64>().is_ok() {
            return Ok(parts[1].parse::<f64>().unwrap());
        }
    }

    Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
        format!("No numeric data found in {path}"),
    ))
}

/// Parse a bond-angle histogram file (e.g. `npt_prod_angle.dat`).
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
#[allow(clippy::cast_precision_loss)]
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
        for (j, part) in parts.iter().take(ncols).enumerate() {
            if let Ok(v) = part.parse::<f64>() {
                vals[j] = v;
            } else {
                ok = false;
                break;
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
        if line.contains(&search) && lines.get(i + 1).and_then(|next| next.split_whitespace().next()).and_then(|word| word.parse::<u64>().ok()).is_some() {
            let n = lines.get(i + 1).and_then(|next| next.split_whitespace().next()).and_then(|word| word.parse::<u64>().ok()).unwrap();
            return Ok(n);
        }
    }

    Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(format!(
        "Group '{group_name}' count not found in '{log_path}'"
    )))
}

// ─── numerical routines ──────────────────────────────────────────────────────

/// Find the index of the first local maximum in `data` starting from
/// `search_start`, where "local" means strictly greater than the `neighbor_count`
/// neighbours on each side.  Returns `neighbor_count + search_start` if no maximum
/// is found (same fallback as the original Python implementation).
#[pyfunction]
#[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap, clippy::cast_sign_loss, clippy::cast_precision_loss, clippy::needless_pass_by_value)]
fn local_maximum_finder(data: Vec<f64>, search_start: usize, neighbor_count: usize) -> usize {
    let fallback = neighbor_count + search_start;
    let len = data.len();

    if len < 2 * neighbor_count + 1 {
        return fallback;
    }

    let lo = neighbor_count + search_start;
    let hi = len.saturating_sub(neighbor_count);

    for idx in lo..hi {
        let v = data[idx];
        if (1..=neighbor_count).all(|k| v > data[idx - k] && v > data[idx + k]) {
            return idx;
        }
    }
    fallback
}

/// Compute nanmean, nanstd (population), and the count of finite values.
#[pyfunction]
#[allow(clippy::needless_pass_by_value, clippy::cast_precision_loss)]
fn repacking_results(d_array: Vec<f64>) -> (f64, f64, usize) {
    let valid: Vec<f64> = d_array.into_iter().filter(|x| x.is_finite()).collect();
    let n = valid.len();
    if n == 0 {
        return (f64::NAN, f64::NAN, 0);
    }
    let mean = valid.iter().sum::<f64>() / (n as f64);
    let var = valid.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / (n as f64);
    (mean, var.sqrt(), n)
}

/// Fit MSD vs time data to extract a transport coefficient.
///
/// Searches all start/length windows (i, j) within the margin-trimmed
/// region whose log-log slope is within `max_error` of 1.  Among qualifying
/// windows, picks the one whose slope is closest to 1, then performs a
/// final linear regression on the raw (non-log) data to extract the slope D.
///
/// Returns `(D, D_err, t_fit, fit)`, with `D_err` the standard error of the slope of the
/// final linear fit.  On failure returns `(NaN, NaN, [t[0]], [msd[0]])`.
///
/// This is a direct translation of the original `diff_calculator` method.
/// The `min_displacement` parameter (in the native length unit of the MSD) is squared
/// and used to filter out MSD values (using absolute value) below this threshold before
/// fitting.  Points with `time < min_time` (native time unit) are removed as well.
#[pyfunction]
#[pyo3(signature = (time, msd_in, margin, min_window, max_window, max_error, min_displacement, min_time = 0.0))]
#[allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::collapsible_if,
    clippy::needless_pass_by_value,
    clippy::many_single_char_names
)]
fn diff_calculator(
    time: Vec<f64>,
    msd_in: Vec<f64>,
    margin: f64,
    min_window: usize,
    max_window: usize,
    max_error: f64,
    min_displacement: f64,
    min_time: f64,
) -> (f64, f64, Vec<f64>, Vec<f64>) {
    let n = time.len();
    if n == 0 || msd_in.len() != n {
        return (f64::NAN, f64::NAN, Vec::new(), Vec::new());
    }

    // Square the min_displacement to get the threshold
    let min_displacement_squared = min_displacement.powi(2);

    // Filter out MSD values below the threshold (using absolute value to handle negative
    // MSDs) and times before min_time
    let mut filtered_indices: Vec<usize> = Vec::new();
    for (idx, &msd_val) in msd_in.iter().enumerate() {
        if msd_val.abs() >= min_displacement_squared && time[idx] >= min_time {
            filtered_indices.push(idx);
        }
    }

    // If filtering removed all data points, return NaN
    if filtered_indices.is_empty() {
        return (f64::NAN, f64::NAN, Vec::new(), Vec::new());
    }

    // Create filtered time and msd vectors
    let filtered_time: Vec<f64> = filtered_indices.iter().map(|&idx| time[idx]).collect();
    let filtered_msd: Vec<f64> = filtered_indices.iter().map(|&idx| msd_in[idx]).collect();
    let n_filtered = filtered_time.len();

    let time_log: Vec<f64> = filtered_time.iter().map(|x| x.log10()).collect();
    let msd_log: Vec<f64> = filtered_msd.iter().map(|x| x.abs().log10()).collect();

    let i_min = (margin * n_filtered as f64) as usize;
    let i_max = ((1.0 - margin) * n_filtered as f64) as usize;

    let outer_end = i_max.saturating_sub(min_window);

    let mut ibest: Option<usize> = None;
    let mut jbest: Option<usize> = None;
    let mut mbest = 0.0f64;

    for i in i_min..outer_end {
        // original: skip if time[i] == time[i+1]
        if i + 1 < n_filtered && (filtered_time[i] - filtered_time[i + 1]).abs() < f64::EPSILON * filtered_time[i].abs().max(1.0) {
            continue;
        }

        // j_upper = int((1-margin)*n) - min_window - i
        let j_upper = i_max.saturating_sub(min_window).saturating_sub(i);
        let j_end = max_window.min(j_upper);

        for j in min_window..j_end {
            if i + j > n_filtered {
                break;
            }
            let (slope, _) = linreg(&time_log[i..i + j], &msd_log[i..i + j]);
            if slope.is_nan() || slope.is_infinite() {
                continue;
            }
            if slope > 1.0 - max_error && slope < 1.0 + max_error {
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
            let time_fit = filtered_time[i..i + j].to_vec();
            let msd_fit = filtered_msd[i..i + j].to_vec();
            let (d, b) = linreg(&time_fit, &msd_fit);
            let d_err = slope_standard_error(&time_fit, &msd_fit, d, b);
            let fit: Vec<f64> = time_fit.iter().map(|&time_i| d * time_i + b).collect();
            (d, d_err, time_fit, fit)
        }
        _ => (f64::NAN, f64::NAN, vec![time[0]], vec![msd_in[0]]),
    }
}

// ─── physical constants ───────────────────────────────────────────────────────

const E_CHARGE: f64 = 1.602_176_634e-19;
const K_BOLTZMANN: f64 = 1.380_649e-23;

// ─── Brent–Dekker root finder ─────────────────────────────────────────────────

/// Scalar Brent–Dekker root-finding algorithm (same convergence guarantee
/// as scipy's `brentq`).
///
/// Finds `x ∈ [a, b]` such that `f(x) ≈ 0`.  `f(a)` and `f(b)` must have
/// opposite signs.  Returns `None` when the bracket condition is not met.
#[allow(
    clippy::many_single_char_names,
    clippy::float_cmp,
    clippy::items_after_statements
)]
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
fn kell_water_density(temperature_c: f64) -> f64 {
    (((((-2.805_425_3e-10 * temperature_c + 1.055_630_2e-7) * temperature_c - 4.617_046_1e-5) * temperature_c
        - 7.987_040_1e-3)
        * temperature_c
        + 16.945_176)
        * temperature_c
        + 999.839_52)
        / (1.0 + 0.016_879_85 * temperature_c)
}

/// Salt mass fraction from molality (mol/kg water) and molecular weight (g/mol).
#[inline]
fn mass_fraction_from_molality(molality: f64, molecular_weight: f64) -> f64 {
    (molality * molecular_weight) / (molality * molecular_weight + 1000.0)
}

/// Laliberte (2007) solution density (kg/m³) for a single (`temperature_c` [°C], `mass_fraction`) point.
#[inline]
fn laliberte_density_scalar(temperature_c: f64, mass_fraction: f64, c0: f64, c1: f64, c2: f64, c3: f64, c4: f64) -> f64 {
    let rho_wat = kell_water_density(temperature_c);
    let appvol =
        (mass_fraction + c2 + c3 * temperature_c) / ((c0 * mass_fraction + c1) * (1e-6 * (temperature_c + c4).powi(2)).exp());
    1.0 / (mass_fraction * appvol + (1.0 - mass_fraction) / rho_wat)
}

/// Dewane molar-conductivity polynomial Λ(molarity).
/// Coefficients order: [L0, S, e, A, B, C, D, E, F, G].
#[inline]
fn dewane_poly(p: &[f64], molarity: f64) -> f64 {
    p[0] - p[1] * molarity.sqrt()
        + p[2] * molarity * molarity.log10()
        + p[3] * molarity
        + p[4] * molarity.powf(1.5)
        + p[5] * molarity * molarity
        + p[6] * molarity.powf(2.5)
        + p[7] * molarity * molarity * molarity
        + p[8] * molarity * molarity * molarity * molarity
        + p[9] * molarity * molarity * molarity * molarity * molarity
}

// ─── Laliberte (2007) density / viscosity ────────────────────────────────────

/// Density (kg/m³) and molarity (mol/L) of a salt solution via Laliberte (2007).
///
/// Arrays `temperature` and `molality` must have the same length.
/// `c0`–`c4` are the Laliberte density fit parameters.
#[pyfunction]
#[allow(clippy::too_many_arguments, clippy::similar_names)]
fn laliberte_density(
    temperature: Vec<f64>,
    molality: Vec<f64>,
    molecular_weight: f64,
    c0: f64,
    c1: f64,
    c2: f64,
    c3: f64,
    c4: f64,
) -> PyResult<(Vec<f64>, Vec<f64>)> {
    if temperature.len() != molality.len() {
        return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
            "temperature and molality must have the same length",
        ));
    }
    let t = Array1::from(temperature);
    let m = Array1::from(molality);
    let n = t.len();
    let mut density = Array1::<f64>::zeros(n);
    let mut molarity = Array1::<f64>::zeros(n);

    Zip::from(&mut density)
        .and(&mut molarity)
        .and(&t)
        .and(&m)
        .for_each(|density_val, molarity_val, &temperature_val, &molality_val| {
            let temperature_c = temperature_val - 273.15;
            let mass_fraction = mass_fraction_from_molality(molality_val, molecular_weight);
            *density_val = laliberte_density_scalar(temperature_c, mass_fraction, c0, c1, c2, c3, c4);
            *molarity_val = mass_fraction * *density_val / molecular_weight; // mol/L: (g_salt/g_soln)*(g_soln/L)/(g_salt/mol)
        });

    Ok((density.into_raw_vec_and_offset().0, molarity.into_raw_vec_and_offset().0))
}

/// Dynamic viscosity (Pa·s) of a salt solution via Laliberte (2007).
///
/// `v1`–`v6` are the Laliberte viscosity fit parameters.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn laliberte_viscosity(
    temperature: Vec<f64>,
    molality: Vec<f64>,
    molecular_weight: f64,
    v1: f64,
    v2: f64,
    v3: f64,
    v4: f64,
    v5: f64,
    v6: f64,
) -> PyResult<Vec<f64>> {
    if temperature.len() != molality.len() {
        return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
            "temperature and molality must have the same length",
        ));
    }
    let t = Array1::from(temperature);
    let m = Array1::from(molality);
    let n = t.len();
    let mut viscosity = Array1::<f64>::zeros(n);

    Zip::from(&mut viscosity)
        .and(&t)
        .and(&m)
        .for_each(|viscosity_val, &temperature_val, &molality_val| {
            let temperature_c = temperature_val - 273.15;
            let mass_fraction = mass_fraction_from_molality(molality_val, molecular_weight);
            let viscosity_water = (temperature_c + 245.9996) / ((0.055_943 * temperature_c + 5.284_245) * temperature_c + 137.3664);
            let viscosity_solution =
                ((v1 * mass_fraction.powf(v2) + v3) / (temperature_c * v4 + 1.0)).exp() / (v5 * mass_fraction.powf(v6) + 1.0);
            *viscosity_val = viscosity_solution.powf(mass_fraction) * viscosity_water.powf(1.0 - mass_fraction) * 1e-3; // Pa·s
        });

    Ok(viscosity.into_raw_vec_and_offset().0)
}


// ─── Dewane conductivity ──────────────────────────────────────────────────────

/// Evaluate the Dewane segmented molar-conductivity polynomial and return
/// electrical conductivity in S/m.
///
/// # Arguments
/// * `molarity` – molarity values in mol/L (same length as the desired output)
/// * `limits` – N concentration limits defining (N-1) contiguous segments (N >= 2)
/// * `coeffs` – (N-1)*10 polynomial coefficients, row-major:
///              (N-1) segments × 10 coefficients each [L0, S, e, A, B, C, D, E, F, G]
///
/// # Returns
/// σ = Λ(molarity) × molarity / 10  in S/m.
#[pyfunction]
#[allow(clippy::needless_pass_by_value)]
fn dewane_eval(molarity: Vec<f64>, limits: Vec<f64>, coeffs: Vec<f64>) -> PyResult<Vec<f64>> {
    let n_limits = limits.len();
    if n_limits < 2 {
        return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
            "limits must have at least 2 values (defining at least 1 segment)",
        ));
    }
    let n_segments = n_limits - 1;
    let expected_coeffs = n_segments * 10;
    if coeffs.len() != expected_coeffs {
        return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(format!(
            "coeffs must have exactly {} values ({} segments × 10 coefficients)",
            expected_coeffs, n_segments
        )));
    }
    let molarity_arr = Array1::from(molarity);
    let n = molarity_arr.len();
    let mut conductivity = Array1::<f64>::zeros(n);

    for (conductivity_val, &molarity_val) in conductivity.iter_mut().zip(molarity_arr.iter()) {
        let mut found = false;
        for seg in 0..n_segments {
            if limits[seg] < molarity_val && molarity_val <= limits[seg + 1] {
                let p = &coeffs[seg * 10..(seg + 1) * 10];
                *conductivity_val = dewane_poly(p, molarity_val) * molarity_val / 10.0;
                found = true;
                break;
            }
        }
        if !found {
            return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(format!(
                "molarity {molarity_val:.4e} mol/L is outside Dewane bounds \
                 [{:.4e}, {:.4e}]",
                limits[0], limits[n_limits - 1]
            )));
        }
    }

    Ok(conductivity.into_raw_vec_and_offset().0)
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
#[allow(clippy::too_many_arguments, clippy::items_after_statements, clippy::similar_names)]
fn koh_gilliam_eval(
    temperature: Vec<f64>,
    molality: Vec<f64>,
    molecular_weight: f64,
    c0: f64,
    c1: f64,
    c2: f64,
    c3: f64,
    c4: f64,
) -> PyResult<Vec<f64>> {
    if temperature.len() != molality.len() {
        return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
            "temperature and molality must have the same length",
        ));
    }
    const TEMPERATURE_THRESHOLD: f64 = 273.15 + 80.0;

    let t = Array1::from(temperature);
    let m = Array1::from(molality);
    let n = t.len();
    let mut conductivity = Array1::<f64>::zeros(n);

    Zip::from(&mut conductivity)
        .and(&t)
        .and(&m)
        .for_each(|conductivity_val, &temperature_val, &molality_val| {
            let mass_fraction = mass_fraction_from_molality(molality_val, molecular_weight);
            let conductivity_cm = if temperature_val < TEMPERATURE_THRESHOLD {
                // Low-T: Gilliam polynomial in molarity [mol/L]
                let temperature_c = temperature_val - 273.15;
                let density = laliberte_density_scalar(temperature_c, mass_fraction, c0, c1, c2, c3, c4);
                let molarity = mass_fraction * density / molecular_weight; // mol/L
                const A_LOW_TEMP: f64 = -2.041;
                const B_LOW_TEMP: f64 = -0.002_8;
                const C_LOW_TEMP: f64 = 0.005_332;
                const D_LOW_TEMP: f64 = 207.2;
                const E_LOW_TEMP: f64 = 0.001_043;
                const F_LOW_TEMP: f64 = -3e-7;
                A_LOW_TEMP * molarity
                    + B_LOW_TEMP * molarity * molarity
                    + C_LOW_TEMP * molarity * temperature_val
                    + D_LOW_TEMP * molarity / temperature_val
                    + E_LOW_TEMP * molarity * molarity * molarity
                    + F_LOW_TEMP * (temperature_val * molarity).powi(2)
            } else {
                // High-T: Gilliam polynomial in mass-fraction percentage
                let mass_fraction_pct = mass_fraction * 100.0;
                const A_HIGH_TEMP: f64 = 2.220_4e-3;
                const B_HIGH_TEMP: f64 = -1.307_7e-3;
                const C_HIGH_TEMP: f64 = 3.364_7e-4;
                const D_HIGH_TEMP: f64 = -10.702_1;
                const E_HIGH_TEMP: f64 = 7.010_1e-6;
                const F_HIGH_TEMP: f64 = -3.203_3e-9;
                A_HIGH_TEMP * mass_fraction_pct
                    + B_HIGH_TEMP * mass_fraction_pct * mass_fraction_pct
                    + C_HIGH_TEMP * mass_fraction_pct * temperature_val
                    + D_HIGH_TEMP * mass_fraction_pct / temperature_val
                    + E_HIGH_TEMP * mass_fraction_pct * mass_fraction_pct * mass_fraction_pct
                    + F_HIGH_TEMP * (temperature_val * mass_fraction_pct).powi(2)
            };
            *conductivity_val = conductivity_cm * 1e2; // S/cm → S/m
        });

    Ok(conductivity.into_raw_vec_and_offset().0)
}

// ─── molarity → molality inversion ───────────────────────────────────────────

/// Convert molarity values (mol/L) to molality (mol/kg water) by numerically
/// inverting the Laliberte density model via the Brent–Dekker algorithm.
///
/// Each element is solved independently; convergence is O(log((hi-lo)/tol))
/// iterations — typically 40–60 for `tol = 1e-10`.
///
/// # Arguments
/// * `molarity` – molarity values in mol/L
/// * `temperature` – temperature in K (scalar, shared across all elements)
/// * `molecular_weight` – molecular weight of the salt in g/mol
/// * `c0`–`c4` – Laliberte density fit parameters
/// * `tolerance` – absolute tolerance on molality (default: 1e-10 mol/kg)
/// * `maximum_iterations` – maximum Brent iterations per element (default: 200)
#[pyfunction]
#[allow(clippy::too_many_arguments, clippy::cast_precision_loss, clippy::similar_names)]
fn molarity_to_molality(
    molarity: Vec<f64>,
    temperature: f64,
    molecular_weight: f64,
    c0: f64,
    c1: f64,
    c2: f64,
    c3: f64,
    c4: f64,
    tolerance: f64,
    maximum_iterations: usize,
) -> PyResult<Vec<f64>> {
    let temperature_c = temperature - 273.15;
    let molarity_arr = Array1::from(molarity);
    let n = molarity_arr.len();
    let mut molality = Array1::<f64>::zeros(n);

    for (molality_val, &molarity_val) in molality.iter_mut().zip(molarity_arr.iter()) {
        if molarity_val <= 0.0 {
            *molality_val = 0.0;
            continue;
        }
        // Residual: M(molality) - molarity_val, where M is the Laliberte molarity
        let residual = |molality_guess: f64| -> f64 {
            let mass_fraction = mass_fraction_from_molality(molality_guess, molecular_weight);
            let density = laliberte_density_scalar(temperature_c, mass_fraction, c0, c1, c2, c3, c4);
            mass_fraction * density / molecular_weight - molarity_val
        };

        // Lower bracket: molality → 0  ⟹  molarity → 0  ⟹  residual < 0
        let lo = 1e-12_f64;

        // Upper bracket: expand until M(molality) > molarity_val
        let mut hi = molarity_val.max(1.0) * 2.0;
        let mut n_expand = 0usize;
        while residual(hi) < 0.0 && n_expand < 64 {
            hi *= 2.0;
            n_expand += 1;
        }

        *molality_val = brent_root(residual, lo, hi, tolerance, maximum_iterations).ok_or_else(|| {
            PyErr::new::<pyo3::exceptions::PyValueError, _>(format!(
                "molarity_to_molality: could not bracket root for \
                 molarity = {molarity_val:.4e} mol/L at temperature = {temperature:.2} K"
            ))
        })?;
    }

    Ok(molality.into_raw_vec_and_offset().0)
}

// ─── biased random-walk utilities ────────────────────────────────────────────

/// Mean time between proton-transfer events τ (s).
///
/// Derived from the difference between experimental and MD conductivity:
/// τ = δ² e² N / (6 k T L³ Δσ)
#[pyfunction]
fn tau_calculator(
    experimental_conductivity: f64,
    md_conductivity: f64,
    temperature: f64,
    box_length: f64,
    particle_count: f64,
    hop_distance: f64,
) -> f64 {
    (hop_distance.powi(2) * E_CHARGE.powi(2) * particle_count)
        / (6.0 * K_BOLTZMANN * temperature * box_length.powi(3) * (experimental_conductivity - md_conductivity))
}

/// Diffusion-coefficient adjustment `D_hop` = δ² / (6τ) in m²/s.
#[pyfunction]
fn diffusion_adjustment(time_between_hops: f64, hop_distance: f64) -> f64 {
    hop_distance.powi(2) / (6.0 * time_between_hops)
}


// ─── concentration conversions ────────────────────────────────────────────────

/// Mass fraction (or %, if divided by 100 beforehand) → molality in mol/kg.
/// `molecular_weight` is the molecular weight of the salt in g/mol.
#[pyfunction]
fn mass_fraction_to_molality(mass_fraction: Vec<f64>, molecular_weight: f64) -> Vec<f64> {
    let molecular_weight_kg_per_mol = molecular_weight / 1000.0; // g/mol → kg/mol
    Array1::from(mass_fraction)
        .mapv(|mass_fraction_val| mass_fraction_val / ((1.0 - mass_fraction_val) * molecular_weight_kg_per_mol))
        .into_raw_vec_and_offset()
        .0
}

/// Molality (mol/kg) → mass fraction [0, 1].
/// `molecular_weight` is the molecular weight of the salt in g/mol.
#[pyfunction]
fn molality_to_mass_fraction(molality: Vec<f64>, molecular_weight: f64) -> Vec<f64> {
    let molecular_weight_kg_per_mol = molecular_weight / 1000.0;
    Array1::from(molality)
        .mapv(|molality_val| 1.0 / (1.0 + 1.0 / (molality_val * molecular_weight_kg_per_mol)))
        .into_raw_vec_and_offset()
        .0
}

/// Mole fraction of solute → molality (mol/kg solvent).
/// `molecular_weight` is the molecular weight of the solvent in g/mol.
#[pyfunction]
fn mole_fraction_to_molality(mole_fraction: Vec<f64>, molecular_weight: f64) -> Vec<f64> {
    let molecular_weight_kg_per_mol = molecular_weight / 1000.0;
    Array1::from(mole_fraction)
        .mapv(|mole_fraction_val| mole_fraction_val / (molecular_weight_kg_per_mol * (1.0 - mole_fraction_val)))
        .into_raw_vec_and_offset()
        .0
}

/// Molality (mol/kg) → mole fraction of solute.
/// `molecular_weight` is the molecular weight of the solvent in g/mol.
#[pyfunction]
fn molality_to_mole_fraction(molality: Vec<f64>, molecular_weight: f64) -> Vec<f64> {
    let molecular_weight_kg_per_mol = molecular_weight / 1000.0;
    Array1::from(molality)
        .mapv(|molality_val| 1.0 / (1.0 + 1.0 / (molality_val * molecular_weight_kg_per_mol)))
        .into_raw_vec_and_offset()
        .0
}


// ─── module ──────────────────────────────────────────────────────────────────

#[pymodule]
fn _octp_pp(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(parse_octp_file, m)?)?;
    m.add_function(wrap_pyfunction!(units::unit_system, m)?)?;
    m.add_function(wrap_pyfunction!(units::lj_unit_system, m)?)?;
    m.add_function(wrap_pyfunction!(units::read_unit_style, m)?)?;
    m.add_function(wrap_pyfunction!(parse_thermoprop, m)?)?;
    m.add_function(wrap_pyfunction!(parse_xvg, m)?)?;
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
    m.add_function(wrap_pyfunction!(mole_fraction_to_molality, m)?)?;
    m.add_function(wrap_pyfunction!(molality_to_mole_fraction, m)?)?;
    m.add_function(wrap_pyfunction!(dewane_eval, m)?)?;
    m.add_function(wrap_pyfunction!(koh_gilliam_eval, m)?)?;
    m.add_function(wrap_pyfunction!(molarity_to_molality, m)?)?;
    m.add_function(wrap_pyfunction!(tau_calculator, m)?)?;
    m.add_function(wrap_pyfunction!(diffusion_adjustment, m)?)?;
    Ok(())
}

// ─── Tests ─────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_abs_diff_eq;

    // --- Helper function tests ---

    #[test]
    fn test_linreg_perfect_line() {
        let x = vec![0.0, 1.0, 2.0, 3.0];
        let y = vec![0.0, 2.0, 4.0, 6.0];
        let (slope, intercept) = linreg(&x, &y);
        assert_abs_diff_eq!(slope, 2.0, epsilon = 1e-10);
        assert_abs_diff_eq!(intercept, 0.0, epsilon = 1e-10);
    }

    #[test]
    fn test_linreg_vertical() {
        let x = vec![1.0, 1.0, 1.0];
        let y = vec![1.0, 2.0, 3.0];
        let (slope, intercept) = linreg(&x, &y);
        assert!(slope.is_nan());
        assert!(intercept.is_nan());
    }

    #[test]
    fn test_clean_line() {
        assert_eq!(clean_line("  # comment"), "comment");
        assert_eq!(clean_line("\t  data"), "data");
        assert_eq!(clean_line("#no_space"), "no_space");
    }

    // --- Physical constant tests ---

    #[test]
    fn test_physical_constants() {
        assert_abs_diff_eq!(E_CHARGE, 1.602_176_634e-19, epsilon = 1e-30);
        assert_abs_diff_eq!(K_BOLTZMANN, 1.380_649e-23, epsilon = 1e-30);
    }

    // --- Conversion function tests ---

    #[test]
    fn test_mass_fraction_from_molality() {
        let molality = 1.0;
        let molecular_weight = 40.0;
        let result = mass_fraction_from_molality(molality, molecular_weight);
        let expected = (molality * molecular_weight) / (molality * molecular_weight + 1000.0);
        assert_abs_diff_eq!(result, expected, epsilon = 1e-14);
    }

    #[test]
    fn test_mass_fraction_to_molality_vec() {
        let mass_fraction = vec![0.0, 0.1, 0.5];
        let molecular_weight = 40.0;
        let result = mass_fraction_to_molality(mass_fraction.clone(), molecular_weight);
        assert_eq!(result.len(), mass_fraction.len());
        assert_abs_diff_eq!(result[0], 0.0, epsilon = 1e-10);
    }

    #[test]
    fn test_molality_to_mass_fraction_vec() {
        let molality = vec![0.0, 1.0, 10.0];
        let molecular_weight = 40.0;
        let result = molality_to_mass_fraction(molality.clone(), molecular_weight);
        assert_eq!(result.len(), molality.len());
        assert_abs_diff_eq!(result[0], 0.0, epsilon = 1e-10);
    }

    #[test]
    fn test_conversion_roundtrip() {
        let molality = vec![0.1, 1.0, 5.0];
        let molecular_weight = 40.0;
        let mf = molality_to_mass_fraction(molality.clone(), molecular_weight);
        let back = mass_fraction_to_molality(mf, molecular_weight);
        for (a, b) in molality.iter().zip(back.iter()) {
            assert_abs_diff_eq!(a, b, epsilon = 1e-12);
        }
    }

    // --- Water density tests ---

    #[test]
    fn test_kell_water_density() {
        let result = kell_water_density(20.0);
        assert_abs_diff_eq!(result, 998.23, epsilon = 0.5);
        let result_4c = kell_water_density(4.0);
        assert!(result_4c > 999.9);
        assert!(result_4c < 1000.1);
    }

    // --- Laliberte density scalar tests ---

    #[test]
    fn test_laliberte_density_scalar_basic() {
        let temp_c = 20.0;
        let mass_fraction = 0.0;
        let result = laliberte_density_scalar(temp_c, mass_fraction, 1.0, 1.0, 0.0, 0.0, 0.0);
        let water_density = kell_water_density(temp_c);
        assert_abs_diff_eq!(result, water_density, epsilon = 1.0);
    }

    #[test]
    fn test_laliberte_density_scalar_full_salt() {
        let temp_c = 20.0;
        let mass_fraction = 1.0;
        let result = laliberte_density_scalar(temp_c, mass_fraction, 1.0, 0.5, 0.1, 0.0, 273.0);
        assert!(result > 0.0);
    }

    // --- Dewane polynomial tests ---

    #[test]
    fn test_dewane_poly_constant() {
        let p = vec![1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        let molarity = 0.5;
        let result = dewane_poly(&p, molarity);
        assert_abs_diff_eq!(result, 1.0, epsilon = 1e-10);
    }

    #[test]
    fn test_dewane_poly_linear() {
        let p = vec![0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        let molarity = 2.0;
        let result = dewane_poly(&p, molarity);
        assert_abs_diff_eq!(result, -2.0f64.sqrt(), epsilon = 1e-10);
    }

    // --- Brent root finder tests ---

    #[test]
    fn test_brent_root_linear() {
        let f = |x: f64| x - 2.0;
        let result = brent_root(f, 0.0, 4.0, 1e-10, 100);
        assert!(result.is_some());
        assert_abs_diff_eq!(result.unwrap(), 2.0, epsilon = 1e-8);
    }

    #[test]
    fn test_brent_root_quadratic() {
        let f = |x: f64| x * x - 4.0;
        let result = brent_root(f, 0.0, 3.0, 1e-10, 100);
        assert!(result.is_some());
        let root = result.unwrap();
        assert!(root > 1.9 && root < 2.1);
    }

    #[test]
    fn test_brent_root_no_bracket() {
        let f = |x: f64| x * x + 1.0;
        let result = brent_root(f, 0.0, 1.0, 1e-10, 100);
        assert!(result.is_none());
    }

    // --- Repacking results tests ---

    #[test]
    fn test_repacking_results_empty() {
        let data: Vec<f64> = vec![];
        let (mean, std, count) = repacking_results(data);
        assert!(mean.is_nan());
        assert!(std.is_nan());
        assert_eq!(count, 0);
    }

    #[test]
    fn test_repacking_results_single() {
        let data = vec![42.0];
        let (mean, std, count) = repacking_results(data);
        assert_abs_diff_eq!(mean, 42.0, epsilon = 1e-10);
        assert_abs_diff_eq!(std, 0.0, epsilon = 1e-10);
        assert_eq!(count, 1);
    }

    #[test]
    fn test_repacking_results_multiple() {
        let data = vec![1.0, 2.0, 3.0, 4.0, 5.0];
        let (mean, std, count) = repacking_results(data);
        assert_abs_diff_eq!(mean, 3.0, epsilon = 1e-10);
        assert_eq!(count, 5);
        assert_abs_diff_eq!(std, (10f64/5.0f64).sqrt(), epsilon = 1e-10);
    }

    #[test]
    fn test_repacking_results_with_nan() {
        let data = vec![1.0, 2.0, f64::NAN, 4.0, 5.0];
        let (mean, std, count) = repacking_results(data);
        assert_abs_diff_eq!(mean, 3.0, epsilon = 1e-10);
        assert_abs_diff_eq!(std, (10f64/4.0f64).sqrt(), epsilon = 1e-10);
        assert_eq!(count, 4);
    }

    // --- Tau calculator and diffusion adjustment tests ---

    #[test]
    fn test_tau_calculator() {
        let result = tau_calculator(1.0, 0.5, 300.0, 10.0, 1000.0, 2.5e-10);
        assert!(result > 0.0);
    }

    #[test]
    fn test_diffusion_adjustment() {
        let tau = 1e-9;
        let delta = 2.5e-10;
        let result = diffusion_adjustment(tau, delta);
        let expected = delta.powi(2) / (6.0 * tau);
        assert_abs_diff_eq!(result, expected, epsilon = 1e-30);
    }

    // --- Local maximum finder tests ---

    #[test]
    fn test_local_maximum_finder_simple() {
        let data = vec![1.0, 2.0, 5.0, 3.0, 1.0];
        let result = local_maximum_finder(data, 0, 1);
        assert_eq!(result, 2);
    }

    #[test]
    fn test_local_maximum_finder_no_peak() {
        let data = vec![1.0, 2.0, 3.0, 4.0, 5.0];
        let result = local_maximum_finder(data, 0, 1);
        assert_eq!(result, 1);
    }

    #[test]
    fn test_local_maximum_finder_plateau() {
        let data = vec![1.0, 5.0, 5.0, 5.0, 1.0];
        let result = local_maximum_finder(data, 0, 1);
        assert_eq!(result, 1);
    }

    #[test]
    fn test_slope_standard_error_matches_textbook() {
        // y = 2x + noise; OLS slope 1.9, SE from the residuals by hand
        let x = vec![0.0, 1.0, 2.0, 3.0];
        let y = vec![0.1, 1.9, 4.1, 5.8];
        let (slope, intercept) = linreg(&x, &y);
        let se = slope_standard_error(&x, &y, slope, intercept);
        let res: f64 = x.iter().zip(y.iter()).map(|(a, b)| (b - slope * a - intercept).powi(2)).sum();
        assert_abs_diff_eq!(se, (res / 2.0 / 5.0).sqrt(), epsilon = 1e-12);
        assert_abs_diff_eq!(slope_standard_error(&x, &[0.0, 2.0, 4.0, 6.0], 2.0, 0.0), 0.0, epsilon = 1e-12);
        assert!(slope_standard_error(&x[..2], &y[..2], slope, intercept).is_nan());
    }

    #[test]
    fn test_diff_calculator_min_time_and_error() {
        // MSD = 4 t for t >= 10, a much steeper non-diffusive part before
        let time: Vec<f64> = (1..=60).map(f64::from).collect();
        let msd: Vec<f64> = time.iter().map(|&t| if t < 10.0 { t * t * 0.4 } else { 4.0 * t }).collect();
        let (d, d_err, t_fit, _) = diff_calculator(time.clone(), msd.clone(), 0.0, 5, 30, 0.05, 0.0, 10.0);
        assert_abs_diff_eq!(d, 4.0, epsilon = 1e-9);
        assert!(d_err.abs() < 1e-9);
        assert!(t_fit[0] >= 10.0);
        let (d, d_err, t_fit, fit) = diff_calculator(time, msd, 0.0, 5, 30, 0.05, 0.0, 1e9);
        assert!(d.is_nan() && d_err.is_nan() && t_fit.is_empty() && fit.is_empty());
    }
}
