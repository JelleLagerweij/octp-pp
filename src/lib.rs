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
    Ok(())
}
