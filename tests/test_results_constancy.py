"""System test: Verify postprocessed results file remains constant."""
from __future__ import annotations

import pathlib

import numpy as np
import pandas as pd


def test_postprocessed_csv_unchanged() -> None:
    """Verify tests/postprocessed.csv matches the reference in examples/data within numerical tolerance."""
    test_file: pathlib.Path = pathlib.Path("tests/postprocessed.csv")
    reference_file: pathlib.Path = pathlib.Path("examples/data/postprocessed.csv")
    
    # Read both files as DataFrames
    df_test: pd.DataFrame = pd.read_csv(test_file)
    df_ref: pd.DataFrame = pd.read_csv(reference_file)
    
    # Check that columns match
    test_cols: set[str] = set(df_test.columns)
    ref_cols: set[str] = set(df_ref.columns)
    missing_in_test: set[str] = ref_cols - test_cols
    missing_in_ref: set[str] = test_cols - ref_cols
    
    if missing_in_test or missing_in_ref:
        error_msg: str = "Column mismatch between test and reference:\n"
        if missing_in_test:
            error_msg += f"  Missing in test (present in reference): {sorted(missing_in_test)}\n"
        if missing_in_ref:
            error_msg += f"  Missing in reference (present in test): {sorted(missing_in_ref)}\n"
        error_msg += f"Update {reference_file} if this change is intentional."
        assert False, error_msg
    
    # Check number of rows
    assert len(df_test) == len(df_ref), \
        f"Row count mismatch: test has {len(df_test)}, reference has {len(df_ref)}"
    
    # Compare numeric values with tolerance
    # Skip 'Legend' column (string)
    numeric_cols: list[str] = [col for col in df_test.columns if col != "Legend"]
    
    failing_properties: list[dict[str, object]] = []
    for col in numeric_cols:
        test_vals: np.ndarray = df_test[col].to_numpy(dtype=float, na_value=np.nan)
        ref_vals: np.ndarray = df_ref[col].to_numpy(dtype=float, na_value=np.nan)
        
        # Use np.isclose with only relative tolerance (no absolute limit)
        # This is more appropriate for molecular simulation properties that can be very small
        close_mask: np.ndarray = np.isclose(
            test_vals, ref_vals,
            rtol=1e-10,  # Relative tolerance only
            atol=0.0,     # No absolute tolerance
            equal_nan=True
        )
        
        if not np.all(close_mask):
            # Get indices where they differ
            diff_indices: np.ndarray = np.where(~close_mask)[0]
            for idx_int in diff_indices:
                idx: int = int(idx_int)
                test_val: float = float(test_vals[idx])
                ref_val: float = float(ref_vals[idx])
                diff: float = test_val - ref_val
                rel_diff: float = diff / ref_val if ref_val != 0 else diff
                failing_properties.append({
                    'property': col,
                    'row': int(df_test.index[idx]),
                    'reference': ref_val,
                    'test': test_val,
                    'absolute_difference': diff,
                    'relative_difference': rel_diff
                })
    
    if failing_properties:
        error_msg: str = "postprocessed.csv differs from reference!\n\nFailing properties:\n"
        for fp in failing_properties:
            error_msg += (f"  {fp['property']} (row {fp['row']}): "
                        f"ref={fp['reference']:.15e}, test={fp['test']:.15e}, "
                        f"abs_diff={fp['absolute_difference']:.15e}, "
                        f"rel_diff={fp['relative_difference']:.15e}\n")
        error_msg += f"\nUpdate {reference_file} if this change is intentional."
        assert False, error_msg


def test_postprocessed_csv_structure():
    """Verify CSV has expected structure."""
    df = pd.read_csv("tests/postprocessed.csv")
    assert len(df) > 0, "CSV file is empty"
    assert "Volume/[m^3]" in df.columns, "Missing 'Time' column"
