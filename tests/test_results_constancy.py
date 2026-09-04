"""System test: Verify postprocessed results file remains constant."""
import pathlib
import pandas as pd


def test_postprocessed_csv_unchanged():
    """Verify tests/postprocessed.csv matches the reference in examples/data."""
    test_file = pathlib.Path("tests/postprocessed.csv")
    reference_file = pathlib.Path("examples/data/postprocessed.csv")
    
    with open(reference_file, "rb") as f:
        expected = f.read()
    with open(test_file, "rb") as f:
        actual = f.read()
    
    assert actual == expected, (
        f"postprocessed.csv differs from reference!\n"
        f"Update {reference_file} if this change is intentional."
    )


def test_postprocessed_csv_structure():
    """Verify CSV has expected structure."""
    df = pd.read_csv("tests/postprocessed.csv")
    assert len(df) > 0, "CSV file is empty"
    assert "Volume/[m^3]" in df.columns, "Missing 'Time' column"
