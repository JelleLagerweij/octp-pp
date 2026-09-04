"""System test: Verify postprocessed results file remains constant."""
import hashlib
import pandas as pd

# Expected SHA256 hash of the known-good postprocessed.csv
EXPECTED_HASH = "70d56a02e6ef838b8528195627de495d1bae7daae3991baaff0f3644ee31251d"


def test_postprocessed_csv_unchanged():
    """Verify the postprocessed CSV file has not been modified."""
    with open("tests/postprocessed.csv", "rb") as f:
        content = f.read()
    
    actual_hash = hashlib.sha256(content).hexdigest()
    assert actual_hash == EXPECTED_HASH, (
        f"postprocessed.csv has changed!\n"
        f"Expected: {EXPECTED_HASH}\n"
        f"Actual:   {actual_hash}\n"
        f"Update EXPECTED_HASH in tests/test_results_constancy.py if this change is intentional."
    )


def test_postprocessed_csv_structure():
    """Verify CSV has expected structure."""
    df = pd.read_csv("tests/postprocessed.csv")
    assert len(df) > 0, "CSV file is empty"
    assert "Volume/[m^3]" in df.columns, "Missing 'Time' column"
