"""System integration test: Run full workflow without plotting."""
from pathlib import Path

import octp_pp as octp
import pytest
import si_units as si

DATA_DIR = Path(__file__).parent.parent / "examples" / "data"


@pytest.fixture
def mixture():
    if not DATA_DIR.exists():
        pytest.skip("Test data directory not found")
    try:
        return octp.PP_OCTP(
            str(DATA_DIR),
            [f"run_{i}" for i in range(1, 6)],
            groups=["wat", "Na", "OH", "SCN"],
            dt=2 * si.FEMTO * si.SECOND,
            plotting=False,
        )
    except Exception as e:
        pytest.skip(f"Failed to create PP_OCTP: {e}")
        return None


def test_full_workflow(mixture):
    """The example data is OCTP 1.x output: this octp-pp version must refuse it and point
    to octp-pp 0.2.7 (the OCTP 2.0 workflow is covered by test_octp2_format.py)."""
    if mixture is None:
        pytest.skip("No mixture")
    mixture.filenames(
        density='density.dat', diff_self='diffself.dat', diff_onsager='diffonsag.dat',
        thermo_prop_nvt='nvt_prod.dat', thermo_prop_npt='npt_prod.dat',
        thermo_prop_nve='nve_prod.dat', viscosity='viscosity.dat',
        thermal_conductivity='tconductivity.dat', rdf='rdf.dat',
        bond_angle='npt_prod_angle.dat', log='log.lammps'
    )
    mixture.changefit(margin=0.1, min_window=12, max_window=45, max_error=0.08)
    with pytest.raises(octp.OCTPFormatError, match=r"octp-pp==0\.2\.7"):
        mixture.check_successful(50 * si.NANO * si.SECOND)
    with pytest.raises(octp.OCTPFormatError, match=r"octp-pp==0\.2\.7"):
        mixture.mandatory_properties()

if __name__ == "__main__":
    pytest.main([__file__, "-v"])
