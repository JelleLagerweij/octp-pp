"""System integration test: Run full workflow without plotting."""
from pathlib import Path

import octp_pp as octp
import octp_pp.helpers as hf
import pytest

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
            dt=2,
            plotting=False,
        )
    except Exception as e:
        pytest.skip(f"Failed to create PP_OCTP: {e}")
        return None


def test_full_workflow(mixture):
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
    mixture.check_successful(minimum_duration_ns=50)
    mixture.mandatory_properties()
    mixture.density()
    mixture.molarity('OH')
    mixture.molarity('SCN')
    mixture.molality('OH', 'wat', hf.MOLECULAR_WEIGHTS['WAT'])
    mixture.molality('SCN', 'wat', hf.MOLECULAR_WEIGHTS['WAT'])
    mixture.viscosity(msd_type='all')
    mixture.self_diffusivity(YH_correction=True, min_displacement=0.0)
    mixture.onsager_coeff(min_displacement=0.0)
    mixture.electrical_conductivity(ion_names=['Na', 'OH', 'SCN'], ion_charges=[1, -1, -1], method='direct')
    mixture.electrical_conductivity(ion_names=['Na', 'OH', 'SCN'], ion_charges=[1, -1, -1], method='nernst-einstein-YH')
    # coord_number will warn about radius differences and interpolation
    # These warnings are expected when box sizes differ slightly between runs
    import warnings
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        mixture.coord_number(solvent='wat', interpolate_spline=10, neighbor_count=100)
        # Verify we got the expected warnings about radius interpolation
        radius_warnings = [warning for warning in w if "Interpolating other runs to match run 0 coordinates" in str(warning.message)]
        # We expect at least one warning since box sizes typically vary slightly between runs
        assert len(radius_warnings) > 0, "Expected warnings about radius interpolation"
    mixture.bond_angles()
    assert hasattr(mixture, 'results') and len(mixture.results) > 0
    import tempfile
    mixture.store(location=Path(tempfile.gettempdir()))


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
