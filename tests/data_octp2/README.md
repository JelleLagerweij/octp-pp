# OCTP 2.0 test fixtures

Short (1000-step) test outputs of the OCTP 2.0 plugins, used by `tests/test_octp2_format.py`:

- `lammps_real/`: LAMMPS `ordern/*` fixes, water-methanol (250 + 250 molecules), `units real`;
  per-molecule MSDs (`#MSD_DIVIDED_BY`). `log.txt` is the LAMMPS log.
- `lammps_real_undivided/`: the same trajectory written by an intermediate OCTP 2.0 build
  without the division by N (header present, no `#MSD_DIVIDED_BY`).
- `gromacs/`: GROMACS Order-n module, water + NaCl (384 + 12 + 12); `md_log.txt` is the md.log.

`nvt_prod.dat` files are synthetic constant-temperature thermo files. The runs are far too short
for physical transport properties; the tests only check parsing, normalisation and units.
