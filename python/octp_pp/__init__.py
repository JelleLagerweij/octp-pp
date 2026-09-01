"""octp_pp — OCTP LAMMPS post-processing with a Rust core and Plotly visualisation."""

from __future__ import annotations

from pathlib import Path
from typing import Union

import numpy as np
import pandas as pd
import scipy.constants as co
import scipy.integrate as inter
import uncertainties as unc
from plotly.subplots import make_subplots
import plotly.graph_objects as go
import warnings

from . import _octp_pp as _core  # type: ignore[import-untyped]
from .helpers import export_constants, load_constants

# ─── colour helpers (matches matplotlib tab10) ───────────────────────────────

_TAB10 = [
    "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd",
    "#8c564b", "#e377c2", "#7f7f7f", "#bcbd22", "#17becf",
]


def _color(i: int) -> str:
    return _TAB10[i % len(_TAB10)]


# Suppress specific uncertainties warnings about zero std.
# These are expected when only one run is successful.
warnings.filterwarnings(
    "ignore",
    message=r"Using UFloat objects with std_dev==0 may give unexpected results\.",
    category=UserWarning,
    module=r"uncertainties\.core",
)


# ─── main class ──────────────────────────────────────────────────────────────

class PP_OCTP:
    """Post-process OCTP output files and average over multiple parallel runs.

    Parameters
    ----------
    folder:
        Root directory that contains the per-run sub-folders.
    f_runs:
        List of sub-folder names, e.g. ``['run_1', 'run_2', …]``.
    groups:
        OCTP group names in any order, e.g. ``['wat', 'Na', 'OH', 'SCN']``.
    dt:
        Timestep (fs).  Converts LAMMPS step numbers to physical time.
    plotting:
        When ``True`` every method that supports it will create and display
        an interactive Plotly figure.
    figures:
        Optional shared figure dictionary.  Pass the same dict to multiple
        ``PP_OCTP`` instances so that their traces are accumulated into the
        same Plotly figures — replicating the matplotlib global-figure
        behaviour of the original class.  If omitted a fresh dict is created
        for this instance.
    """

    def __init__(
        self,
        folder: str | Path,
        f_runs: list[str],
        groups: list[str],
        dt: float = 1.0,
        plotting: bool = False,
        figures: dict | None = None,
    ) -> None:
        self.f_folder = Path(folder)
        self.f_runs = list(f_runs)
        self.f_file = [self.f_folder / run for run in self.f_runs]

        self.filenames()
        self.changefit()
        self.groups = list(groups)
        self.plotting = plotting
        self.dt = dt

        self.results = pd.DataFrame()
        self.results["Legend"] = ["Mean", "std", "# success"]

        self.mandatory_ran = False

        # Shared or private figure registry.  Pass the same dict to multiple
        # instances to accumulate traces across materials (mirrors matplotlib's
        # global plt.figure('name') behaviour).
        self.figures: dict[str, go.Figure] = {} if figures is None else figures

    # ── configuration ────────────────────────────────────────────────────────

    def filenames(
        self,
        volume: str | Path | None = "volume.dat",
        density: str | Path | None = "density.dat",
        thermo_prop: str | Path | None = "nvt_prod.dat",
        Diff_self: str | Path | None = "selfdiffusivity.dat",
        Diff_Onsag: str | Path | None = "onsagercoefficient.dat",
        viscosity: str | Path | None = "viscosity.dat",
        T_conduc: str | Path | None = "thermconductivity.dat",
        rdf: str | Path | None = "rdf.dat",
        bond_angle: str | Path | None = "bond_angle.dat",
        log: str | Path | None = "log.lammps",
    ) -> None:
        """Set (or reset to default) the output-file names used by each method."""
        self.f_V = Path(volume if volume is not None else "volume.dat")
        self.f_density = Path(density if density is not None else "density.dat")
        self.f_thermo_prop = Path(thermo_prop if thermo_prop is not None else "nvt_prod.dat")
        self.f_Ds = Path(Diff_self if Diff_self is not None else "selfdiffusivity.dat")
        self.f_DO = Path(Diff_Onsag if Diff_Onsag is not None else "onsagercoefficient.dat")
        self.f_visc = Path(viscosity if viscosity is not None else "viscosity.dat")
        self.f_conT = Path(T_conduc if T_conduc is not None else "thermconductivity.dat")
        self.f_rdf = Path(rdf if rdf is not None else "rdf.dat")
        self.f_bond_angle = Path(bond_angle if bond_angle is not None else "bond_angle.dat")
        self.f_log = Path(log if log is not None else "log.lammps")

    def changefit(
        self,
        margin: float = 0.1,
        Minc: int = 15,
        Mmax: int = 40,
        er_max: float = 0.05,
    ) -> None:
        """Adjust fitting parameters used by :meth:`diff_calculator`."""
        self.margin = margin
        self.Minc = Minc
        self.Mmax = Mmax
        self.er_max = er_max

    # ── internal figure helpers ───────────────────────────────────────────────

    def _get_fig(self, name: str) -> go.Figure:
        if name not in self.figures:
            self.figures[name] = go.Figure()
        return self.figures[name]

    def _show(self, name: str) -> None:
        if name in self.figures:
            self.figures[name].show()

    # ── pre-flight check ──────────────────────────────────────────────────────

    def check_succesfull(self, T_min: float) -> None:
        """Drop runs whose production phase is shorter than *T_min* ns."""
        good = []
        for i, run in enumerate(self.f_runs):
            data = _core.parse_thermoprop(str(self.f_file[i] / self.f_thermo_prop))
            t = np.array(data["TimeStep"]) * self.dt
            if t[-1] > T_min * 1e6:
                good.append(run)
        print(len(good), "statistically successful runs for", self.f_folder)
        self.f_runs = good
        self.f_file = [self.f_folder / run for run in self.f_runs]

    # ── mandatory properties ──────────────────────────────────────────────────

    def mandatory_properties(self) -> None:
        """Compute volume, box size, temperature, and particle counts.

        This is called automatically by every optional method if it has not
        yet been run.
        """
        # Volume and box size
        V = np.array([
            _core.parse_volume_density(str(self.f_file[i] / self.f_V)) * 1e-30
            for i in range(len(self.f_file))
        ])
        L = V ** (1 / 3)
        self.V = V
        self.L = L
        self.results["Volume/[m^3]"] = self.repacking_results(V)
        self.results["Box size/[m]"] = self.repacking_results(L)

        # Temperature
        T = np.zeros(len(self.f_file))
        for i in range(len(self.f_file)):
            data = _core.parse_thermoprop(str(self.f_file[i] / self.f_thermo_prop))
            T_i = np.array(data["c_T"])
            T[i] = float(np.mean(T_i))

            if self.plotting:
                t = np.array(data["TimeStep"]) * self.dt
                fig = self._get_fig("temperature")
                fig.add_trace(go.Scatter(
                    x=t, y=T_i,
                    name=self.f_runs[i],
                    line=dict(color=_color(i)),
                ))

        if self.plotting:
            fig = self._get_fig("temperature")
            fig.update_layout(
                title="temperature",
                xaxis_title="time (fs)",
                yaxis_title="temperature (K)",
            )
            self._show("temperature")

        self.T = T
        self.results["Temperature/[K]"] = [float(np.mean(T)), float(np.std(T)), len(self.f_file)]

        # Particle counts from first run's log file
        N_per_group = np.zeros(len(self.groups))
        for i, group in enumerate(self.groups):
            N_per_group[i] = _core.read_group_count(str(self.f_file[0] / self.f_log), group)
        self.N_per_group = N_per_group
        self.N_tot = float(np.sum(N_per_group))

        for i, group in enumerate(self.groups):
            self.results["Number of " + group] = [N_per_group[i], 0, len(self.f_file)]

        self.mandatory_ran = True

    # ── convenience wrapper kept for backward compatibility ───────────────────

    def read_thermoprop(self, filename: str | Path, property: str) -> np.ndarray:
        data = _core.parse_thermoprop(str(filename))
        if property not in data:
            raise KeyError(f"Property '{property}' not in '{filename}'")
        return np.array(data[property])

    # ── optional scalar/time-series properties ────────────────────────────────

    def pressure(
        self,
        plotting: bool = False,
        mov_ave: int | None = None,
    ) -> None:
        """Compute average pressure (Pa) over the production run."""
        if not self.mandatory_ran:
            self.mandatory_properties()

        p_l = []
        for i in range(len(self.f_file)):
            data = _core.parse_thermoprop(str(self.f_file[i] / self.f_thermo_prop))
            p_i = np.array(data["c_P"]) * co.atm
            p_l.append(float(np.mean(p_i)))

            if self.plotting or plotting:
                t = np.array(data["TimeStep"]) * self.dt
                p_plot = (
                    pd.DataFrame(p_i).ewm(span=mov_ave).mean().values.flatten()
                    if mov_ave is not None else p_i
                )
                fig = self._get_fig("pressure")
                fig.add_trace(go.Scatter(
                    x=t, y=p_plot * 1e-5,
                    name=f"{self.f_runs[i]}, p_ave={p_l[-1]*1e-5:.2f} bar",
                    line=dict(color=_color(i)),
                ))

        if self.plotting or plotting:
            fig = self._get_fig("pressure")
            fig.update_layout(
                title="pressure",
                xaxis_title="time (fs)",
                yaxis_title="pressure (bar)",
            )
            self._show("pressure")

        self.results["Pressure/[Pa]"] = [
            float(np.mean(p_l)), float(np.std(p_l)), len(self.f_file)
        ]

    def tot_energy(
        self,
        plotting: bool = False,
        mov_ave: int | None = None,
        unit_conversion: float = 4.184,
    ) -> None:
        """Compute average total energy (kJ)."""
        if not self.mandatory_ran:
            self.mandatory_properties()

        fact = unit_conversion
        E_l = []
        for i in range(len(self.f_file)):
            data = _core.parse_thermoprop(str(self.f_file[i] / self.f_thermo_prop))
            E_i = np.array(data["v_TotEn"])
            E_l.append(float(np.mean(E_i)))

            if self.plotting or plotting:
                t = np.array(data["TimeStep"]) * self.dt
                E_plot = (
                    pd.DataFrame(E_i).ewm(span=mov_ave).mean().values.flatten() * fact
                    if mov_ave is not None else E_i * fact
                )
                fig = self._get_fig("total energy")
                fig.add_trace(go.Scatter(
                    x=t, y=E_plot,
                    name=self.f_runs[i],
                    line=dict(color=_color(i)),
                ))

        if self.plotting or plotting:
            fig = self._get_fig("total energy")
            fig.update_layout(
                title="total energy",
                xaxis_title="time (fs)",
                yaxis_title="total energy (kJ)",
            )
            self._show("total energy")

        self.results["Tot Energy/[kJ]"] = [
            float(np.mean(E_l)), float(np.std(E_l)), len(self.f_file)
        ]

    def pot_energy(
        self,
        plotting: bool = False,
        mov_ave: int | None = None,
        unit_conversion: float = 4.184,
    ) -> None:
        """Compute average potential energy (kJ)."""
        if not self.mandatory_ran:
            self.mandatory_properties()

        fact = unit_conversion
        E_l = []
        for i in range(len(self.f_file)):
            data = _core.parse_thermoprop(str(self.f_file[i] / self.f_thermo_prop))
            E_i = np.array(data["v_PotEn"])
            E_l.append(float(np.mean(E_i) * fact))

            if self.plotting or plotting:
                t = np.array(data["TimeStep"]) * self.dt
                E_plot = (
                    pd.DataFrame(E_i).ewm(span=mov_ave).mean().values.flatten() * fact
                    if mov_ave is not None else E_i * fact
                )
                fig = self._get_fig("potential energy")
                fig.add_trace(go.Scatter(
                    x=t, y=E_plot,
                    name=self.f_runs[i],
                    line=dict(color=_color(i)),
                ))

        if self.plotting or plotting:
            fig = self._get_fig("potential energy")
            fig.update_layout(
                title="potential energy",
                xaxis_title="time (fs)",
                yaxis_title="potential energy (kJ)",
            )
            self._show("potential energy")

        self.results["Potential Energy/[kJ]"] = [
            float(np.mean(E_l)), float(np.std(E_l)), len(self.f_file)
        ]

    def density(self) -> None:
        """Compute average density (kg/m³) from the NPT ensemble."""
        if not self.mandatory_ran:
            self.mandatory_properties()

        rho = [
            _core.parse_volume_density(str(self.f_file[i] / self.f_density)) * 1000.0
            for i in range(len(self.f_file))
        ]
        self.results["Density/[kg/m^3]"] = [
            float(np.mean(rho)), float(np.std(rho)), len(self.f_file)
        ]

    def molarity(self, group: str) -> None:
        """Compute molarity of *group* in mol/l_solution."""
        if not self.mandatory_ran:
            self.mandatory_properties()

        idx = self.groups.index(group)
        N = self.N_per_group[idx]
        M = (N / co.N_A) / (self.V * 1000.0)
        self.results[f"Molarity {group}/[mol/l]"] = [
            float(np.mean(M)), float(np.std(M)), len(self.f_file)
        ]

    def molality(self, group: str, group_solvent: str, u_solvent: float) -> None:
        """Compute molality of *group* in mol/kg_solvent."""
        if not self.mandatory_ran:
            self.mandatory_properties()

        idx = self.groups.index(group)
        N = self.N_per_group[idx]
        idx_s = self.groups.index(group_solvent)
        N_solv = self.N_per_group[idx_s]
        m = N / (N_solv * (u_solvent / 1000.0))
        self.results[f"Molality {group}/[mol/kg]"] = [float(m), 0, len(self.f_file)]

    # ── structural properties ─────────────────────────────────────────────────

    def coord_number(
        self,
        solvent: str = "wat",
        plotting: bool = False,
        mov_ave: int | None = None,
        n_maxi: int = 3,
    ) -> None:
        """Compute the coordination number for each group around *solvent*."""
        if not self.mandatory_ran:
            self.mandatory_properties()

        if solvent not in self.groups:
            raise ValueError(f"Solvent '{solvent}' not in groups: {self.groups}")

        for i, group in enumerate(self.groups):
            fig_name = f"RDF {group}-{solvent}"

            coord_pos = np.zeros(len(self.f_file))
            coord_val = np.zeros(len(self.f_file))

            if (self.plotting or plotting) and fig_name not in self.figures:
                self.figures[fig_name] = make_subplots(
                    specs=[[{"secondary_y": True}]]
                )
                self.figures[fig_name].update_layout(
                    title=fig_name,
                    xaxis_title="Radius (Å)",
                )
                self.figures[fig_name].update_yaxes(
                    title_text="g(r)", secondary_y=False
                )
                self.figures[fig_name].update_yaxes(
                    title_text="Coordination Number", secondary_y=True
                )

            for k in range(len(self.f_file)):
                data = _core.parse_octp_file(str(self.f_file[k] / self.f_rdf))
                r = np.array(data["Radius"])

                key = f"rdf__{group}_{solvent}"
                alt = f"rdf__{solvent}_{group}"
                if key in data:
                    gr = np.array(data[key])
                elif alt in data:
                    gr = np.array(data[alt])
                else:
                    raise KeyError(f"RDF column not found for {group}-{solvent}")

                num_dens = self.N_per_group[self.groups.index(solvent)] / (self.V[k] * 1e30)

                if mov_ave is not None:
                    gr = pd.DataFrame(gr).ewm(span=mov_ave).mean().values.flatten()

                coord_run = 4.0 * np.pi * num_dens * inter.cumulative_simpson(
                    r ** 2 * gr, x=r
                )

                r_min_search = int(np.argmin(np.abs(r - 0.8)))
                start = _core.local_maximum_finder(gr.tolist(), r_min_search, n_maxi)
                stop = _core.local_maximum_finder(gr.tolist(), start, n_maxi)

                imin = start + int(np.argmin(gr[start:stop]))
                coord_pos[k] = r[imin]
                coord_val[k] = coord_run[imin]

                if self.plotting or plotting:
                    fig = self.figures[fig_name]
                    fig.add_trace(
                        go.Scatter(x=r, y=gr, name=self.f_runs[k],
                                   line=dict(color=_color(k))),
                        secondary_y=False,
                    )
                    fig.add_trace(
                        go.Scatter(x=r[:-1], y=coord_run, name=self.f_runs[k],
                                   showlegend=False, line=dict(color=_color(k))),
                        secondary_y=True,
                    )

            pos_rep = self.repacking_results(coord_pos)
            val_rep = self.repacking_results(coord_val)

            self.results[f"Coord Number location {group}-{solvent} in m"] = [
                pos_rep[0] * 1e-10, pos_rep[1] * 1e-10, len(self.f_file)
            ]
            self.results[f"Coord Number value {group}-{solvent}"] = val_rep

            if self.plotting or plotting:
                fig = self.figures[fig_name]
                fig.add_trace(
                    go.Scatter(
                        x=[pos_rep[0]], y=[val_rep[0]],
                        error_x=dict(value=pos_rep[1], visible=True),
                        error_y=dict(value=val_rep[1], visible=True),
                        mode="markers",
                        marker=dict(color="red", size=10),
                        name="Mean ± std",
                    ),
                    secondary_y=True,
                )
                fig.update_xaxes(range=[2, 8])
                fig.update_yaxes(range=[0, None], secondary_y=False)
                fig.update_yaxes(range=[0, None], secondary_y=True)
                self._show(fig_name)

    def bond_angles(
        self,
        start: float = 0.0,
        stop: float = 180.0,
        plotting: bool = False,
        mov_ave: int | None = None,
    ) -> None:
        """Plot and store bond-angle distributions."""
        if not self.mandatory_ran:
            self.mandatory_properties()

        for i in range(len(self.f_file)):
            data = _core.parse_bond_angle(str(self.f_file[i] / self.f_bond_angle))
            angle = np.array(data["Coord"])
            prob = np.array(data["Count/Total"])

            if mov_ave is not None:
                prob = pd.DataFrame(prob).ewm(span=mov_ave).mean().values.flatten()

            if self.plotting or plotting:
                fig = self._get_fig("bond angles")
                fig.add_trace(go.Scatter(
                    x=angle, y=prob,
                    name=self.f_runs[i],
                    line=dict(color=_color(i)),
                ))

        if self.plotting or plotting:
            fig = self._get_fig("bond angles")
            fig.update_layout(
                title="bond angles",
                xaxis_title="angle (degrees)",
                yaxis_title="Probability",
                xaxis=dict(range=[start, stop]),
            )
            self._show("bond angles")

    # ── transport properties ──────────────────────────────────────────────────

    def viscosity(self, plotting: bool = False, msd_type: str = "all") -> None:
        """Compute viscosity (Pa·s) using specified MSD type.
        
        Args:
            plotting: Whether to generate plots
            msd_type: Type of MSD to use. Options: MSD_xx, MSD_yy, MSD_zz, MSD_xy, 
                     MSD_xz, MSD_yz, MSD_off, MSD_all, MSD_all2, MSD_bulkvisc
                     Default: 'all'
        """
        if not self.mandatory_ran:
            self.mandatory_properties()

        visc = np.zeros(len(self.f_file))

        for i in range(len(self.f_file)):
            data = _core.parse_octp_file(str(self.f_file[i] / self.f_visc))
            t = np.array(data["Time"])
            fact = 1e-3 * 1.01325e-7 / self.T[i]

            msd_key = msd_type
            if not msd_key.startswith("MSD_"):
                msd_key = f"MSD_{msd_key}"
            
            msd_data = np.array(data[msd_key])
            D, t_fit, fit = self.diff_calculator(t, msd_data)
            visc[i] = D * fact

            if self.plotting or plotting:
                fig = self._get_fig(f"viscosity {msd_type}")
                fig.add_trace(go.Scatter(
                    x=t, y=np.abs(msd_data) * fact,
                    mode="markers", name=self.f_runs[i],
                    marker=dict(color=_color(i), size=4),
                ))
                fig.add_trace(go.Scatter(
                    x=t_fit, y=fit * fact,
                    mode="lines", showlegend=False,
                    line=dict(color=_color(i), dash="dot"),
                ))

        if self.plotting or plotting:
            fig = self._get_fig(f"viscosity {msd_type}")
            fig.update_layout(
                title=f"viscosity {msd_type}",
                xaxis_title="time (fs)",
                yaxis_title="MSD pressure fluctuations (Pa·s·fs)",
                xaxis_type="log",
                yaxis_type="log",
            )
            self._show(f"viscosity {msd_type}")

        self.visc = visc
        self.results[f"Viscosity {msd_type}/[Pa*s]"] = self.repacking_results(visc)

    def thermal_conductivity(self, plotting: bool = False) -> None:
        """Compute thermal conductivity (W/(m·K))."""
        if not self.mandatory_ran:
            self.mandatory_properties()

        T_con = np.zeros(len(self.f_file))

        for i in range(len(self.f_file)):
            data = _core.parse_octp_file(str(self.f_file[i] / self.f_conT))
            t = np.array(data["Time"])
            msd_all = np.array(data["MSD_all"])
            fact = 6.9477e4 / (self.T[i] ** 2)

            D, t_fit, fit = self.diff_calculator(t, msd_all)
            T_con[i] = D * fact

            if self.plotting or plotting:
                fig = self._get_fig("thermal conductivity")
                fig.add_trace(go.Scatter(
                    x=t, y=np.abs(msd_all) * fact,
                    mode="markers", name=self.f_runs[i],
                    marker=dict(color=_color(i), size=4),
                ))
                fig.add_trace(go.Scatter(
                    x=t_fit, y=fit * fact,
                    mode="lines", showlegend=False,
                    line=dict(color=_color(i), dash="dot"),
                ))

        if self.plotting or plotting:
            fig = self._get_fig("thermal conductivity")
            fig.update_layout(
                title="thermal conductivity",
                xaxis_title="time (fs)",
                yaxis_title="MSD heat flux fluctuations (W·fs/m/K)",
                xaxis_type="log",
                yaxis_type="log",
            )
            self._show("thermal conductivity")

        self.results["Thermal conductivity/[W/(m*K)]"] = self.repacking_results(T_con)

    def self_diffusivity(
        self,
        YH_correction: bool = False,
        box_size_check: bool = False,
        plotting: bool = False,
    ) -> None:
        """Compute self-diffusion coefficients (m²/s) for every group."""
        if not self.mandatory_ran:
            self.mandatory_properties()

        D_YH = np.zeros(len(self.f_file))
        if YH_correction:
            if not hasattr(self, "visc"):
                self.viscosity()
            xi = 2.837297
            D_YH = xi * co.k * self.T / (6.0 * np.pi * self.visc * self.L)

        A2m = 1e-10
        fs2s = 1e-15

        for j, group in enumerate(self.groups):
            N = self.N_per_group[j]
            D_s = np.zeros(len(self.f_file))

            for i in range(len(self.f_file)):
                data = _core.parse_octp_file(str(self.f_file[i] / self.f_Ds))
                t = np.array(data["Time"])
                selfdif = np.array(data[f"MSD__{group}"])

                length = self.L[i] / A2m if box_size_check else 0.0
                fact = A2m ** 2 / (N * fs2s)
                D, t_fit, fit = self.diff_calculator(t, selfdif, m=length)
                D_s[i] = D * fact + D_YH[i]

                if self.plotting or plotting:
                    fig_name = f"D_self {group}"
                    fig = self._get_fig(fig_name)
                    fig.add_trace(go.Scatter(
                        x=t, y=selfdif * fact,
                        mode="markers", name=self.f_runs[i],
                        marker=dict(color=_color(i), size=4),
                    ))
                    fig.add_trace(go.Scatter(
                        x=t_fit, y=fit * fact,
                        mode="lines", showlegend=False,
                        line=dict(color=_color(i), dash="dot"),
                    ))

            if self.plotting or plotting:
                fig_name = f"D_self {group}"
                fig = self._get_fig(fig_name)
                fig.update_layout(
                    title=fig_name,
                    xaxis_title="time (fs)",
                    yaxis_title=f"msd {group} (m²)",
                    xaxis_type="log",
                    yaxis_type="log",
                )
                self._show(fig_name)

            label = (
                f"Self diffusivity YH_cor {group}/[m^2/s]"
                if YH_correction
                else f"Self diffusivity {group}/[m^2/s]"
            )
            self.results[label] = self.repacking_results(D_s)

    def onsager_coeff(
        self,
        box_size_check: bool = False,
        plotting: bool = False,
    ) -> None:
        """Compute Onsager coefficients (m²/s) for all group pairs."""
        if not self.mandatory_ran:
            self.mandatory_properties()

        N_tot = self.N_tot
        A2m = 1e-10
        fs2s = 1e-15

        for i, g1 in enumerate(self.groups):
            for jj in range(len(self.groups) - i):
                g2 = self.groups[i + jj]
                D_O = np.zeros(len(self.f_file))

                for k in range(len(self.f_file)):
                    data = _core.parse_octp_file(str(self.f_file[k] / self.f_DO))
                    t = np.array(data["Time"])

                    key = f"MSD__{g1}_{g2}"
                    alt = f"MSD__{g2}_{g1}"
                    if key in data:
                        diff = np.array(data[key])
                    elif alt in data:
                        diff = np.array(data[alt])
                    else:
                        raise KeyError(
                            f"Onsager column not found for {g1}-{g2}"
                        )

                    length = self.L[k] / A2m if box_size_check else 0.0
                    fact = A2m ** 2 / (N_tot * fs2s)
                    D, t_fit, fit = self.diff_calculator(t, diff, m=length)
                    D_O[k] = D * fact

                    if self.plotting or plotting:
                        fig_name = f"D_Onsag {g1} {g2}"
                        fig = self._get_fig(fig_name)
                        fig.add_trace(go.Scatter(
                            x=t, y=np.abs(diff) * fact,
                            mode="markers", name=self.f_runs[k],
                            marker=dict(color=_color(k), size=4),
                        ))
                        fig.add_trace(go.Scatter(
                            x=t_fit, y=fit * fact,
                            mode="lines", showlegend=False,
                            line=dict(color=_color(k), dash="dot"),
                        ))

                if self.plotting or plotting:
                    fig_name = f"D_Onsag {g1} {g2}"
                    fig = self._get_fig(fig_name)
                    fig.update_layout(
                        title=fig_name,
                        xaxis_title="time (fs)",
                        yaxis_title=f"msd {g1} {g2} (m²)",
                        xaxis_type="log",
                        yaxis_type="log",
                    )
                    self._show(fig_name)

                self.results[f"Onsager {g1}{g2}/[m^2/s]"] = self.repacking_results(D_O)

    # ── output ────────────────────────────────────────────────────────────────

    def store(
        self,
        location: str | Path | None = None,
        name: str = "postprocessed",
        for_excel: bool = False,
    ) -> None:
        """Save the results DataFrame to CSV (default) or Excel."""
        if location is None:
            location = self.f_folder
        else:
            location = Path(location)
        if for_excel:
            self.results.to_excel(str(location / f"{name}.xlsx"))
        else:
            self.results.to_csv(str(location / f"{name}.csv"), index=False)

    # ── core numerical methods ────────────────────────────────────────────────

    def diff_calculator(
        self,
        t: np.ndarray,
        msd_in: np.ndarray,
        m: float | None = None,
    ) -> tuple[float, np.ndarray, np.ndarray]:
        """Fit MSD data to extract a transport coefficient.

        Thin wrapper around the Rust implementation.  Optionally warns when
        the fitted MSD range is smaller than the simulation box (*m* is the
        box length in Angstrom, passed as ``box_size_check``).
        """
        D, t_fit, fit = _core.diff_calculator(
            t.tolist(), msd_in.tolist(),
            self.margin, self.Minc, self.Mmax, self.er_max,
        )
        if m is not None and not np.isnan(D):
            msd_range = abs(float(msd_in[len(t_fit) - 1]) - float(msd_in[0]))
            if msd_range < m ** 2:
                print(
                    "MSD fit is smaller than simulation box",
                    msd_range, "versus", m ** 2,
                )
        return D, np.array(t_fit), np.array(fit)

    def repacking_results(self, D_array: np.ndarray) -> list:
        """Return [nanmean, nanstd, n_finite] for an array of transport properties."""
        mean, std, n = _core.repacking_results(D_array.tolist())
        return [mean, std, n]


# ─── module-level helpers (mirror original API) ──────────────────────────────

def local_maximum_finder(data: np.ndarray, search_start: int, n_maxi: int) -> int:
    """Find the first local maximum in *data* starting from *search_start*."""
    return _core.local_maximum_finder(data.tolist(), search_start, n_maxi)


def read(datafile: str | Path, export: str) -> pd.DataFrame:
    """Read an OCTP MSD output file and return a DataFrame.

    The *export* argument is accepted for API compatibility but is unused
    (the Rust parser avoids temporary files entirely).
    """
    return pd.DataFrame(_core.parse_octp_file(str(datafile)))


def cond_NE(
    octp_obj: PP_OCTP,
    ion_names: list[str],
    ion_charges: list[float],
    YH_correction: bool = True,
) -> None:
    """Compute the Nernst–Einstein electrical conductivity (S/m)."""
    N = [octp_obj.N_per_group[octp_obj.groups.index(n)] for n in ion_names]
    V = unc.ufloat(
        octp_obj.results["Volume/[m^3]"][0],  # type: ignore[arg-type]
        octp_obj.results["Volume/[m^3]"][1],  # type: ignore[arg-type]
    )
    T = unc.ufloat(
        octp_obj.results["Temperature/[K]"][0],  # type: ignore[arg-type]
        octp_obj.results["Temperature/[K]"][1],  # type: ignore[arg-type]
    )
    cor = "YH_cor " if YH_correction else ""

    sigma = unc.ufloat(0, 0)
    for i, name in enumerate(ion_names):
        key = f"Self diffusivity {cor}{name}/[m^2/s]"
        Di = unc.ufloat(octp_obj.results[key][0], octp_obj.results[key][1])  # type: ignore[arg-type]
        sigma += Di * N[i] * (ion_charges[i] * co.e) ** 2 / (co.k * T * V)  # type: ignore[operator]

    octp_obj.results[f"E conduct NE{cor}/[S/m]"] = [
        sigma.n, sigma.s, len(octp_obj.f_runs)
    ]


def cond_Ons(
    octp_obj: PP_OCTP,
    ion_names: list[str],
    ion_charges: list[float],
) -> None:
    """Compute the Onsager electrical conductivity (S/m)."""
    N = sum(octp_obj.N_per_group)
    V = unc.ufloat(
        octp_obj.results["Volume/[m^3]"][0],  # type: ignore[arg-type]
        octp_obj.results["Volume/[m^3]"][1],  # type: ignore[arg-type]
    )
    T = unc.ufloat(
        octp_obj.results["Temperature/[K]"][0],  # type: ignore[arg-type]
        octp_obj.results["Temperature/[K]"][1],  # type: ignore[arg-type]
    )
    prefactor = co.e ** 2 * N / (co.k * T * V)  # type: ignore[operator]

    sigma = unc.ufloat(0, 0)
    for i, (name_i, z_i) in enumerate(zip(ion_names, ion_charges)):
        for j, (name_j, z_j) in enumerate(zip(ion_names, ion_charges)):
            if j < i:
                continue
            key = f"Onsager {name_i}{name_j}/[m^2/s]"
            alt = f"Onsager {name_j}{name_i}/[m^2/s]"
            if key in octp_obj.results.columns:
                row = octp_obj.results[key]
            elif alt in octp_obj.results.columns:
                row = octp_obj.results[alt]
            else:
                raise KeyError(f"Onsager coefficient not found: '{key}'")

            Ons = unc.ufloat(row[0], row[1])  # type: ignore[arg-type]
            sig = Ons * z_i * z_j * prefactor  # type: ignore[operator]
            label = f"sig {name_i}{name_j}/[S/m]"
            octp_obj.results[label] = [sig.n, sig.s, len(octp_obj.f_runs)]

            if i == j:
                sigma += sig  # type: ignore[operator]
            else:
                sigma += 2 * sig  # type: ignore[operator]

    octp_obj.results["E conduct Ons/[S/m]"] = [
        sigma.n, sigma.s, len(octp_obj.f_runs)
    ]


def biassed_random_walk(
    mixture: PP_OCTP,
    exp_data_file: str | Path,
    debug: bool = False,
) -> None:
    """Apply the biased random-walk (BRW) correction to a PP_OCTP result set.

    Reads experimental conductivity from *exp_data_file* (Excel), matches the
    closest molality entry, computes τ and the BRW diffusion/Onsager
    corrections, and writes the results back into ``mixture.results``.

    Physical constants (ION_CHARGES, Q_BACK, REACTION_SITES, DELTA_HOP) are
    read live from ``octp_pp.helpers`` each call, so any
    ``hf.load_constants(updates=…)`` override is respected automatically.
    """
    from . import helpers as _hf  # lazy: avoids circular import at module level

    molality_oh = mixture.results.get("Molality OH/[mol/kg]", [0.0])[0]
    try:
        molality_scn = mixture.results.get("Molality SCN/[mol/kg]", [0.0])[0]
    except (KeyError, TypeError):
        molality_scn = 0.0

    if molality_scn <= 0.0:
        df_exp = pd.read_excel(str(exp_data_file), sheet_name="Conductivity_Single_Component")
        exp_m_oh = pd.to_numeric(df_exp.iloc[6:15, 30], errors="coerce")
        exp_cond = df_exp.iloc[6:15, 32]
        exp_cond_unc = df_exp.iloc[6:15, 33]

        mol_oh_val = float(molality_oh)
        mask = (
            exp_m_oh.round(1) == round(mol_oh_val, 1)
            if mol_oh_val < 1.25
            else exp_m_oh.round(0) == float(round(mol_oh_val))
        )
        if not mask.any():
            if debug:
                print(f"No experimental match for m(OH)={mol_oh_val:.3g}")
            return

        idx = exp_m_oh[mask].index[0]
        sig_exp = unc.ufloat(exp_cond.loc[idx], exp_cond_unc.loc[idx])
        if debug:
            print(
                f"Matched m(OH)_sim={mol_oh_val:.3g}, "
                f"m(OH)_exp={float(exp_m_oh.loc[idx]):.3g}, "
                f"σ_exp={sig_exp:.4g} S/m"
            )
    else:
        df_exp = pd.read_excel(str(exp_data_file), sheet_name="Conductivity_Mixed_Component")
        exp_m_oh = pd.to_numeric(df_exp.iloc[5:49, 39], errors="coerce")
        exp_m_scn = pd.to_numeric(df_exp.iloc[5:49, 41], errors="coerce")
        exp_cond = pd.to_numeric(df_exp.iloc[5:49, 43], errors="coerce")
        exp_cond_unc = pd.to_numeric(df_exp.iloc[5:49, 44], errors="coerce")

        mol_oh_val = float(molality_oh)
        mol_scn_val = float(molality_scn)
        mask_oh = (
            exp_m_oh.round(1) == round(mol_oh_val, 1)
            if mol_oh_val < 1.25
            else exp_m_oh.round(0) == float(round(mol_oh_val))
        )
        mask_scn = (
            exp_m_scn.round(1) == round(mol_scn_val, 1)
            if mol_scn_val < 1.25
            else exp_m_scn.round(0) == float(round(mol_scn_val))
        )
        mask = mask_oh & mask_scn
        if not mask.any():
            if debug:
                print(
                    f"No experimental match for m(OH)={mol_oh_val:.3g}, "
                    f"m(SCN)={mol_scn_val:.3g}"
                )
            return

        idx = exp_m_oh[mask].index[0]
        sig_exp = unc.ufloat(exp_cond.loc[idx], exp_cond_unc.loc[idx])
        if debug:
            print(
                f"Matched m(OH)_sim={mol_oh_val:.3g}, "
                f"m(OH)_exp={float(exp_m_oh.loc[idx]):.3g}, "
                f"m(SCN)_sim={mol_scn_val:.3g}, "
                f"m(SCN)_exp={float(exp_m_scn.loc[idx]):.3g}, "
                f"σ_exp={sig_exp} S/m"
            )

    chemical_species = mixture.groups
    if "OH" in chemical_species:
        hopping_species = "OH"
    elif "H3O" in chemical_species:
        hopping_species = "H3O"
    else:
        raise ValueError("No hopping species (OH or H3O) found in groups")

    hopping_idx = chemical_species.index(hopping_species)
    N_hop = mixture.N_per_group[hopping_idx]
    hopping_charge = _hf.ION_CHARGES.get(hopping_species.upper(), 0)
    q = _hf.Q_BACK[hopping_species]
    n = _hf.REACTION_SITES[hopping_species]
    delta_hop = _hf.DELTA_HOP

    V = unc.ufloat(mixture.results["Volume/[m^3]"][0], mixture.results["Volume/[m^3]"][1])  # type: ignore[arg-type]
    T = unc.ufloat(mixture.results["Temperature/[K]"][0], mixture.results["Temperature/[K]"][1])  # type: ignore[arg-type]
    sig_cmd = unc.ufloat(
        mixture.results["E conduct Ons/[S/m]"][0],  # type: ignore[arg-type]
        mixture.results["E conduct Ons/[S/m]"][1],  # type: ignore[arg-type]
    )
    cor = "YH_cor "
    diff = unc.ufloat(
        mixture.results[f"Self diffusivity {cor}{hopping_species}/[m^2/s]"][0],  # type: ignore[arg-type]
        mixture.results[f"Self diffusivity {cor}{hopping_species}/[m^2/s]"][1],  # type: ignore[arg-type]
    )
    ons = unc.ufloat(
        mixture.results[f"Onsager {hopping_species}{hopping_species}/[m^2/s]"][0],  # type: ignore[arg-type]
        mixture.results[f"Onsager {hopping_species}{hopping_species}/[m^2/s]"][1],  # type: ignore[arg-type]
    )

    delta_sig = sig_exp - sig_cmd  # type: ignore[operator]
    ons_BRW  = co.k * T * V * delta_sig / (mixture.N_tot * co.e**2 * hopping_charge**2)  # type: ignore[operator]
    diff_BRW = co.k * T * V * delta_sig / (N_hop    * co.e**2 * hopping_charge**2)  # type: ignore[operator]
    bias = (n - n * q) / (n + n * q - 2)
    ion_lifetime_BRW = (
        bias * (delta_hop**2 / 6)
        * (N_hop * co.e**2 * hopping_charge**2)  # type: ignore[operator]
        / (co.k * T * V * delta_sig)  # type: ignore[operator]
    )

    nr = len(mixture.f_runs)
    mixture.results[f"lifetime {hopping_species}/[s]"]             = [ion_lifetime_BRW.n, ion_lifetime_BRW.s, nr]
    mixture.results[f"Ons BRW {hopping_species}/[m^2/s]"]          = [ons_BRW.n,          ons_BRW.s,          nr]
    mixture.results[f"Ons CBRW {hopping_species}/[m^2/s]"]         = [(ons + ons_BRW).n,  (ons + ons_BRW).s,  nr]
    mixture.results[f"Diff BRW {hopping_species}/[m^2/s]"]         = [diff_BRW.n,         diff_BRW.s,         nr]
    mixture.results[f"Diff CBRW {cor}{hopping_species}/[m^2/s]"]   = [(diff + diff_BRW).n, (diff + diff_BRW).s, nr]
