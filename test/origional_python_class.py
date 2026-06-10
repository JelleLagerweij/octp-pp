# -*- coding: utf-8 -*-
"""
Created on Mon Nov 14 10:17:18 2022

@author: Jelle
"""

from threading import local
import numpy as np
import pandas as pd
import os
import scipy.constants as co
import scipy.integrate as inter
import matplotlib.pyplot as plt
import uncertainties as unc

from typing import Tuple, Union
plt.close('all')
plt.rcParams['svg.fonttype'] = 'none'


class PP_OCTP:
    def __init__(self, folder, f_runs, groups, dt=1, plotting=False):
        """
        This class is used to postprocess octp output files and will average
        the results of multiple parallel runs if needed.

        Parameters
        ----------
        folder : string
            General folder location where the output files are located.
        f_runs : array of strings
            Intermediate folder level to separate multiple runs, such as
            ['run_1', 'run_2', .., 'run_n']. The results over these runs will
            be averaged and the standard deviations will be computed. Single
            runs are also possible, however, no information on the std can be
            retrieved from that.
        groups : array of strings
            The array holds the names of the groups as defined for OCTP. The
            postprocessing is unsensitive to the order of these groups.
        dt : float or integer
            The timestep. Some lammps functions only record steps instead of
            time, therefore a conversion has to be made.
        plotting : boolean, optional
            State if plots of the ordern data should be shown. The default is
            False.

        Returns
        -------
        None.

        """
        self.f_folder = folder
        self.f_runs = f_runs
        self.f_file = [None]*len(self.f_runs)
        for i in range(len(self.f_runs)):
            self.f_file[i] = self.f_folder + '/' + self.f_runs[i]

        self.filenames()
        self.changefit()
        self.groups = groups

        self.plotting = plotting
        if self.plotting is True:
            plt.close('all')
            plt.rcParams['svg.fonttype'] = 'none'

        # Preparing results dataframe
        self.results = pd.DataFrame()
        self.results['Legend'] = ['Mean', 'std', '# success']

        # Tool to keep track if mandatory function has already run.
        self.mandatory_ran = False

        # Tool to keep consistent graph coloring
        self.cmap = plt.get_cmap("tab10")

        # Setting the timestep
        self.dt = dt

    def filenames(self, volume: Union[str, bool]=False, density: Union[str, bool]=False, thermo_prop: Union[str, bool]=False, Diff_self: Union[str, bool]=False,
                  Diff_Onsag: Union[str, bool]=False, viscosity: Union[str, bool]=False, T_conduc: Union[str, bool]=False, rdf: Union[str, bool]=False,
                  bond_angle: Union[str, bool]=False, log: Union[str, bool]=False) -> None:
        """
        This function sets the file names of the output files that have to be
        read. The default file names are set when the class is initiated.
        However, single or all file names can be changed later with this
        function.

        Parameters
        ----------
        Default : boolean, optional
            Sets all the file names to default. The default is False.
        volume : string, optional
            Sets the name of the volume file, tracked during NPT initiation.
            The default is "volume.dat".
        density : string, optional
            Sets the name of the density file, tracked during NPT initiation.
            The default is "density.dat".
        thermo_prop : string, optional
            Sets the name of the thermodynamic properties file, tracked during
            the OCTP production. The default is "nvt_prod.dat".
        Diff_self : string, optional
            Sets the name of the OCTP self-diffusion output file. The default
            is "selfdiffusivity.dat".
        Diff_Onsag : string, optional
            Sets the name of the OCTP Onsager coefficient output file. The
            default is "onsagercoefficient.dat".
        viscosity : string, optional
            Sets the name of the OCTP viscosity output file. The default is
            "viscosity.dat".
        T_conduc : string, optional
            Sets the name of the OCTP thermal conduction output file. The
            default is "thermconductivity.dat".
        rdf : string, optional
            Sets the name of the OCTP rdf output file. The default is
            "rdf.dat".
        log : string, optional
            Sets the name of the lammps log output file. The default is
            "log.lammps".

        Returns
        -------
        None.

        """
        # Set the defaults first
        self.f_V = '/volume.dat'  # Volume in A^3 = 1e-30 m^3
        self.f_density = '/density.dat'  # Density in g/cm^3
        self.f_thermo_prop = '/nvt_prod.dat'  # Sampled properties
        self.f_Ds = '/selfdiffusivity.dat'
        self.f_DO = '/onsagercoefficient.dat'
        self.f_visc = '/viscosity.dat'
        self.f_conT = '/thermconductivity.dat'
        self.f_rdf = '/rdf.dat'
        self.f_bond_angle = '/bond_angle.dat'
        self.f_log = '/log.lammps'

        # apply required adjustments if nescecary
        if volume:
            self.f_V = '/' + volume

        if density:
            self.f_density = '/' + density

        if thermo_prop:
            self.f_thermo_prop = '/' + thermo_prop

        if Diff_self:
            self.f_Ds = '/' + Diff_self

        if Diff_Onsag:
            self.f_DO = '/' + Diff_Onsag

        if viscosity:
            self.f_visc = '/' + viscosity

        if T_conduc:
            self.f_conT = '/' + T_conduc

        if rdf:
            self.f_rdf = '/' + rdf

        if log:
            self.f_log = '/' + log

        if bond_angle:
            self.f_bond_angle = '/' + bond_angle

    def changefit(self, margin=0.1, Minc=15, Mmax=40, er_max=0.05):
        """
        The changefit function adjusts the fitting parameters in the
        diff_calculator function (which computes the transport properties from
        mean square displacements tracked with the fix_ordern function of OCTP)

        Parameters
        ----------
        margin : float, optional
            The part cut of on the top and bottom side the MSD. This value
            avoids fitting in the balistic regime and in statistically relevant
            parts. The default is 0.1.
        Minc : integer, optional
            The minimum number of points that shall be included in a fit. The
            default is 15.
        Mmax : integer, optional
            The maximum number of points that shall be investigated for
            fitting. The default is 40.
        er_max : float, optional
            The maximum deviation of a slope of 1 in the log-log space. If this
            is set too tight, the fitting might return NaN. The default is
            0.05.

        Returns
        -------
        None.

        """
        self.margin = margin
        self.Minc = Minc
        self.Mmax = Mmax
        self.er_max = er_max

    def check_succesfull(self, T_min):
        """
        This function removes the uncompleted (statistically untrustworthy)
        runs from the list of parallel runs. This funcion checks succesful
        runtime with the temperature file, so make sure to set that file name
        correctly before calling this function.

        Parameters
        ----------
        T_min : float or integer
            Minimum succesful runtime of production phase in ns.

        Returns
        -------
        None.

        """
        f_run = []
        for i in range(len(self.f_runs)):
            t = np.array(pd.read_table(self.f_file[i]+self.f_T,
                                       delimiter=' ', header=None,
                                       skiprows=2))[:, 0]*self.dt
            if t[-1] > T_min*1e6:
                f_run.append(self.f_runs[i])
        print(len(f_run), 'statistically succesful runs for', self.f_folder)
        self.f_runs = f_run

        # Set the runfile list again with only succesful runs.
        self.f_file = [None]*len(self.f_runs)
        for i in range(len(self.f_runs)):
            self.f_file[i] = self.f_folder + '/' + self.f_runs[i]

    def mandatory_properties(self):
        """
        MANDATORY FUNCTION.This function will compute all mandatory properties.
        These properties will be used for OCTP outputs and include:

        1. The volume of the OCTP production run (average result of NPT run) in
        m^3.

        2. The box size of the OCTP production run (derived from volume) in m.

        3. The average temperature of the OCTP production run in K.

        4. The number of particles per group.

        Before this function is called, the filenames have to be set correctly.
        As this function is mandatory, it will automatically run before any
        non-Mandatory function is called, exempting when the mandatory
        properties are already determined.

        Returns
        -------
        None.

        """
        # VOLUME and BOXSIZE SECTION
        # Here the volume and box size are computed and stored.
        V = np.zeros(len(self.f_file))
        for i in range(len(self.f_file)):
            V[i] = np.array(pd.read_table(self.f_file[i]+self.f_V, delimiter=' ', header=None, skiprows=2))[0, 1]*1e-30
        L = np.power(V, 1/3)

        # Storing the results to be available per run in class.
        self.V = V
        self.L = L

        # Storing the results in dataframe.
        self.results['Volume/[m^3]'] = self.repacking_results(V)
        self.results['Box size/[m]'] = self.repacking_results(L)

        # TEMPERATURE SECTION
        # Here the temperature is computed and stored.
        T_l = [None]*len(self.f_file)
        T = np.zeros(len(self.f_file))
        for i in range(len(self.f_file)):
            T_i = self.read_thermoprop(self.f_file[i]+self.f_thermo_prop, property='c_T')
            T[i] = np.mean(T_i)

            if self.plotting is True:
                t = self.read_thermoprop(self.f_file[i]+self.f_thermo_prop, property='TimeStep')*self.dt
                plt.figure('temperature')
                plt.plot(t, T_i, label=self.f_runs[i],
                         color=self.cmap(i))

        if self.plotting is True:
            plt.figure('temperature')
            plt.title('temperature')
            plt.grid(True)
            plt.ylabel('temperature(K)')
            plt.xlabel('time in fs')
            plt.legend()

        # Storing the results to be available per run in class.
        self.T = T

        # Storing the results in dataframe.
        T_ave, T_sig = np.mean(T), np.std(T)
        T = [T_ave, T_sig, len(self.f_file)]
        self.results['Temperature/[K]'] = T

        # NUMBER OF PARTICLES PER GROUP SECTION
        # Here we will retrieve the number of particles per group from the log
        # file of lammps. This number is assumed to be constant for all
        # parallel runs.
        N_per_group = np.zeros(len(self.groups))
        for i in range(len(self.groups)):
            with open(self.f_file[0]+self.f_log) as fp:
                for l_no, line in enumerate(fp):
                    if 'group ' + self.groups[i] in line:
                        break
                words = fp.readline(l_no + 1).split()
                N_per_group[i] = int(words[0])

        # Store the result to be available in code.
        self.N_per_group = N_per_group
        self.N_tot = np.sum(N_per_group)

        # Store the results in dataframe.
        for i in range(len(self.groups)):
            self.results['Number of ' + self.groups[i]] = [N_per_group[i], 0,
                                                           len(self.f_file)]

        self.mandatory_ran = True

    def read_thermoprop(self, filename:str, property:str) -> np.ndarray:
        tempfile = 'temp.tmp'
        inputFile = open(filename, 'r')
        exportFile = open(tempfile, 'w')

        # Skip the first line and process the second line
        for i, line in enumerate(inputFile):
            if i == 0:
                continue  # Skip the first line
            if i == 1:
                line = line.lstrip('#').lstrip()  # Remove '#' and leading spaces
            exportFile.write(line)
    
        inputFile.close()
        exportFile.close()

        df = pd.read_csv(tempfile, sep=r'\s+')
        try:
            data_as_array = df[property].to_numpy()
        except KeyError:
            raise KeyError(f"The property '{property}' does not exist in the file '{filename}'.")
        os.remove(tempfile)
        return data_as_array

    def pressure(self, plotting=False, mov_ave: Union[bool, int]=False):
        """
        OPTIONAL FUNCTION. The pressure is optimal and will not be reused. This
        function computes the average pressure and computes the mean and std
        of the system pressure during the OCTP sampling. This provides insight
        in the performance of the system. The pressure will be reported in Pa.

        Parameters
        ----------
        plotting : boolean, optional
            Set this specific property to plot. The default is False.
        mov_ave : boolean or integer, optional
            Use a moving average for filtering as a plotting tool. When mov_ave
            is set to an integer, it will be the width of the moving average.
            The default is False.

        Returns
        -------
        None.

        """

        # Run mandatory properties run if that has not occured yet.
        if self.mandatory_ran is False:
            self.mandatory_properties()


        p_l = [None]*len(self.f_file)
        for i in range(len(self.f_file)):
            # Pressure
            p_i = self.read_thermoprop(self.f_file[i]+self.f_thermo_prop, property='c_P')*co.atm
            p_l[i] = np.mean(p_i)

            if (self.plotting is True) or (plotting is True):
                t = self.read_thermoprop(self.f_file[i]+self.f_thermo_prop, property='TimeStep')*self.dt

                if mov_ave is not False:
                    pdata = pd.DataFrame(p_i)
                    p_plot = pdata.ewm(span=mov_ave).mean()
                else:
                    p_plot = p_i

                plt.figure('pressure')
                plt.plot(t, p_plot*1e-5, label=f"{self.f_runs[i]}, p_ave={p_l[i]*1e-5:.2f} bar", color=self.cmap(i))

        if (self.plotting is True) or (plotting is True):
            plt.figure('pressure')
            plt.title('pressure')
            plt.grid(True)
            plt.ylabel('pressure/(bar)')
            plt.xlabel('time in fs')
            plt.legend()

        # Computing total mean and handling uncertainties correctly.
        p_ave, p_sig = np.mean(p_l), np.std(p_l)
        self.results['Pressure/[Pa]'] = [p_ave, p_sig, len(self.f_file)]

    def tot_energy(self, plotting=False, mov_ave: Union[int, bool]=False, unit_conversion=4.184):
        """
        OPTIONAL FUNCTION. The total energy function is optiomal and will not
        be reused. This function computes the total system energy and stores
         the results in [kJ].

        Parameters
        ----------
        plotting : boolean, optional
            Set this specific property to plot. The default is False.
        mov_ave : boolean or integer, optional
            Use a moving average for filtering as a plotting tool. When mov_ave
            is set to an integer, it will be the width of the moving average.
            The default is False.
        unit_conversion : float, optional
            Can be used to change units. In standard settings is converts kcal
            to kJ from lammps units. The default is 4.184.

        Returns
        -------
        None.

        """
        fact = unit_conversion

        # Run mandatory properties run if that has not occured yet.
        if self.mandatory_ran is False:
            self.mandatory_properties()

        E_l = [None]*len(self.f_file)
        for i in range(len(self.f_file)):
            # Pressure
            E_i = self.read_thermoprop(self.f_file[i]+self.f_thermo_prop, property='v_TotEn')
            E_l[i] = np.mean(E_i)

            if (self.plotting is True) or (plotting is True):
                t = self.read_thermoprop(self.f_file[i]+self.f_thermo_prop, property='TimeStep')*self.dt

                if mov_ave is not False:
                    Edata = pd.DataFrame(E_i)
                    E_plot = Edata.ewm(span=mov_ave).mean()*fact
                else:
                    E_plot = E_i*fact

                plt.figure('total energy')
                plt.plot(t, E_plot, label=self.f_runs[i], color=self.cmap(i))

        if (self.plotting is True) or (plotting is True):
            plt.figure('total energy')
            plt.title('total energy')
            plt.grid('on')
            plt.ylabel('total energy/(kJ)')
            plt.xlabel('time in fs')
            plt.legend()

        # Computing total mean and handling uncertainties correctly.
        E_ave, E_sig = np.mean(E_l), np.std(E_l)
        self.results['Tot Energy/[kJ]'] = [E_ave, E_sig, len(self.f_file)]

    def pot_energy(self, plotting=False, mov_ave: Union[int, bool]=False, unit_conversion=4.184):
        """
        OPTIONAL FUNCTION. The potential energy function is optiomal and will
        not be reused. This function computes the potential system energy and
        stores the results in [kJ].

        Parameters
        ----------
        plotting : boolean, optional
            Set this specific property to plot. The default is False.
        mov_ave : boolean or integer, optional
            Use a moving average for filtering as a plotting tool. When mov_ave
            is set to an integer, it will be the width of the moving average.
            The default is False.
        unit_conversion : float, optional
            Can be used to change units. In standard settings is converts kcal
            to kJ from lammps units. The default is 4.184.

        Returns
        -------
        None.

        """
        fact = unit_conversion

        # Run mandatory properties run if that has not occured yet.
        if self.mandatory_ran is False:
            self.mandatory_properties()

        E_l = [None]*len(self.f_file)
        for i in range(len(self.f_file)):
            # Pressure
            E_i = self.read_thermoprop(self.f_file[i]+self.f_thermo_prop, property='v_PotEn')
            E_l[i] = np.mean(E_i)*fact

            if (self.plotting is True) or (plotting is True):
                t = self.read_thermoprop(self.f_file[i]+self.f_thermo_prop, property='TimeStep')*self.dt

                if mov_ave is not False:
                    Edata = pd.DataFrame(E_i)
                    E_plot = Edata.ewm(span=mov_ave).mean()*fact
                else:
                    E_plot = E_i*fact

                plt.figure('potential energy')
                plt.plot(t, E_plot, label=self.f_runs[i], color=self.cmap(i))

        if (self.plotting is True) or (plotting is True):
            plt.figure('potential energy')
            plt.title('potential energy')
            plt.grid('on')
            plt.ylabel('potential energy/(kJ)')
            plt.xlabel('time in fs')
            plt.legend()

        # Computing total mean and handling uncertainties correctly.
        E_ave, E_sig = np.mean(E_l), np.std(E_l)
        self.results['Potential Energy/[kJ]'] = [E_ave, E_sig, len(self.f_file)]

    def density(self) -> None:
        """
        OPTIONAL FUNCTION. The density is optional and will not be reused.
        This function computes the density per simulation, based on an average
        from an NPT ensemble. As a check, the density could be compared with
        the total mass and volume of the final ensemble. Be carefull that the
        lammps output can vary depending on the lammps units settings or the
        method in which the density is computed. Adjusting the unit can be done
        bu using the unit_conversion function. The unit of the
        density computed is kg/m^3.

        Parameters
        ----------
        None.

        Returns
        -------
        None.

        """
        # Run mandatory properties run if that has not occured yet.
        if self.mandatory_ran is False:
            self.mandatory_properties()
    
        rho = [None]*len(self.f_file)
        for i in range(len(self.f_file)):
            rho[i] = np.array(pd.read_table(self.f_file[i]+self.f_density, delimiter=' ', header=None, skiprows=2))[0, 1]*1000  # g/cm^3 to kg/m^3
        
        rho = [np.mean(rho), np.std(rho), len(self.f_file)]
        self.results['Density/[kg/m^3]'] = rho

    def molarity(self, group):
        """
        OPTIONAL FUNCTION. This function computes the molarity of a specific
        group in a mixture, depending on group name. The result is presented in
        mol/l_solution.

        Parameters
        ----------
        group : string
            The name of the group of which identifies solute.

        Returns
        -------
        None.

        """
        # Run mandatory properties run if that has not occured yet.
        if self.mandatory_ran is False:
            self.mandatory_properties()

        i = self.groups.index(group)  # Finding group index
        N = self.N_per_group[i]  # Getting number of particles in group
        M = (N/co.N_A)/(self.V*1000)

        # Storing the results in dataframe.
        self.results[f'Molarity {group}/[mol/l]'] = [np.mean(M), np.std(M),
                                            len(self.f_file)]
        

    def molality(self, group, group_solvent, u_solvent):
        """
        OPTIONAL FUNTION. This function computes the molality of a solute in a
        solvent depending on the group and group_solvent name. The unit
        is mol/kg_solvent.

        Parameters
        ----------
        group : string
            The name of the group of which identifies solute.
        group_solven : string
            The name of the group which identifies the solvent.
        u_solvent : float
            The molecular weight of of the solvent in g/mol.

        Returns
        -------
        None.

        """
        # Run mandatory properties run if that has not occured yet.
        if self.mandatory_ran is False:
            self.mandatory_properties()

        i = self.groups.index(group)  # Finding group index
        N = self.N_per_group[i]  # Getting number of particles in group

        i = self.groups.index(group_solvent)  # Finding group index
        N_solv = self.N_per_group[i]  # Getting number of particles in group

        m = N/(N_solv*(u_solvent/1000))  # in mol/kg_solvent

        # Storing the result in dataframe.
        self.results[f'Molality {group}/[mol/kg]'] = [m, 0, len(self.f_file)]

    def coord_number(self, solvent: str="wat", plotting: bool=False, mov_ave: Union[int, bool]=False, n_maxi: int=3) -> None:
        """
        Calculate and plot the coordination number as a function of radial distance.
        This method computes the coordination number by integrating the radial distribution
        function (RDF) and identifies the coordination number at the first minimum of g(r).
        Results are averaged across multiple simulation runs with error bars.
        Parameters
        ----------
        solvent : str, optional
            Name of the solvent species for which to calculate coordination number.
            Must be present in self.groups. Default is "wat" (water).
        plotting : bool, optional
            If True, enables plotting of individual run data on top of existing plots.
            Default is False.
        mov_ave : int or bool, optional
            If int, applies exponential weighted moving average with given span to smooth
            the RDF data. If False, no smoothing is applied. Default is False.
        n_maxi : int, optional
            Number of local maxima to search for when identifying the first minimum of g(r).
            Default is 3.
        Returns
        -------
        None
            Stores results in self.results dictionary and creates/updates matplotlib figures.
        Raises
        ------
        ValueError
            If the specified solvent is not found in self.groups.
        Notes
        -----
        - Mandatory properties must be run before this method via self.mandatory_properties().
        - Results are stored in self.results with keys containing coordination number
          location (in meters) and value for each solute-solvent pair.
        - Plots display individual runs with a colored overlay and mean ± std as red markers.
        - Requires RDF data files accessible via self.f_file and self.f_rdf.
        """

        # run mandatory properties run if that has not occured yet.
        if self.mandatory_ran is False:
            self.mandatory_properties()

        # Validate that solvent is in groups
        if solvent not in self.groups:
            raise ValueError(f"Solvent '{solvent}' is not in the list of groups: {self.groups}")

        for i in range(len(self.groups)):
            # Check if figure already exists and get existing axes
            if (self.plotting is True) or (plotting is True):
                try:
                    if f'RDF {self.groups[i]}-{solvent}' in plt.get_figlabels():
                        fig = plt.figure('RDF ' + self.groups[i] + '-' + solvent)
                        # If the figure already exists, then the axes are already there
                        # we just need to get the in scope correctly.
                        ax1 = fig.axes[0]  # Get the existing ax1
                        ax2 = fig.axes[1]  # Get the existing ax2
                    else:
                        raise ValueError("Figure not found")
                except (ValueError, AttributeError):
                    # Create new figure if it doesn't exist
                    # also direcly add the correct axes to it.
                    plt.figure('RDF ' + self.groups[i] + '-' + solvent)
                    plt.title('RDF ' + self.groups[i] + '-' + solvent)
                    ax1 = plt.gca()
                    ax2 = ax1.twinx()
                    plt.ylabel('g(r)')
                    ax2.set_ylabel('Coordination Number')
                

            coord_num_pos = np.zeros(len(self.f_file), dtype=float)
            coord_num_value = np.zeros(len(self.f_file), dtype=float)
            for k in range(len(self.f_file)):
                # i indexes first species
                # j indexes second species (i+j)
                # k indexes parallel run number

                
                # j indexes second species (i+j)
                # k indexes parallel run number

                data = read(self.f_file[k]+self.f_rdf, 'tmp')
                r = np.array(data['Radius'])

                try:
                    gr = np.array(data['rdf__' + self.groups[i]+'_' +
                                            solvent])  # Angstrom^2
                except KeyError:
                    gr = np.array(data['rdf__' + solvent+'_' +
                                            self.groups[i]])  # Angstrom^2

                num_dense_solve = self.N_per_group[self.groups.index(solvent)]/(self.V[k]*1e30)  # number density of "solvent particles" the water here)
                  
                if mov_ave is not False:
                    grdata = pd.DataFrame(gr)
                    gr = grdata.ewm(span=mov_ave).mean().to_numpy().flatten()


                coord_num_run = 4*np.pi*num_dense_solve*inter.cumulative_simpson((r**2)*gr, x=r)

                minimal_search: int = int(np.argmin(np.abs(r-0.8)))
                start = local_maximum_finder(gr, minimal_search, n_maxi)
                stop = local_maximum_finder(gr, start, n_maxi)

                coord_num_pos[k] = r[start + np.argmin(gr[start:stop])]  # position in radial coordinate
                coord_num_value[k] = coord_num_run[start + np.argmin(gr[start:stop])]  # value of coord number at first min of g_r
                
                # if plotting is asked for.
                if (self.plotting is True) or (plotting is True):
                    
                    ax1.plot(r, gr, label=self.f_runs[k], color=self.cmap(k))
                    ax2.plot(r[:-1], coord_num_run, label=self.f_runs[k], color=self.cmap(k))

            # Calculate mean and std for plotting
            coord_num_pos = self.repacking_results(coord_num_pos)
            coord_num_value = self.repacking_results(coord_num_value)

            self.results['Coord Number location ' + self.groups[i] + '-' + solvent + ' in m'] = [coord_num_pos[0]*1e-10, coord_num_pos[1]*1e-10, len(self.f_file)]
            self.results['Coord Number value ' + self.groups[i] + '-' + solvent] = [coord_num_value[0], coord_num_value[1], len(self.f_file)]
            
            if (self.plotting is True) or (plotting is True):
                # Plot mean with confidence intervals
                ax2.errorbar(coord_num_pos[0], coord_num_value[0],
                            xerr=coord_num_pos[1], yerr=coord_num_value[1],
                            fmt='o', color='red', markersize=8, capsize=5,
                            label='Mean ± std', zorder=5)

                # plt.xlim(0, self.L[0]*1e10/2)  # in Angstrom
                ax1.set_ylim(0, np.max(gr)*1.2)
                ax2.set_ylim(0, (coord_num_value[0]+coord_num_value[1])*1.5)
                ax1.set_xlim(2, 8)
                ax1.set_xlabel('Radius/(Angstrom)')
                ax1.set_ylabel('g(r)')
                ax1.grid(True)
                ax1.legend()

    def bond_angles(self, start: float=0.0, stop: float=180.0, plotting=False, mov_ave: Union[int, bool]=False) -> None:
        if self.mandatory_ran is False:
            self.mandatory_properties()

        for i in range(len(self.f_file)):
            inputFile = open(self.f_file[i]+self.f_bond_angle, 'r')
            exportFile = open('tmp', 'w')
            row = 0
            for j, line in enumerate(inputFile):
                if j not in [0, 1, 3]:
                    new_line1 = line.replace('#', '').lstrip()
                    new_line2 = new_line1.replace('\t', ' ').lstrip()
                    exportFile.write(new_line2)

            inputFile.close()
            exportFile.close()

            data = pd.read_csv('tmp', sep=r'\s+', header=0)
            os.remove('tmp')
            
            angle = np.array(data['Coord'])
            prob = np.array(data['Count/Total'])

            if mov_ave is not False:
                pdata = pd.DataFrame(prob)
                prob = pdata.ewm(span=mov_ave).mean().to_numpy().flatten()

            if (self.plotting is True) or (plotting is True):
                plt.figure('bond angles')
                plt.plot(angle, prob, label=self.f_runs[i], color=self.cmap(i))

        if (self.plotting is True) or (plotting is True):
            plt.figure('bond angles')
            plt.title('bond angles')
            plt.xlabel('angle/(degrees)')
            plt.ylabel('Probability')
            plt.legend()
            plt.xlim(start, stop)

    def viscosity(self, plotting=False):
        """
        OPTIONAL FUNCTION: The viscosy is optional, however, it computes data
        mandatory for the finite size corrections for the self diffusion
        coefficients. The viscosity will be returned in Pa*s.

        Parameters
        ----------
        plotting : boolean, optional
            Set this specific property to plot. The default is False.

        Returns
        -------
        None.

        """
        # Run mandatory properties run if that has not occured yet.
        if self.mandatory_ran is False:
            self.mandatory_properties()

        visc = np.zeros(len(self.f_file))  # in Pa*s
        visc_bulk = np.zeros(len(self.f_file))  # in Pa*s

        for i in range(len(self.f_file)):
            # Getting data
            data = read(self.f_file[i]+self.f_visc, 'tmp')
            t = np.array(data['Time'])

            # Shear viscosity
            fact = 1e-3*1.01325e-7/self.T[i]
            msd_all = np.array(data['MSD_all'])
            D, t_fit, fit = self.diff_calculator(t, msd_all)
            visc[i] = D*fact
            # Plot if asked for.
            if (self.plotting is True) or (plotting is True):
                plt.figure('viscosity shear')
                plt.loglog(t, np.abs(msd_all)*fact, marker=".",
                           label=self.f_runs[i], color=self.cmap(i))
                plt.loglog(t_fit, fit*fact, ':', color=self.cmap(i))

            # Bulk viscosity
            msd_bulk = np.array(data['MSD_bulkvisc'])
            D, t_fit, fit = self.diff_calculator(t, msd_bulk)
            visc_bulk[i] = D*fact
            # Plot if asked for.
            if (self.plotting is True) or (plotting is True):
                plt.figure('viscosity bulk')
                plt.loglog(t, np.abs(msd_bulk)*fact, marker=".",
                           label=self.f_runs[i], color=self.cmap(i))
                plt.loglog(t_fit, fit*fact, ':', color=self.cmap(i))

        if (self.plotting is True) or (plotting is True):
            plt.figure('viscosity shear')
            plt.title('viscosity shear')
            plt.grid('on')
            plt.ylabel('MSD pressure fluctuations/(Pa*s*fs)')
            plt.xlabel('time in fs')
            plt.legend()

            plt.figure('viscosity bulk')
            plt.title('viscosity bulk')
            plt.grid('on')
            plt.ylabel('MSD pressure fluctuations/(Pa*s*fs)')
            plt.xlabel('time in fs')
            plt.legend()
        # Storing the results to be available per run in class.
        self.visc = visc

        # Storing results in dataframe. If NaN is fit output, it is ignored.
        visc = self.repacking_results(visc)
        self.results['Viscosity shear/[Pa*s]'] = visc
        visc_bulk = self.repacking_results(visc_bulk)
        self.results['Viscosity bulk/[Pa*s]'] = visc_bulk

    def thermal_conductivity(self, plotting=False):
        """
        OPTIONAL FUNCTION: The themal conductivity is optional and will be
        returned in units of W/(m*K).

        Parameters
        ----------
        plotting : boolean, optional
            Set this specific property to plot. The default is False.

        Returns
        -------
        None.

        """
        # Run mandatory properties run if that has not occured yet.
        if self.mandatory_ran is False:
            self.mandatory_properties()

        T_con = np.zeros(len(self.f_file))
        T_conb = np.zeros(len(self.f_file))
        for i in range(len(self.f_file)):
            data = read(self.f_file[i] + self.f_conT, 'tmp')
            t = np.array(data['Time'])
            msd_all = np.array(data['MSD_all'])
            fact = 6.9477e4/(self.T[i]**2)
            D, t_fit, fit = self.diff_calculator(t, msd_all)
            T_con[i] = D*fact

            D, t_fitb, fitb = self.diff_calculator(t, msd_all)
            T_conb[i] = D*fact

            # Plotting if asked for.
            if (self.plotting is True) or (plotting is True):
                plt.figure('thermal conductivity')
                plt.loglog(t, np.abs(msd_all)*fact, marker=".",
                           label=self.f_runs[i], color=self.cmap(i))
                plt.loglog(t_fit, fit*fact, ':', color=self.cmap(i))

        # Plotting if asked for.
        if (self.plotting is True) or (plotting is True):
            plt.figure('thermal conductivity')
            plt.title('thermal conductivity')
            plt.grid('on')
            plt.ylabel('MSD heat flux fluctuations/(W*fs/m/K)')
            plt.xlabel('time in fs')
            plt.legend()

        # Storing the results in dataframe.
        T_con = self.repacking_results(T_con)
        self.results['Thermal conductivity/[W/(m*K)]'] = T_con

    def self_diffusivity(self, YH_correction=False, box_size_check=False,
                         plotting=False):
        """
        OPTIONAL FUNCTION: The self-diffusion coefficients of the independent
        species are computed in m^2/s.

        Parameters
        ----------
        YH_correction : Boolean, optional
            Turns on the system size corrections by using the method proposed
            by Yeh and Hummer. For this correction, the viscosity has to be
            determined as well. The default is False. True enables the
            correction.

        box_size_check : Boolean, optional
            Turns on the comparison between the box size and the length scales
            of the selected fits. If the length scales are smaller than the box
            size, a warning is raised, however, the computations continue.

        plotting : boolean, optional
            Set this specific property to plot. The default is False.

        Returns
        -------
        None.

        """
        # Run mandatory properties run if that has not occured yet.
        if self.mandatory_ran is False:
            self.mandatory_properties()

        D_YH = [0]*len(self.f_file)
        if YH_correction is True:
            # Run viscosity if that has not occured yet.
            try:
                visc = self.visc
            except AttributeError:
                self.viscosity()
                visc = self.visc
            xi = 2.837297
            D_YH = xi*co.k*self.T/(6*np.pi*visc*self.L)

        A_to_m = 1e-10  # ratio from angstrom to m
        fs_to_s = 1e-15  # ratio from femtosecond to second

        for j in range(len(self.groups)):
            N = self.N_per_group[j]
            D_s = np.zeros(len(self.f_file))

            for i in range(len(self.f_file)):
                data = read(self.f_file[i]+self.f_Ds, 'tmp')
                t = np.array(data['Time'])
                selfdif = np.array(data['MSD__'+self.groups[j]])   # Ansgrom^2

                if box_size_check is True:
                    length = self.L[i]/A_to_m
                else:
                    length = 0

                fact = A_to_m**2/(N*fs_to_s)
                D, t_fit, fit = self.diff_calculator(t, selfdif, m=length)
                D_s[i] = D*fact
                D_s[i] += D_YH[i]  # adds 0 if no correction is needed

                # Plotting if asked for.
                if (self.plotting is True) or (plotting is True):
                    plt.figure('D_self '+self.groups[j])
                    plt.loglog(t, selfdif*fact, marker=".",
                               label=self.f_runs[i], color=self.cmap(i))
                    plt.loglog(t_fit, fit*fact, ':', color=self.cmap(i))

            # Plotting if asked for.
            if (self.plotting is True) or (plotting is True):
                plt.figure('D_self ' + self.groups[j])
                plt.grid(True)
                plt.title('D_self ' + self.groups[j])
                plt.ylabel('msd ' + self.groups[j] + '/m^2')
                plt.xlabel('time in fs')
                plt.legend()

            # Storing self-diffusion to dataframe.
            if YH_correction is True:
                words = 'Self diffusivity YH_cor ' + self.groups[j] + '/[m^2/s]'
            else:
                words = 'Self diffusivity ' + self.groups[j] + '/[m^2/s]'
            D_self = self.repacking_results(D_s)
            self.results[words] = D_self

    def onsager_coeff(self, box_size_check=False, plotting=False):
        """
        OPTIONAL FUNCTION: The Onsager Coefficients of the independent species
        interactions are computed in m^2/s.

        Parameters
        ----------
        box_size_check : Boolean, optional
            Turns on the comparison between the box size and the length scales
            of the selected fits. If the length scales are smaller than the box
            size, a warning is raised, however, the computations continue.

        plotting : boolean, optional
            Set this specific property to plot. The default is False.

        Returns
        -------
        None.

        """
        # Run mandatory properties run if that has not occured yet.
        if self.mandatory_ran is False:
            self.mandatory_properties()

        N_tot = self.N_tot
        A_to_m = 1e-10  # ratio from angstrom to m
        fs_to_s = 1e-15  # ratio from femtosecond to second

        for i in range(len(self.groups)):
            for j in range(len(self.groups)-i):
                D_O = np.zeros(len(self.f_file))

                for k in range(len(self.f_file)):
                    # i indexes first species
                    # j indexes second species (i+j)
                    # k indexes parallel run number
                    data = read(self.f_file[k]+self.f_DO, 'tmp')
                    t = np.array(data['Time'])

                    try:
                        diff = np.array(data['MSD__' + self.groups[i]+'_' +
                                             self.groups[j+i]])  # Angstrom^2
                    except KeyError:
                        diff = np.array(data['MSD__' + self.groups[j+i]+'_' +
                                             self.groups[i]])  # Angstrom^2

                    if box_size_check is True:
                        length = self.L[k]/A_to_m
                    else:
                        length = 0

                    fact = A_to_m**2/(N_tot*fs_to_s)
                    D, t_fit, fit = self.diff_calculator(t, diff, m=length)
                    D_O[k] = D*fact

                    # Plotting if asked for.
                    if (self.plotting is True) or (plotting is True):
                        plt.figure('D_Onsag '+self.groups[i] + ' ' +
                                   self.groups[j+i])
                        plt.loglog(t, np.abs(diff)*fact,  marker=".",
                                   label=self.f_runs[k], color=self.cmap(k))
                        plt.loglog(t_fit, fit*fact, ':', color=self.cmap(k))

                # Plotting if asked for.
                if (self.plotting is True) or (plotting is True):
                    plt.figure('D_Onsag '+self.groups[i] + ' ' +
                               self.groups[j+i])
                    plt.title('D_Onsag '+self.groups[i] + ' ' +
                              self.groups[j+i])
                    plt.grid('on')
                    plt.ylabel('msd ' + self.groups[j] + ' ' +
                               self.groups[j+i] + '/m^2')
                    plt.xlabel('time in fs')
                    plt.legend()

                # Storing Onsager coefficients to dataframe.
                words = 'Onsager '+self.groups[i]+self.groups[j+i]+'/[m^2/s]'
                D_O = self.repacking_results(D_O)
                self.results[words] = D_O

    def store(self, location=False, name='postprocessed', for_excel: bool=False):
        """
        OPTIONAL FUNCTION: this function stores the dataframe in the
        intended location and under the provided name.

        Parameters
        ----------
        location : string, optional
            Path to the file location where the dataframe should be stored. The
            default is self.f_folder (set automatically by using False).
        name : string, optional
            The intended file name. The default is 'postprocessed'.

        Returns
        -------
        None.

        """
        if location is False:
            location = self.f_folder + '/'
        if for_excel is True:
            self.results.to_excel(location+name+".xlsx")
        else:
            self.results.to_csv(location+name+".csv", index=False)

    def diff_calculator(self, t, MSD_in, m=False):
        """
        This function executes the fitting to a slope of 1 in the log-log
        domain. It tries all possible begin and end points for the fit and
        returns the fit with a slope closest to 1. If no such fit can be
        found, NaN is returned for the transport property.

        Parameters
        ----------
        t : array of floats
            The timepoints returned by the OCTP algorithm.
        MSD_in : array of floats
            The mean-square-displacement values returned by the OCTP algorithm.
        m : float, optional
            Box size, scaled with the relevant number of particles. This
            provides the opportunity to be warned when the MSD for self-
            diffusivity and the Onsager coefficients are smaller than the
            box, which would be bad practice to use. The default is False.

        Returns
        -------
        D : float
            The value of the transport property which can be computed using the
            OCTP output data. This value is not yet corrected for the correct
            units and it will return NaN if the fitting is unsuccesfull.
        t_fit : array of floats
            The timepoints belonging to the fit. This can then be visualised
            when the individual runs are plotted.
        fit : array of floats
            The fit, to be visualised with the timepoints of the fit.

        """
        # Settings for the margins and fit method.
        margin = self.margin  # cut away range at left and right side
        Minc = self.Minc  # minimum number of points included in the fit
        Mmax = self.Mmax  # maximum number of points included in the fit
        er_max = self.er_max  # maximum allowed error

        t_log = np.log10(t)
        MSD_log_in = np.log10(np.abs(MSD_in))
        ibest = 'failed'
        jbest = 'failed'
        mbest = 0

        for i in range(int(margin*len(t_log)), int((1-margin)*len(t_log))-Minc):
            for j in range(Minc, min(Mmax, int((1-margin)*len(t_log))-Minc-i)):
                if (t[i] != t[i+1]):
                    p, res, aa, aa1, aa3 = np.polyfit(t_log[i:i+j],
                                                      MSD_log_in[i:i+j], 1,
                                                      full=True)
                    mlog = p[0]
                    if (mlog > (1-er_max) and mlog < (1+er_max) and abs(mbest-1) > abs(mlog-1)):
                        mbest = mlog
                        jbest = j
                        ibest = i

        # Make sure to return NaN (not included in np.nanmean() for averaging).
        if ibest == 'failed':
            D = np.nan
            t_fit = t[0]
            fit = MSD_in[0]

        else:
            D, b = np.polyfit(t[ibest:ibest+jbest],
                              MSD_in[ibest:ibest+jbest], 1)

            # Test box size to displacement comparison.
            if np.abs(MSD_in[ibest+jbest]-MSD_in[ibest]) < m**2 and type(m) is not bool:
                print('MSD fit is smaller than simulation box',
                      MSD_in[ibest+jbest]-MSD_in[ibest], 'versus', m**2)

            t_fit = t[ibest:ibest+jbest]
            fit = D*t_fit + b
        return D, t_fit, fit

    def repacking_results(self, D_array):
        """
        This function repacks the outputs of multiple runs. If a list with
        fitted transport properties is inputted, it will output the mean value,
        its standard deviation and the number of non-NaN type inputs. The
        output is packaged in such a way that it can be included in the results
        database immediatly.

        Parameters
        --------
        D_array : array of floats
            A set of transport properties, for example the D_self of 5
            equivalent runs, which have to be treated statistically.

        Returns
        -------
        list
            The returned list contains the mean, std and number of non-NaN type
            items in the inputted D_array.

        """
        D_mean = np.nanmean(D_array)
        D_std = np.nanstd(D_array)
        n = D_array.size - np.count_nonzero(np.isnan(D_array))
        return [D_mean, D_std, n]

def local_maximum_finder(data: np.ndarray, search_start: int, n_maxi: int) -> int:
    """
    Finds the index of a local maximum in a given data array.
    A local maximum is defined as a point in the array where the value is greater than its neighboring values within a specified range.
    Parameters:
    -----------
    data : np.ndarray
        A NumPy array of numerical values in which to search for a local maximum.
    search_start : int
        The index in the array from which to start the search for a local maximum.
    n_maxi : int
        The number of neighboring points to consider on either side of the current index when determining if it is a local maximum.
    Returns:
    --------
    int
        The index of the first local maximum found in the specified range. If no local maximum is found, it returns the initial value of `start`.
    """
    
    start = n_maxi + search_start
                    
    for idx in range(n_maxi + search_start, len(data) - n_maxi):
        if all(data[idx] > data[idx - i] for i in range(1, n_maxi + 1)) and all(data[idx] > data[idx + i] for i in range(1, n_maxi + 1)):
            start = idx
            break
                        
    return start


def read(datafile: str, export: str) -> pd.DataFrame:
    """
    This function reads the OCTP output files and reshapes it in a way that
    pandas can read the data effectively. The use of a temporary file is
    chosen as to not permanently edit the OCTP output files for other uses.

    Parameters
    ----------
    datafile : str
        The name of the OCTP output file.
    export : str
        The name of the temporary file which will be read.

    Returns
    -------
    df : dataframe
        A pandas dataframe which makes it possible to access the correct OCTP
        data needed for fitting.

    """
    inputFile = open(datafile, 'r')
    exportFile = open(export, 'w')
    row = 0
    for i, line in enumerate(inputFile):
        if line.lstrip()[:5] == '#Time':
            row = i
        new_line1 = line.replace('#', '').lstrip()
        new_line2 = new_line1.replace('\t', ' ').lstrip()
        exportFile.write(new_line2)

    inputFile.close()
    exportFile.close()

    df = pd.read_csv('tmp', sep=r'\s+', header=row)
    os.remove('tmp')
    return df



def cond_NE(octp, ion_names, ion_charges, YH_correction=True, ):
    
    # importing the correct properties Yes
    N = [octp.N_per_group[octp.groups.index(name)] for name in ion_names]

    V = octp.results['Volume/[m^3]'][0]
    V_err = octp.results['Volume/[m^3]'][1]
    V = unc.ufloat(V, V_err)

    T = octp.results['Temperature/[K]'][0]
    T_err = octp.results['Temperature/[K]'][1]
    T = unc.ufloat(T, T_err)

    if YH_correction is True:
        cor = 'YH_cor '
    else:
        cor = ''

    cond_NE = unc.ufloat(0, 0)
    for i in range(len(ion_names)):
        Di = octp.results['Self diffusivity '+cor+ion_names[i]+'/[m^2/s]'][0]
        Di_err = octp.results['Self diffusivity '+cor+ion_names[i]+'/[m^2/s]'][1]
        D = unc.ufloat(Di, Di_err)

        cond_NE += D*N[i]*(ion_charges[i]*co.e)**2/(co.k*T*V)

    words = 'E conduct NE' + cor + '/[S/m]'
    octp.results[words] = [cond_NE.n, cond_NE.s, len(octp.f_runs)]


def cond_Ons(octp, ion_names, ion_charges):
    # importing the correct properties
    N = sum(octp.N_per_group)
    V = octp.results['Volume/[m^3]'][0]
    V_err = octp.results['Volume/[m^3]'][1]
    V = unc.ufloat(V, V_err)
    T = octp.results['Temperature/[K]'][0]
    T_err = octp.results['Temperature/[K]'][1]
    T = unc.ufloat(T, T_err)

    prefactor = (co.e**2 * N) / (co.k * T * V)

    cond_Ons = unc.ufloat(0, 0)

    for i, (name_i, z_i) in enumerate(zip(ion_names, ion_charges)):
        for j, (name_j, z_j) in enumerate(zip(ion_names, ion_charges)):
            if j < i:
                continue  # use only upper triangle; off-diagonal counted with factor 2

            # Try both orderings for the key
            key = f'Onsager {name_i}{name_j}/[m^2/s]'
            alt_key = f'Onsager {name_j}{name_i}/[m^2/s]'
            if key in octp.results:
                Ons_val = octp.results[key]
            elif alt_key in octp.results:
                Ons_val = octp.results[alt_key]
            else:
                raise KeyError(f"Onsager coefficient for pair ({name_i}, {name_j}) not found "
                               f"under '{key}' or '{alt_key}'")

            Ons = unc.ufloat(Ons_val[0], Ons_val[1])
            sig = Ons * z_i * z_j * prefactor

            # Store individual contributions
            if i == j:
                label = f'sig {name_i}{name_j}/[S/m]'
                octp.results[label] = [sig.n, sig.s, len(octp.f_runs)]
                cond_Ons += sig
            else:
                label = f'sig {name_i}{name_j}/[S/m]'
                octp.results[label] = [sig.n, sig.s, len(octp.f_runs)]
                cond_Ons += 2 * sig  # off-diagonal appears twice (ij and ji)

    octp.results['E conduct Ons/[S/m]'] = [cond_Ons.n, cond_Ons.s, len(octp.f_runs)]