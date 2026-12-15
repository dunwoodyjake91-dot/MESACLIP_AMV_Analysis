# Spectral and Spatial Analysis of Modeled AMV

This project examines Atlantic Multidecadal Variability (AMV) using the high resolution CESM MESACLIP simulation. I am identifying decadal to multidecadal variability and examining how positive and negative phases of AMV influence sea surface temperature and salinity in the North Atlantic. Spectral analysis is conducted using the multitaper method (MTM) and an approximate AR(1) confidence bound. Annual and seasonal SST variability is also examined using empirical orthogonal function (EOF) analysis. The relatively short model record limits the interpretation of longer multidecadal periods.



**Research Question:** What are the dominant timescales of AMV within the MESACLIP simulation, and how do North Atlantic sea surface temperature and salinity vary spatially and seasonally between positive and negative AMV phases?



## Model Output 

Model output can be obtained from the NSF NCAR Geoscience Data Exchange (GDEX). Monthly sea surface temperature (SST) and sea surface salinity (SSS) output from the high resolution CESM MESACLIP RCP8.5 Member 1 simulation are used. The simulation spans 2006–2100 at a ocean resolution of 0.1°. This portion of the simulation is a future climate projection rather than a historical reconstruction.



* https://gdex.ucar.edu/datasets/d651009/ (General Webpage)
* Model Output: https://gdex.ucar.edu/datasets/d651009/dataaccess/?view=filelist\&gindex=143 (Filter List to Download Model Output)

Navigate to **BRCP85 Member 1 Ocean Monthly Files** and select **Web Download**. Enter the following filters individually into the File name filter search bar:

* SST: `*.pop.h.SST.*.nc`
* SSS: `*.pop.h.SSS.*.nc`

Each filter returns 10 NetCDF files spanning January 2006 through December 2100. NetCDF model output files are stored locally and excluded from GitHub because of their size (16.5 GB for SST and 14.2 GB for SSS).


### Temporary Cloud Access

A temporary Google Drive link containing all required SST and SSS model output files is provided in the `DATA/Temp Data Folder.txt` file. This link will eventually be removed due to cloud storage limitations.


## Repository

* Code: Python script, Jupyter notebook and Conda environment file.
* Figures: Generated figures and PowerPoint presentation.
* DATA: Saved AMV index and location for the downloaded NetCDF files.


The data folder pathway must be adjusted in the run settings to match the location of the downloaded files.

The Python analysis also requires the previously calculated MATLAB AMV index (`AMV_index_MESACLIP_BRCP85_member_1.mat`) in the data folder.



## Running the Analysis

The analysis was developed in Spyder and converted to a Jupyter notebook for review. Both files should be kept in the same folder.

The Conda environment can be created using the included mesaclip-spyder.yml file.



True/False settings are included in Section 2 to allow individual portions of the analysis to be run without regenerating all figures.



* EOF\_ONLY = True: Runs the annual and seasonal EOF analysis.
* SPECTRUM\_ONLY = True: Runs only the spectral analysis.
* MAKE\_COMPOSITE\_MAPS = False: Skips generating the positive and negative AMV anomaly maps.
* EOF_TARGETS = ("SST", "SSS")


To run the entire analysis, set EOF\_ONLY and SPECTRUM\_ONLY to False and MAKE\_COMPOSITE\_MAPS to True. The complete analysis may take several minutes depending on the computer.



Before running the analysis, locate DATA_FOLDER in Section 2 of the Python script or Jupyter notebook. Change this pathway to the folder on your computer containing the downloaded SST and SSS NetCDF files and the saved MATLAB AMV index (.mat file). This allows the script to locate and read the required data without modifying the rest of the code.



## Model Reference

Chang, P., et al. (2020). An unprecedented set of high-resolution Earth system simulations for understanding multiscale interactions in climate variability and change. *Journal of Advances in Modeling Earth Systems, 12*, e2020MS002298. https://doi.org/10.1029/2020MS002298



Enfield, D. B., Mestas-Nuñez, A. M., \& Trimble, P. J. (2001). The Atlantic Multidecadal Oscillation and its relation to rainfall and river flows in the continental U.S. Geophysical Research Letters, 28, 2077–2080. https://doi.org/10.1029/2000GL012745



Frankcombe, L. M., von der Heydt, A., \& Dijkstra, H. A. (2010). North Atlantic multidecadal climate variability: An investigation of dominant time scales and processes. Journal of Climate, 23, 3626–3638. https://doi.org/10.1175/2010JCLI3471.1

