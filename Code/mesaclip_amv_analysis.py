# %% [markdown]
# # MESACLIP BRCP85 Member 1 – Atlantic Multidecadal Variability
# Source: NSF NCAR Geoscience Data Exchange (GDEX), dataset d651009.
# https://gdex.ucar.edu/datasets/d651009/
# Monthly sea surface temperature (SST) and salinity (SSS), 2006–2100.
# This is the high-resolution CESM RCP8.5 projection, not a historical reconstruction.

# %% [markdown]
# ## 1. Import packages
# Import the packages used to read the data, run the analysis and generate the figures.

# %%
from dataclasses import dataclass
from pathlib import Path
import re
import os
import subprocess
import sys
import tempfile

import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FixedFormatter, NullFormatter
import numpy as np
from scipy.interpolate import LinearNDInterpolator
from scipy.io import loadmat
from scipy.signal.windows import dpss
from scipy.stats import chi2
from scipy.spatial import cKDTree


# %% [markdown]
# ## 2. Data location and run settings
# The data are stored on the Seagate drive in the project folder. Set the toggles here to
# control which figures are generated; spectrum-only takes priority over EOF-only.

# %%
# Keep the notebook and this script in Code/Python Scripts.
# In Jupyter, the working directory should be the folder containing both files.
SCRIPT_PATH = (Path(__file__).resolve() if "__file__" in globals()
               else (Path.cwd() / "mesaclip_amv_analysis.py").resolve())

# Change DATA_FOLDER if the data are stored somewhere else.
DATA_FOLDER = (SCRIPT_PATH.parents[2] / "DATA - NC Files" /
               "MESACLIP BRCP85 member 1 Ocean Monthly Files")
# True skips the long full-analysis workflow and runs the EOF figures only.
EOF_ONLY = True
# True runs only the spectral analysis, without reading the large NetCDF files.
# This takes priority over EOF_ONLY.
SPECTRUM_ONLY = False
# False skips the slow positive/negative anomaly-map figure rendering.
MAKE_COMPOSITE_MAPS = False
# Keep the same EOF grid spacing as before (every third model grid cell).
EOF_STRIDE = 3
EOF_PERIODS = ("Annual", "DJF", "MAM", "JJA", "SON")
# Choose which variable to use for the EOFs. Use ("SST", "SSS") for both.
#EOF_TARGETS = ("SST", "SSS")
EOF_TARGETS = ("SSS",)
#EOF_TARGETS = ("SST",)
# Test annual lags from -20 to +20 years for SSS PC1 and AMV.
SSS_MAX_LAG = 20
# True makes a cleaner two-panel SSS figure: original PC1 vs AMV on top,
# and lag-adjusted PC1 vs AMV below.
MAKE_SSS_CONDENSED_FIGURES = True
# False skips the five original SSS map-plus-time EOF figures when I only want
# the lag story. Set this to True if I want to keep those maps too.
KEEP_SSS_EOF_MAPS = False
# True also plots the older lag-aligned SSS EOF map figures.
MAKE_LAG_ALIGNED_EOFS = False


# Set EOF_ONLY and SPECTRUM_ONLY to False and MAKE_COMPOSITE_MAPS to True for the full run.
# Set EOF_TARGETS to ("SST", "SSS") to include both sets of EOF figures.
# If run its full length it will take multiple minutes to process

# Map bounds go west, east, south, north. Negative longitude means west.
ATLANTIC = (-100, 0, 30, 70)
NEWFOUNDLAND = (-65, -45, 42, 55)
ANNUAL_REGION = (-65, -40, 40, 55)
SEASONS = ("DJF", "MAM", "JJA", "SON")
PHASES = ("Positive AMV", "Negative AMV")
# Keep the folder names spelled exactly like they are on the drive.
VARIABLES = {"SST": ("SST", "°C", "sea surafce temperature"),
             "SSS": ("Salinity", "g/kg", "sea surface salanity")}
DAYS_PER_MONTH = np.array([31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31])
# These are the two Merrits Harbour core sites marked on the zoom maps.
CORE_NAMES = ("MH2-D2", "MH1-D1")
CORE_LON = np.array([-54.623877, -54.63220])
CORE_LAT = np.array([49.636997, 49.63657])
RED, BLUE, GREEN, PURPLE = plt.get_cmap("Set1").colors[:4]


# %% [markdown]
# ## 3. Read the NetCDF files and ocean grid
# Find the SST and SSS files and check that the years are continuous. Only read the part of
# the ocean grid needed for the North Atlantic analysis.

# %%
@dataclass
class OceanGrid:
    longitude: np.ndarray
    latitude: np.ndarray
    inside: np.ndarray
    rows: slice
    columns: slice


def read_netcdf(dataset, variable, **selection):
    """Read masked values as NaN, in time × latitude × longitude order."""
    # Use the dimension names so the files can store their axes in a different order.
    source = dataset.variables[variable]
    index = tuple(selection.get(axis, slice(None)) for axis in source.dimensions)
    remaining = [axis for axis, item in zip(source.dimensions, index)
                 if isinstance(item, slice)]
    order = [remaining.index(axis) for axis in ("time", "nlat", "nlon")
             if axis in remaining]
    dtype = np.float32 if variable in VARIABLES else np.float64
    values = np.ma.asarray(source[index], dtype=dtype).filled(np.nan)
    return values.transpose(order)


def discover_files(folder, variable, years):
    """Validate January-to-December file ranges against the saved index."""
    files = sorted((folder / VARIABLES[variable][2]).glob(f"*.{variable}.*.nc"))
    if not files:
        files = sorted(folder.rglob(f"*.{variable}.*.nc"))
    # Check for skipped or overlapping years before reading the monthly data.
    blocks = []
    expected = int(years[0])
    for path in files:
        match = re.search(r"\.(\d{4})01-(\d{4})12\.nc$", path.name)
        if match is None:
            raise ValueError(f"Unexpected date range in {path.name}")
        first, last = map(int, match.groups())
        if first != expected or last < first:
            raise ValueError(f"Expected {variable} to resume in {expected}: {path.name}")
        blocks.append((path, first, last))
        expected = last + 1
    if expected != years[-1] + 1:
        raise ValueError(f"{variable} files do not cover {years[0]}–{years[-1]} in {folder}")
    return blocks


def in_bounds(longitude, latitude, bounds):
    west, east, south, north = bounds
    return ((longitude >= west) & (longitude <= east) &
            (latitude >= south) & (latitude <= north))


def load_grid(path, bounds):
    from netCDF4 import Dataset

    with Dataset(path) as dataset:
        # Wrap longitude to the -180 to 180 range so the Atlantic bounds work.
        lon = (read_netcdf(dataset, "TLONG") + 180) % 360 - 180
        lat = read_netcdf(dataset, "TLAT")
    inside = in_bounds(lon, lat, bounds)
    row, col = np.where(inside)
    if not row.size:
        raise ValueError(f"No grid cells inside {bounds}: {path.name}")
    # Read the smallest box that covers the map. The mask trims cells outside it.
    rows = slice(row.min(), row.max() + 1)
    columns = slice(col.min(), col.max() + 1)
    return OceanGrid(lon[rows, columns], lat[rows, columns],
                     inside[rows, columns], rows, columns)


# %% [markdown]
# ## 4. AMV index and phase selection
# Use an 11-year running average to select positive and negative AMV years using ±1
# standard deviation. The local linear detrending function is used where a trend needs to
# be removed.

# %%
def smooth_centered(values, width=11):
    """Match MATLAB movmean(...,'omitnan'), with incomplete endpoints masked."""
    # Each value uses the year itself plus five years on either side by default.
    windows = np.lib.stride_tricks.sliding_window_view(values, width)
    valid = np.isfinite(windows)
    count = valid.sum(axis=1)
    interior = np.full(count.shape, np.nan)
    np.divide(np.where(valid, windows, 0).sum(axis=1), count,
              out=interior, where=count > 0)
    result = np.full(len(values), np.nan)
    half = width // 2
    result[half:-half] = interior
    return result


def local_linear_residual(values, years):
    """Fit each column using its available observations."""
    values = np.asarray(values, dtype=float)
    residual = np.full_like(values, np.nan)
    for column in range(values.shape[1]):
        valid = np.isfinite(values[:, column])
        if valid.sum() >= 2:
            fit = np.polyfit(years[valid], values[valid, column], 1)
            residual[valid, column] = values[valid, column] - np.polyval(fit, years[valid])
    return residual


def select_phases(values):
    smoothed = smooth_centered(values)
    usable = np.isfinite(values) & np.isfinite(smoothed)
    # Positive and negative years are at least one SD from zero on the smoothed index.
    threshold = np.std(smoothed[usable], ddof=1)
    if not np.isfinite(threshold) or threshold <= 0:
        raise ValueError("The smoothed AMV index needs nonzero variance.")
    positive = usable & (smoothed >= threshold)
    negative = usable & (smoothed <= -threshold)
    return smoothed, threshold, positive, negative


# %% [markdown]
# ## 5. Seasonal and annual anomalies
# Calculate the positive and negative AMV composites relative to the mean of all years.
# Read one year at a time so the entire dataset does not have to be loaded into memory; DJF
# uses December from the previous year.

# %%
def composite(sums, counts):
    """Return the two phase means minus their shared climatology."""
    means = np.full(sums.shape, np.nan)
    np.divide(sums, counts, out=means, where=counts > 0)
    # Subtract the all-years average from each phase average to get the anomalies.
    return means[1:] - means[0]


def accumulate(sums, counts, values, groups, inside):
    valid = np.isfinite(values) & inside
    clean = np.where(valid, values, 0)
    for group in groups:
        sums[group] += clean
        counts[group] += valid


def analyze_ocean(blocks, variable, grid, years, positive, negative, *,
                  annual=False, eof_stride=None):
    """Read each regional year once for seasonal means and optional JJA EOF."""
    from netCDF4 import Dataset

    # Keep running totals for all years, positive years, and negative years.
    shape = grid.inside.shape
    sums = np.zeros((3, 4, *shape))
    counts = np.zeros(sums.shape, dtype=np.uint16)
    annual_sums = np.zeros((3, *shape)) if annual else None
    annual_counts = np.zeros((3, *shape), dtype=np.uint16) if annual else None
    annual_mask = in_bounds(grid.longitude, grid.latitude, ANNUAL_REGION) if annual else None
    previous_december = np.full(shape, np.nan, dtype=np.float32)
    eof_samples = []

    for path, first, last in blocks:
        print(f"Reading {variable}: {first}–{last}", flush=True)
        with Dataset(path) as dataset:
            if len(dataset.dimensions["time"]) != 12 * (last - first + 1):
                raise ValueError(f"Record count does not match filename: {path.name}")
            for year in range(first, last + 1):
                # Read one year at a time so the whole NetCDF stays out of memory.
                month_start = (year - first) * 12
                monthly = read_netcdf(dataset, variable,
                                      time=slice(month_start, month_start + 12),
                                      nlat=grid.rows, nlon=grid.columns)
                # Use last December for DJF. Skip the first winter because that December is missing.
                seasonal = np.stack(((previous_december + monthly[0] + monthly[1]) / 3,
                                     monthly[2:5].mean(axis=0),
                                     monthly[5:8].mean(axis=0),
                                     monthly[8:11].mean(axis=0)))
                previous_december = monthly[11].copy()
                index = year - years[0]
                groups = [0]
                if positive[index]:
                    groups.append(1)
                if negative[index]:
                    groups.append(2)
                accumulate(sums, counts, seasonal, groups, grid.inside)
                if annual:
                    # Weight the annual mean by the number of days in each month.
                    annual_mean = np.einsum("m,mij->ij", DAYS_PER_MONTH / 365, monthly)
                    accumulate(annual_sums, annual_counts, annual_mean, groups, annual_mask)
                if eof_stride is not None:
                    eof_samples.append(seasonal[2, ::eof_stride, ::eof_stride].copy())

    annual_result = composite(annual_sums, annual_counts) if annual else None
    eof_data = np.stack(eof_samples) if eof_stride is not None else None
    return composite(sums, counts), annual_result, eof_data


# %% [markdown]
# ## 6. Interpolate and plot anomaly maps
# Put the model data onto a regular plotting grid while keeping land masked. Generate North
# Atlantic maps and zoomed maps near Newfoundland using consistent seasonal color limits
# for each variable.

# %%
class ContourGrid:
    """Interpolate ocean data to a regular display grid and mask land."""

    def __init__(self, grid, bounds):
        self.grid = grid
        self.inside = grid.inside & np.isfinite(grid.longitude) & np.isfinite(grid.latitude)
        west, east, south, north = bounds
        self.lon, self.lat = np.meshgrid(np.arange(west, east + 0.125, 0.25),
                                        np.arange(south, north + 0.125, 0.25))
        self.target = np.column_stack((self.lon.ravel(), self.lat.ravel()))
        coords = np.column_stack((grid.longitude[self.inside], grid.latitude[self.inside]))
        self.nearest = cKDTree(coords).query(self.target)[1]
        self.previous_valid = None
        self.interpolator = None

    def interpolate(self, fields):
        if fields.ndim == 2:
            fields = fields[None, ...]
        valid = self.inside & np.all(np.isfinite(fields), axis=0)
        if np.count_nonzero(valid) < 3:
            raise ValueError("Too few wet cells to make the contour map.")
        values = fields[:, valid].T
        if self.previous_valid is not None and np.array_equal(valid, self.previous_valid):
            self.interpolator.values = np.ascontiguousarray(values, dtype=float)
        else:
            coords = np.column_stack((self.grid.longitude[valid], self.grid.latitude[valid]))
            self.interpolator = LinearNDInterpolator(coords, values)
            self.previous_valid = valid
        mapped = self.interpolator(self.target)
        # Mask spots whose nearest model cell is land or missing.
        mapped[~valid[self.inside][self.nearest]] = np.nan
        return mapped.T.reshape((len(fields), *self.lon.shape))


def new_figure(name, *args, **kwargs):
    plt.close(name)
    with plt.ioff():
        return plt.subplots(*args, num=name, layout="constrained", **kwargs)


def draw_map(ax, mesh, values, bounds, color_limit, markers=True):
    # Clip display values to make the provided endpoint colors explicit.
    levels = np.linspace(-color_limit, color_limit, 121)
    cmap = plt.get_cmap("RdBu_r", 11)
    picture = ax.contourf(mesh.lon, mesh.lat, np.clip(values, -color_limit, color_limit),
                          levels=levels, cmap=cmap)
    ax.coastlines(resolution="50m", color="black", linewidth=0.65, zorder=3)
    west, east, south, north = bounds
    ax.set(xlim=(west, east), ylim=(south, north),
           xticks=np.linspace(west, east, 5), yticks=np.linspace(south, north, 5),
           xlabel="Longitude (°)", ylabel="Latitude (°N)")
    ax.set_aspect(1 / np.cos(np.deg2rad((south + north) / 2)))
    ax.set_anchor("C")
    if markers and bounds == NEWFOUNDLAND:
        ax.plot(CORE_LON[0], CORE_LAT[0], "mo", fillstyle="none", zorder=4)
        ax.plot(CORE_LON[1], CORE_LAT[1], "k.", zorder=5)
        for lon, label, height, color in zip(CORE_LON, CORE_NAMES, (50.05, 49.83), ("m", "k")):
            ax.text(lon, height, label, color=color, ha="center", fontsize=8, zorder=6)
    return picture


def plot_composites(grid, seasonal, annual, variable, counts):
    import cartopy.crs as ccrs

    label, units, _ = VARIABLES[variable]
    mesh = ContourGrid(grid, ATLANTIC)
    # Use the same color scale for each season and view of this variable.
    seasonal_limit = 0.6 if variable == "SSS" else 3.0
    for season, fields in zip(SEASONS, seasonal.transpose(1, 0, 2, 3)):
        mapped = mesh.interpolate(fields)
        for view, bounds in (("North Atlantic", ATLANTIC), ("Newfoundland", NEWFOUNDLAND)):
            name = f"{season} {variable} anomalies - {view}"
            fig, axes = new_figure(name, 1, 2, figsize=(12, 5.6),
                                   subplot_kw={"projection": ccrs.PlateCarree()})
            for ax, values, phase, count in zip(axes, mapped, PHASES, counts):
                picture = draw_map(ax, mesh, values, bounds, seasonal_limit)
                ax.set_title(f"{phase} ({count} years)")
            fig.colorbar(picture, ax=axes, shrink=0.85, label=f"{label} anomaly ({units})")
            fig.suptitle(f"MESACLIP {season} {label} anomalies | {view}")
            show_figure(fig)
    if annual is not None:
        # Annual map interpolates from its larger Newfoundland data window.
        annual_mesh = ContourGrid(grid, ANNUAL_REGION)
        mapped = annual_mesh.interpolate(annual)
        limit = max(0.6, np.ceil(np.nanmax(np.abs(annual)) * 10) / 10)
        fig, axes = new_figure("Annual SSS anomalies - Newfoundland", 1, 2,
                               figsize=(12, 5.6), subplot_kw={"projection": ccrs.PlateCarree()})
        for ax, values, phase, count in zip(axes, mapped, PHASES, counts):
            picture = draw_map(ax, annual_mesh, values, NEWFOUNDLAND, limit)
            ax.set_title(f"{phase} ({count} years)")
        fig.colorbar(picture, ax=axes, shrink=0.85, label="Salinity anomaly (g/kg)")
        fig.suptitle("MESACLIP annual sea surface salinity anomalies near Newfoundland")
        show_figure(fig)


# %% [markdown]
# ## 7. Plot the AMV index
# Show the annual index, its running average and the years selected for each AMV phase.

# %%
def plot_amv(years, annual, smoothed, threshold, positive, negative):
    fig, ax = new_figure("Annual AMV index", figsize=(11, 4))
    ax.plot(years, annual, color=BLUE, label="Annual index")
    ax.plot(years, smoothed, color=RED, lw=2, label="11-year running average")
    for year in years[~np.isfinite(annual)]:
        ax.axvline(year, color="k", ls=":", label=f"{year} annual value missing")
    ax.axhline(0, color="k", lw=0.7)
    ax.set(title="Atlantic Multidecadal Variability | MESACLIP RCP8.5 Member 1",
           xlabel="Year", ylabel="AMV index (°C)")
    ax.legend()
    ax.grid(alpha=0.25)
    show_figure(fig)

    fig, ax = new_figure("AMV phase selection", figsize=(11, 4))
    finite = np.isfinite(annual)
    ax.bar(years[finite], annual[finite], width=0.9, alpha=0.45,
           color=np.where(annual[finite, None] >= 0, [RED], [BLUE]))
    ax.plot(years, smoothed, color="k", label="11-year running average")
    for phase, mask, sign, color in zip(PHASES, (positive, negative), (1, -1), (RED, BLUE)):
        ax.axhline(sign * threshold, linestyle="--", color=color, alpha=0.65)
        ax.scatter(years[mask], smoothed[mask], c=[color], s=25, edgecolors="k",
                   linewidths=0.4, zorder=3, label=f"{phase} ({mask.sum()} years)")
    for year in years[~finite]:
        ax.axvline(year, color="k", ls=":")
    ax.axhline(0, color="k", lw=0.7)
    ax.set(title="MESACLIP RCP8.5 Member 1 AMV phase selection",
           xlabel="Year", ylabel="AMV index (°C)")
    ax.legend()
    ax.grid(alpha=0.25)
    show_figure(fig)


# %% [markdown]
# ## 8. Compare SST and salinity near Merrits Harbour
# Find the closest shared wet model cell to the two core sites. Compare summer SST and SSS
# with and without local linear trends, and calculate monthly lag correlations.

# %%
def shared_core_cell(grids, seasonal_fields):
    """Match SST and SSS model coordinates, then choose the nearest wet cell."""
    indices, coordinates = [], []
    lon, lat = CORE_LON.mean(), CORE_LAT.mean()
    for grid, fields in zip(grids, seasonal_fields):
        usable = (np.all(np.isfinite(fields), axis=(0, 1)) &
                  (np.abs(grid.longitude - lon) < 1) & (np.abs(grid.latitude - lat) < 1))
        row, col = np.where(usable)
        indices.append(np.column_stack((row + grid.rows.start, col + grid.columns.start)))
        coordinates.append(np.round(np.column_stack((grid.longitude[usable],
                                                      grid.latitude[usable])).astype(float), 6))
    # Match by location so SST and SSS come from the same cell near both cores.
    lookup = {tuple(point): i for i, point in enumerate(coordinates[1])}
    matches = [(i, lookup[tuple(point)]) for i, point in enumerate(coordinates[0])
               if tuple(point) in lookup]
    if not matches:
        raise ValueError("No shared wet SST and SSS cell found within 1° of the cores.")
    match_indices = np.asarray(matches)
    points = coordinates[0][match_indices[:, 0]]
    distances = 111.2 * np.hypot((points[:, 0] - lon) * np.cos(np.deg2rad(lat)),
                                 points[:, 1] - lat)
    closest = int(distances.argmin())
    cells = tuple(tuple(index[pick]) for index, pick in zip(indices, match_indices[closest]))
    return cells, distances[closest]


def read_point_series(blocks, variable, cell):
    from netCDF4 import Dataset

    records = []
    for path, _, _ in blocks:
        with Dataset(path) as dataset:
            records.append(read_netcdf(dataset, variable, nlat=int(cell[0]), nlon=int(cell[1])))
    return np.concatenate(records)


def paired_correlation(x, y):
    valid = np.isfinite(x) & np.isfinite(y)
    if valid.sum() < 3 or np.std(x[valid]) == 0 or np.std(y[valid]) == 0:
        return np.nan
    return np.corrcoef(x[valid], y[valid])[0, 1]


def plot_core_diagnostics(years, months, positive, negative, distance):
    # Compare JJA at the shared cell before and after taking out the local trend.
    summer = months.reshape(-1, 12, 2)[:, 5:8].mean(axis=1)
    summer_residual = local_linear_residual(summer, years)
    spread = np.nanstd(summer, axis=0, ddof=1)
    fig, axes = new_figure("Summer SST and salinity detrending comparison", 2, 1,
                           figsize=(12, 7), sharex=True, sharey=True)
    for ax, values, title in zip(axes,
                                ((summer - np.nanmean(summer, axis=0)) / spread,
                                 summer_residual / spread),
                                ("Original summer anomalies", "After removing local linear trends")):
        for mask, color in ((positive, RED), (negative, BLUE)):
            for year in years[mask]:
                ax.axvspan(year - 0.5, year + 0.5, color=color, alpha=0.14, lw=0)
        ax.axhline(0, color="k", ls=":")
        ax.plot(years, values[:, 0], color=GREEN, label="SST")
        ax.plot(years, values[:, 1], color=PURPLE, label="Sea surface salinity")
        ax.set_title(title)
        ax.grid(alpha=0.25)
    axes[0].legend()
    axes[-1].set_xlabel("Year")
    fig.supylabel("Anomaly (original standard deviations)")
    fig.suptitle(f"Summer SST and salinity near the cores | Shared cell {distance:.1f} km away")
    # Keep the same AMV years in both comparisons so only the detrending changes.
    for label, data in (("Raw", summer), ("Detrended", summer_residual)):
        sst, sss = np.nanmean(data[positive], axis=0) - np.nanmean(data[negative], axis=0)
        print(f"{label} JJA positive minus negative: SST {sst:+.3f} °C, SSS {sss:+.3f} g/kg")
    show_figure(fig)

    by_year = months.reshape(-1, 12, 2)
    # Take out the usual value for each month, then remove the linear trend.
    monthly_anomalies = by_year - np.nanmean(by_year, axis=0)
    residuals = local_linear_residual(monthly_anomalies.reshape(-1, 2), np.arange(len(months)))
    lags = np.arange(-12, 13)
    correlations = []
    # Positive lag means the salinity value comes after the SST value.
    for lag in lags:
        indices = np.arange(max(0, -lag), min(len(months), len(months) - lag))
        correlations.append(paired_correlation(residuals[indices, 0], residuals[indices + lag, 1]))
    fig, ax = new_figure("Monthly SST-salinity lag correlation", figsize=(10, 4))
    ax.stem(lags, correlations, linefmt=BLUE, markerfmt="o", basefmt="k-")
    ax.axvline(0, color="k", ls=":")
    ax.set(title="Monthly SST and salinity near the cores | Seasonal cycle and trends removed",
           xlabel="Lag (months), positive means salinity follows SST", ylabel="Correlation")
    ax.grid(alpha=0.25)
    show_figure(fig)
    return summer, summer_residual, np.asarray(correlations)


# %% [markdown]
# ## 9. Prepare SST and SSS for the EOFs
# Read the selected variable once for the EOFs and calculate annual and seasonal means. Use
# every third grid cell to reduce memory use. The first DJF has no previous December and is
# excluded.

# %%
def read_eof_fields(blocks, grid, stride, variable="SST"):
    from netCDF4 import Dataset

    records = {name: [] for name in EOF_PERIODS}
    previous_december = None
    for path, first, last in blocks:
        print(f"Reading {variable} fields for EOFs: {first}–{last}", flush=True)
        with Dataset(path) as dataset:
            if len(dataset.dimensions["time"]) != 12 * (last - first + 1):
                raise ValueError(f"Record count does not match filename: {path.name}")
            for year in range(first, last + 1):
                month_start = (year - first) * 12
                monthly = read_netcdf(dataset, variable,
                                      time=slice(month_start, month_start + 12),
                                      nlat=grid.rows, nlon=grid.columns)
                annual = np.einsum("m,mij->ij", DAYS_PER_MONTH / 365, monthly)
                if previous_december is None:
                    djf = np.full_like(annual, np.nan)
                else:
                    djf = (previous_december + monthly[0] + monthly[1]) / 3
                previous_december = monthly[11].copy()
                records["Annual"].append(annual[::stride, ::stride].copy())
                records["DJF"].append(djf[::stride, ::stride].copy())
                records["MAM"].append(monthly[2:5].mean(axis=0)[::stride, ::stride].copy())
                records["JJA"].append(monthly[5:8].mean(axis=0)[::stride, ::stride].copy())
                records["SON"].append(monthly[8:11].mean(axis=0)[::stride, ::stride].copy())
    print(f"Finished reading annual and seasonal {variable} fields for the EOFs.", flush=True)
    return {name: np.stack(values) for name, values in records.items()}


# %% [markdown]
# ## 10. Calculate the EOF and PC1
# Remove the linear trend at each wet grid cell and use square-root cell-area weights.
# Calculate the variance explained and regress SST or SSS onto standardized PC1. The
# EOF1 pattern is in the original units per standard deviation of PC1.

# %%
def detrend_eof_block(values, time, time_sum_squares):
    # The complete annual records share one time axis, so fit their slopes together.
    values -= values.mean(axis=1, keepdims=True)
    slopes = np.einsum("ij,j->i", values, time) / time_sum_squares
    values -= slopes[:, None] * time
    return values


def calculate_eof(summers, inside, area):
    """Return weighted variance, annual PC1, and its physical spatial pattern."""
    field = summers.reshape(summers.shape[0], -1)
    if summers.ndim != 3 or summers.shape[1:] != area.shape or inside.shape != area.shape:
        raise ValueError("EOF data, area and grid mask do not match.")
    valid = (inside.ravel() &
             np.isfinite(area.ravel()) & (area.ravel() > 0) &
             np.all(np.isfinite(field), axis=0))
    # Only use wet cells with a complete record for the period and a known area.
    cells = np.flatnonzero(valid)
    if cells.size < 10:
        raise ValueError("Too few complete wet cells for the EOF.")
    # Use square-root area weights so each cell contributes variance by its area.
    weights = np.sqrt(area.ravel()[cells].astype(float))
    weights /= np.sqrt(np.mean(weights**2))
    # Build the covariance a block of cells at a time to keep memory down.
    chunks = np.array_split(np.arange(cells.size), (cells.size + 4095) // 4096)
    covariance = np.zeros((len(field), len(field)))
    time = np.arange(len(field), dtype=float)
    time -= time.mean()
    time_sum_squares = time @ time
    print(f"Building EOF covariance from {cells.size:,} wet cells.", flush=True)
    for chunk in chunks:
        weighted = detrend_eof_block(field.T[cells[chunk]].astype(float), time, time_sum_squares)
        weighted *= weights[chunk, None]
        covariance += weighted.T @ weighted
    print("EOF covariance complete. Solving for the modes.", flush=True)
    eigvals, modes = np.linalg.eigh(covariance / (len(field) - 1))
    eigvals = np.maximum(eigvals[::-1], 0)
    if eigvals[0] == 0:
        raise ValueError("No variance is available for the EOF.")
    # Variance explained is each mode’s share of the total. PC1 tracks EOF1 by year.
    variance = 100 * eigvals / eigvals.sum()
    pc1 = modes[:, -1] / modes[:, -1].std(ddof=1)
    print("Projecting PC1 back onto the ocean grid.", flush=True)
    pattern = np.full(valid.shape, np.nan)
    for chunk in chunks:
        indices = cells[chunk]
        residual = detrend_eof_block(field.T[indices].astype(float), time, time_sum_squares)
        # Convert PC1 back to a map in the original units per standard deviation of PC1.
        pattern[indices] = np.einsum("ij,j->i", residual, pc1) / (len(field) - 1)
    return variance, pc1, pattern.reshape(area.shape)


# %% [markdown]
# ## 11. Run the EOF calculation separately
# Run the numerical EOF calculation in a separate Python process so a failed calculation
# does not crash the main kernel. The temporary data files are removed automatically.

# %%
def eof_worker(input_file, output_file):
    # This runs in a separate Python process, not inside the Spyder kernel.
    with np.load(input_file, allow_pickle=False) as data:
        variance, pc1, pattern = calculate_eof(data["summers"], data["inside"], data["area"])
    np.savez(output_file, variance=variance, pc1=pc1, pattern=pattern)


def calculate_eof_safely(summers, grid, area, stride):
    # Use a temporary file to pass only the reduced ocean data to the worker.
    # The raw NetCDF files and the saved MATLAB index are not changed.
    with tempfile.TemporaryDirectory(prefix="mesaclip_eof_") as folder:
        input_file = Path(folder) / "input.npz"
        output_file = Path(folder) / "output.npz"
        np.savez(input_file, summers=summers,
                 inside=grid.inside[::stride, ::stride], area=area)
        # Limit numerical library threads before NumPy is imported in the worker.
        env = os.environ.copy()
        env["MPLBACKEND"] = "Agg"
        env["PYTHONIOENCODING"] = "utf-8"
        for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS",
                     "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
            env[name] = "1"
        print("Running EOF calculation in a separate Python process.", flush=True)
        command = [sys.executable, str(SCRIPT_PATH), "--eof-worker",
                   str(input_file), str(output_file)]
        try:
            worker = subprocess.run(command, env=env, capture_output=True, text=True,
                                    encoding="utf-8", errors="replace", timeout=180)
        except subprocess.TimeoutExpired as error:
            raise RuntimeError("EOF calculation exceeded 180 seconds. The worker was stopped.") from error
        if worker.stdout:
            print(worker.stdout, end="", flush=True)
        if worker.returncode != 0 or not output_file.is_file():
            raise RuntimeError(f"EOF worker failed (exit code {worker.returncode}).\n{worker.stderr}")
        with np.load(output_file, allow_pickle=False) as result:
            return result["variance"], result["pc1"], result["pattern"]


# %% [markdown]
# ## 12. Plot EOF1 and compare PC1 with AMV
# Plot the spatial pattern and compare the 11-year averages of PC1 and the detrended annual
# AMV index. The sign of each EOF is oriented to agree with AMV. SSS is compared to
# the same SST-derived AMV index, not a separate salinity index.

# %%
def map_eof_pattern(grid, pattern, stride):
    # Put the EOF on a regular plotting grid using the nearest model cell.
    # Include land in the lookup so missing values remain masked rather than filled.
    lon = grid.longitude[::stride, ::stride]
    lat = grid.latitude[::stride, ::stride]
    inside = grid.inside[::stride, ::stride]
    usable = inside & np.isfinite(lon) & np.isfinite(lat)
    west, east, south, north = ATLANTIC
    map_lon, map_lat = np.meshgrid(np.arange(west, east + 0.125, 0.25),
                                  np.arange(south, north + 0.125, 0.25))
    # Longitude distances are scaled to the middle latitude of the map.
    scale = np.cos(np.deg2rad((south + north) / 2))
    tree = cKDTree(np.column_stack((lon[usable] * scale, lat[usable])))
    distance, nearest = tree.query(np.column_stack((map_lon.ravel() * scale,
                                                    map_lat.ravel())))
    mapped = pattern[usable][nearest].copy()
    # Do not extrapolate far beyond the sampled model cells.
    mapped[distance > 0.75] = np.nan
    return map_lon, map_lat, mapped.reshape(map_lon.shape)


def build_smoothed_amv(years, annual_amv):
    return smooth_centered(local_linear_residual(annual_amv[:, None], years)[:, 0])


def new_eof_comparison_figure(period, variable, grid, pattern, variance, stride,
                              area_source, name):
    # Keep the same map and layout for the original and lag-aligned figures.
    import cartopy.crs as ccrs

    plt.close(name)
    with plt.ioff():
        fig = plt.figure(num=name, figsize=(10.5, 8.5),
                         layout="constrained")
    outer = fig.add_gridspec(2, 1, height_ratios=[1.0, 0.9])
    top = outer[0].subgridspec(1, 3, width_ratios=[0.07, 0.88, 0.05])
    map_ax = fig.add_subplot(top[0, 1], projection=ccrs.PlateCarree())
    cax = fig.add_subplot(top[0, 2])
    ax = fig.add_subplot(outer[1, 0])

    map_lon, map_lat, mapped = map_eof_pattern(grid, pattern, stride)
    limit = float(np.nanmax(np.abs(pattern)))
    picture = map_ax.pcolormesh(map_lon, map_lat, np.ma.masked_invalid(mapped),
                                cmap="RdBu_r", vmin=-limit, vmax=limit,
                                shading="nearest", rasterized=True)
    map_ax.coastlines(resolution="50m", color="black", linewidth=0.65)
    west, east, south, north = ATLANTIC
    map_ax.set(xlim=(west, east), ylim=(south, north),
               xticks=np.linspace(west, east, 5), yticks=np.linspace(south, north, 5),
               xlabel="Longitude (°)", ylabel="Latitude (°N)")
    map_ax.set_aspect(1 / np.cos(np.deg2rad((south + north) / 2)))
    map_ax.set_anchor("C")
    fig.colorbar(picture, cax=cax, label=f"{variable} ({VARIABLES[variable][1]} per SD of PC1)")
    area_note = " | estimated cell areas" if area_source != "TAREA" else ""
    map_ax.set_title(f"{period} {variable} EOF1 | {variance[0]:.1f}% of variance" + area_note)

    return fig, ax


def plot_eof_period(period, years, annual_amv, grid, area, fields, stride, area_source,
                    variable="SST", make_figure=True):
    time_valid = np.any(np.isfinite(fields.reshape(len(years), -1)), axis=1)
    if time_valid.sum() < 10:
        raise ValueError(f"Too few valid {period} years for the {variable} EOF.")
    variance, pc_valid, pattern = calculate_eof_safely(fields[time_valid], grid, area, stride)
    pc1 = np.full(len(years), np.nan)
    pc1[time_valid] = pc_valid
    amv = build_smoothed_amv(years, annual_amv)
    pc = smooth_centered(pc1)
    compare = np.isfinite(amv) & np.isfinite(pc)
    correlation = paired_correlation(pc[compare], amv[compare])
    if correlation < 0:
        pc1, pc, pattern, correlation = -pc1, -pc, -pattern, -correlation

    if make_figure:
        fig, ax = new_eof_comparison_figure(
            period, variable, grid, pattern, variance, stride, area_source,
            f"{period} {variable} EOF1 and AMV")

        if compare.sum() == 0:
            raise ValueError(f"No overlapping smoothed {period} PC1 and AMV values.")
        pc_standard = (pc - np.nanmean(pc[compare])) / np.nanstd(pc[compare], ddof=1)
        amv_standard = (amv - np.nanmean(amv[compare])) / np.nanstd(amv[compare], ddof=1)
        ax.plot(years, pc_standard, label=f"{period} {variable} PC1")
        ax.plot(years, amv_standard, label="Detrended AMV index")
        ax.axhline(0, color="k", ls=":")
        ax.set(title=f"11-year averages | PC1–AMV correlation: {correlation:.2f}",
               xlabel="Year", ylabel="Standard deviations")
        ax.legend()
        ax.grid(alpha=0.25)
        show_figure(fig)
    print(f"{period} {variable} EOF1: {variance[0]:.1f}% of variance; smoothed PC1–AMV r = {correlation:.2f}")
    return {"variance": variance, "pc1": pc1, "pattern": pattern,
            "correlation": correlation, "valid_years": years[time_valid]}


# %% [markdown]
# ## 13. Compare EOF variance by season
# Compare the first ten EOF modes for the annual and seasonal fields. The bar chart
# shows each period separately because the variance percentages from separate EOF analyses
# should not be added together.

# %%
def plot_eof_variance_summary(eof_results, variable="SST"):
    # Close the old summary if I am rerunning this figure in Spyder.
    plt.close(f"North Atlantic {variable} EOF variance by period")
    fig, ax = new_figure(f"North Atlantic {variable} EOF variance by period", figsize=(11, 5.6))
    modes = np.arange(1, 11)
    periods = list(EOF_PERIODS)
    width = 0.16
    offsets = (np.arange(len(periods)) - (len(periods) - 1) / 2) * width

    for offset, period in zip(offsets, periods):
        variance = eof_results[period]["variance"][:len(modes)]
        bars = ax.bar(modes + offset, variance, width=width, label=period,
                      edgecolor="black", linewidth=0.5)
        # Tilt the EOF1 percentages so the labels do not crowd each other.
        first_bar = bars[0]
        ax.annotate(f"{variance[0]:.1f}%",
                    (first_bar.get_x() + first_bar.get_width() / 2, variance[0]),
                    xytext=(0, 4), textcoords="offset points",
                    rotation=90, rotation_mode="anchor",
                    ha="left", va="center", fontsize=8)

    ax.set(xlabel="EOF mode", ylabel="Variance explained (%)",
           title=f"North Atlantic {variable} EOF variance explained")
    ax.set_xticks(modes)
    ax.set_xlim(0.5, 10.5)
    # Leave room above the bars for the angled percentage labels.
    maximum = max(np.max(eof_results[period]["variance"][:len(modes)])
                  for period in periods)
    ax.set_ylim(0, maximum * 1.15)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(ncol=2)
    show_figure(fig)


# %% [markdown]
# ## 13b. Compare the lag between AMV and salinity PC1
# Compare the detrended AMV index and SSS PC1 at different annual lags. A positive lag
# means salinity follows AMV. Compare the unsmoothed series and the same 11-year running
# averages used in the EOF figures. The EOF sign is kept the same as in the maps.
# The peak correlations are descriptive; smoothing and the short record limit their
# statistical interpretation.

# %%
def annual_lag_correlation(amv, pc1, lags):
    # Match AMV in year t with salinity PC1 in year t + lag.
    # Do not wrap the end of the record back to the beginning or fill missing years.
    amv = np.asarray(amv, dtype=float)
    pc1 = np.asarray(pc1, dtype=float)
    if amv.ndim != 1 or pc1.shape != amv.shape:
        raise ValueError("Lag correlation needs two series on the same annual time axis.")
    correlations = np.full(len(lags), np.nan)
    counts = np.zeros(len(lags), dtype=int)
    for i, lag in enumerate(lags):
        indices = np.arange(max(0, -lag), min(len(amv), len(amv) - lag))
        x, y = amv[indices], pc1[indices + lag]
        valid = np.isfinite(x) & np.isfinite(y)
        counts[i] = valid.sum()
        correlations[i] = paired_correlation(x, y)
    return correlations, counts


def plot_sss_lag_correlation(years, annual_amv, eof_results):
    # The PC1 series already has the local linear trends removed during the EOF calculation.
    amv = local_linear_residual(annual_amv[:, None], years)[:, 0]
    smoothed_amv = smooth_centered(amv)
    lags = np.arange(-SSS_MAX_LAG, SSS_MAX_LAG + 1)
    fig, axes = new_figure("SSS PC1 and AMV annual lag correlations", 2, 1,
                           figsize=(11, 8), sharex=True, sharey=True)
    outputs = {"lags": lags}
    for ax, mode, amv_series, title in zip(
            axes, ("annual", "smoothed"), (amv, smoothed_amv),
            ("Unsmoothed annual and seasonal PC1", "11-year running averages")):
        outputs[mode] = {}
        for period in EOF_PERIODS:
            pc1 = eof_results[period]["pc1"]
            if mode == "smoothed":
                pc1 = smooth_centered(pc1)
            r, counts = annual_lag_correlation(amv_series, pc1, lags)
            # Mark the largest signed correlation, not the largest absolute correlation.
            # Keep the original EOF sign rather than flipping it at each lag.
            peak_lag, peak_r = None, np.nan
            label = period
            if np.any(np.isfinite(r)):
                peak = int(np.nanargmax(r))
                peak_lag, peak_r = int(lags[peak]), float(r[peak])
                label = f"{period} ({peak_lag:+d} yr, r={peak_r:.2f})"
            line, = ax.plot(lags, r, lw=1.6, label=label)
            if peak_lag is not None:
                ax.scatter(peak_lag, peak_r, color=line.get_color(), s=30, zorder=4)
                print(f"SSS {period} {mode}: peak r={peak_r:.3f} at {peak_lag:+d} years "
                      f"({counts[peak]} paired years); zero-lag r={r[lags == 0][0]:.3f}")
            outputs[mode][period] = {"correlation": r, "paired_years": counts,
                                     "peak_lag": peak_lag, "peak_r": peak_r}
        ax.axhline(0, color="k", lw=0.8, ls=":")
        ax.axvline(0, color="k", lw=0.8, ls="--")
        ax.set(title=title, ylabel="Pearson correlation (r)", ylim=(-1, 1))
        ax.grid(alpha=0.25)
        ax.legend(loc="best", fontsize=9, ncol=2)
    axes[-1].set(xlabel="Lag (years) | Positive = salinity follows AMV",
                 xlim=(-SSS_MAX_LAG, SSS_MAX_LAG), xticks=np.arange(-SSS_MAX_LAG, SSS_MAX_LAG + 1, 5))
    fig.suptitle("North Atlantic SSS PC1 and detrended AMV lag correlation")
    show_figure(fig)
    return outputs


# %% [markdown]
# ## 13c. Compare SSS EOF1 with AMV after accounting for the lag
# Use the peak correlation from the 11-year lag analysis for each period. Shift PC1
# onto the AMV year axis and only plot years where both series are available. The
# original EOF map and variance do not change because only the time series is shifted.
# These are exploratory alignments using lags selected from the same model record.

# %%
def align_pc1_with_amv(amv, pc1, lag):
    # Positive lag matches AMV in year t with salinity in year t + lag.
    # Negative lag means salinity leads AMV. Do not wrap or extrapolate the record.
    amv = np.asarray(amv, dtype=float)
    pc1 = np.asarray(pc1, dtype=float)
    if amv.ndim != 1 or pc1.shape != amv.shape:
        raise ValueError("Alignment needs two series on the same annual time axis.")
    lag = int(lag)
    indices = np.arange(max(0, -lag), min(len(amv), len(amv) - lag))
    aligned = np.full_like(amv, np.nan)
    aligned[indices] = pc1[indices + lag]
    valid = np.isfinite(amv) & np.isfinite(aligned)
    return aligned, valid


def standardize_on_mask(series, valid):
    standardized = np.full(len(series), np.nan)
    valid = np.asarray(valid, dtype=bool)
    if valid.sum() < 2:
        return standardized
    sigma = np.nanstd(series[valid], ddof=1)
    if not np.isfinite(sigma) or sigma == 0:
        return standardized
    standardized[valid] = (series[valid] - np.nanmean(series[valid])) / sigma
    return standardized


def plot_sss_condensed_comparisons(years, annual_amv, eof_results):
    # Keep the focus on the delayed salinity response rather than the weak map patterns.
    amv = build_smoothed_amv(years, annual_amv)
    outputs = {}
    for period in EOF_PERIODS:
        original = eof_results[period]
        pc = smooth_centered(original["pc1"])
        compare = np.isfinite(amv) & np.isfinite(pc)
        original_r = paired_correlation(amv[compare], pc[compare])
        if not np.isfinite(original_r):
            original_r = original["correlation"]
        lag_result = eof_results["lag_correlation"]["smoothed"][period]
        lag = lag_result["peak_lag"]
        if lag is None:
            print(f"Skipping condensed {period} SSS comparison: no valid peak lag.", flush=True)
            continue
        aligned, valid = align_pc1_with_amv(amv, pc, lag)
        lag_r = paired_correlation(amv[valid], aligned[valid])
        if not np.isfinite(lag_r):
            print(f"Skipping condensed {period} SSS comparison: no valid lag-adjusted correlation.", flush=True)
            continue

        original_pc_standard = standardize_on_mask(pc, compare)
        original_amv_standard = standardize_on_mask(amv, compare)
        aligned_pc_standard = standardize_on_mask(aligned, valid)
        aligned_amv_standard = standardize_on_mask(amv, valid)

        name = f"{period} SSS and AMV comparison"
        fig, axes = new_figure(name, 2, 1, figsize=(10.5, 7.8), sharex=True)
        fig.suptitle(f"{period} SSS PC1 and detrended AMV")

        axes[0].plot(years, original_pc_standard, label=f"{period} SSS PC1")
        axes[0].plot(years, original_amv_standard, label="Detrended AMV index")
        axes[0].axhline(0, color="k", ls=":")
        axes[0].set(title=f"Original | r = {original_r:.2f}",
                    ylabel="Standard deviations",
                    xlim=(years[0], years[-1]))
        axes[0].legend()
        axes[0].grid(alpha=0.25)

        if lag > 0:
            lag_text = f"Lag-adjusted (+{lag} yr) | r = {lag_r:.2f}"
            pc_label = f"Lag-adjusted {period} SSS PC1 (+{lag} yr)"
        elif lag < 0:
            lag_text = f"Lag-adjusted ({lag} yr) | r = {lag_r:.2f}"
            pc_label = f"Lag-adjusted {period} SSS PC1 ({lag} yr)"
        else:
            lag_text = f"Lag-adjusted (0 yr) | r = {lag_r:.2f}"
            pc_label = f"Lag-adjusted {period} SSS PC1"
        axes[1].plot(years, aligned_pc_standard, label=pc_label)
        axes[1].plot(years, aligned_amv_standard, label="Detrended AMV index")
        axes[1].axhline(0, color="k", ls=":")
        axes[1].set(title=lag_text,
                    xlabel="Year | Positive lag means salinity follows AMV",
                    ylabel="Standard deviations",
                    xlim=(years[0], years[-1]))
        axes[1].legend()
        axes[1].grid(alpha=0.25)
        show_figure(fig)

        outputs[period] = {"original_correlation": original_r,
                           "lag": int(lag),
                           "lag_adjusted_correlation": lag_r,
                           "original_pc1_standardized": original_pc_standard,
                           "original_amv_standardized": original_amv_standard,
                           "aligned_pc1_standardized": aligned_pc_standard,
                           "aligned_amv_standardized": aligned_amv_standard,
                           "paired_years": years[valid]}
        print(f"{period} condensed SSS comparison: original r={original_r:.3f}; "
              f"lag-adjusted r={lag_r:.3f} at {lag:+d} years.", flush=True)
    return outputs


def plot_lag_aligned_sss_eofs(years, annual_amv, grid, stride, eof_results):
    amv = build_smoothed_amv(years, annual_amv)
    outputs = {}
    for period in EOF_PERIODS:
        original = eof_results[period]
        lag_result = eof_results["lag_correlation"]["smoothed"][period]
        lag = lag_result["peak_lag"]
        if lag is None:
            print(f"Skipping lag-aligned {period} SSS EOF: no valid peak lag.", flush=True)
            continue
        pc = smooth_centered(original["pc1"])
        aligned, valid = align_pc1_with_amv(amv, pc, lag)
        correlation = paired_correlation(amv[valid], aligned[valid])
        if not np.isfinite(correlation):
            print(f"Skipping lag-aligned {period} SSS EOF: no valid correlation.", flush=True)
            continue

        # Standardize both curves using only their overlapping years.
        pc_standard = np.full(len(years), np.nan)
        amv_standard = np.full(len(years), np.nan)
        pc_standard[valid] = ((aligned[valid] - aligned[valid].mean()) /
                              aligned[valid].std(ddof=1))
        amv_standard[valid] = ((amv[valid] - amv[valid].mean()) /
                               amv[valid].std(ddof=1))
        fig, ax = new_eof_comparison_figure(
            period, "SSS", grid, original["pattern"], original["variance"], stride,
            eof_results["eof_area_source"], f"{period} SSS EOF1 and AMV - lag aligned")
        if lag > 0:
            lag_text = f"SSS follows AMV by {lag} years"
        elif lag < 0:
            lag_text = f"SSS leads AMV by {-lag} years"
        else:
            lag_text = "Zero lag"
        ax.plot(years, pc_standard, label=f"{period} SSS PC1 (year t {lag:+d})")
        ax.plot(years, amv_standard, label="Detrended AMV index (year t)")
        ax.axhline(0, color="k", ls=":")
        ax.set(title=f"11-year averages | {lag_text} | r = {correlation:.2f}",
               xlabel="AMV year (t)", ylabel="Standard deviations",
               xlim=(years[0], years[-1]))
        ax.legend()
        ax.grid(alpha=0.25)
        show_figure(fig)
        outputs[period] = {"lag": lag, "correlation": correlation,
                           "paired_years": years[valid], "aligned_pc1": aligned,
                           "pc1_standardized": pc_standard,
                           "amv_standardized": amv_standard}
        print(f"{period} SSS lag-aligned EOF: {lag:+d} years, r={correlation:.3f} "
              f"({valid.sum()} paired years). Original zero-lag r={original['correlation']:.3f}",
              flush=True)
    return outputs


def run_eofs(years, annual_amv, grid, first_file, eof_fields, stride, area_info=None,
             variable="SST"):
    area, area_source = get_eof_area(first_file, grid, stride) if area_info is None else area_info
    results = {"eof_area_source": area_source}
    make_maps = not (variable == "SSS" and MAKE_SSS_CONDENSED_FIGURES and not KEEP_SSS_EOF_MAPS)
    for period in EOF_PERIODS:
        print(f"Calculating area-weighted {period} {variable} EOF.", flush=True)
        results[period] = plot_eof_period(period, years, annual_amv, grid, area,
                                          eof_fields[period], stride, area_source,
                                          variable=variable, make_figure=make_maps)
    plot_eof_variance_summary(results, variable=variable)
    if variable == "SSS":
        results["lag_correlation"] = plot_sss_lag_correlation(years, annual_amv, results)
        if MAKE_SSS_CONDENSED_FIGURES:
            results["condensed"] = plot_sss_condensed_comparisons(years, annual_amv, results)
        if MAKE_LAG_ALIGNED_EOFS:
            results["lag_aligned"] = plot_lag_aligned_sss_eofs(years, annual_amv, grid,
                                                                stride, results)
    return results


def analyze_eof_variable(years, annual_amv, blocks, grid, stride, variable):
    # Check cell areas before reading all 95 years from the drive.
    first_file = blocks[0][0]
    area_info = get_eof_area(first_file, grid, stride)
    fields = read_eof_fields(blocks, grid, stride, variable=variable)
    return run_eofs(years, annual_amv, grid, first_file, fields, stride,
                    area_info=area_info, variable=variable)


# %% [markdown]
# ## 14. Spectral analysis of the AMV index
# Use the multitaper method with a half-bandwidth of 3 and five Slepian tapers, following
# the NAO MATLAB spectral analysis. Compare against an approximate upper 95% bound for an
# AR(1) spectrum; crossings are exploratory rather than a formal significance test.

# %%
def mtm_ar1_spectrum(data, dt=1.0, bandwidth=3):
    # Match the MATLAB pmtm defaults: five Slepian tapers and adaptive weights.
    data = np.asarray(data, dtype=float)
    n = len(data)
    if n < 12 or not np.all(np.isfinite(data)) or np.var(data) <= 0:
        raise ValueError("MTM needs a finite, nonconstant time series.")
    nfft = max(256, 2 ** int(np.ceil(np.log2(n))))
    tapers, eigenvalues = dpss(n, bandwidth, Kmax=2 * bandwidth - 1,
                               return_ratios=True)
    spectra = np.abs(np.fft.rfft(tapers * data[None, :], n=nfft, axis=1))**2
    # Thomson adaptive weighting: iterate the spectrum and taper weights together.
    power = spectra[:2].mean(axis=0)
    eigenvalues = eigenvalues[:, None]
    broadband = np.mean(data**2)
    for _ in range(200):
        weights = np.sqrt(eigenvalues) * power / np.maximum(
            eigenvalues * power + (1 - eigenvalues) * broadband, np.finfo(float).tiny)
        squared = weights**2
        updated = np.sum(squared * spectra, axis=0) / np.maximum(
            squared.sum(axis=0), np.finfo(float).tiny)
        if np.max(np.abs(updated - power)) <= 1e-8 * max(np.max(power), broadband):
            power = updated
            break
        power = updated
    frequency = np.fft.rfftfreq(nfft, d=dt)
    # MATLAB returns power per radian/sample when no sampling rate is supplied.
    # Keep that scaling for both curves so the plot matches the professor's units.
    one_sided = np.ones_like(frequency)
    one_sided[1:-1] = 2
    power *= one_sided / (2 * np.pi)

    # Modified covariance AR(1): fit forward and backward prediction errors.
    previous, following = data[:-1], data[1:]
    phi = 2 * np.dot(previous, following) / (previous @ previous + following @ following)
    innovation = (np.mean((following - phi * previous)**2) +
                  np.mean((previous - phi * following)**2)) / 2
    ar1 = innovation / np.abs(1 - phi * np.exp(-2j * np.pi * frequency * dt))**2
    ar1 *= one_sided / (2 * np.pi)
    # Approximate the upper 95% AR PSD confidence bound used by pmcov.
    # MATLAB's exact internal confidence calculation has not been verified.
    dof = n - 1
    upper95 = ar1 * dof / chi2.ppf(0.025, dof)
    return frequency, power, ar1, upper95, phi


# %% [markdown]
# ## 15. Plot the spectrum and identify peaks
# Use the detrended annual AMV index before smoothing. Interpolate the missing 2023 value
# only for the spectrum, if needed, and plot periods from 50 to 3 years. With only 95 years
# of data, the longest periods are not well resolved.

# %%
def plot_spectrum(years, annual_amv):
    # Use annual SST-derived AMV before the 11-year moving average.
    # Keep the detrending and 2023-only gap treatment from our previous spectrum.
    residual = local_linear_residual(annual_amv[:, None], years)[:, 0]
    valid = np.isfinite(residual)
    missing = years[~valid]
    if missing.size and missing.tolist() != [2023]:
        raise ValueError(f"Unexpected missing annual AMV years: {missing.tolist()}")
    completed = np.interp(years, years[valid], residual[valid])
    if missing.size:
        print(f"Spectrum only: linearly interpolated missing AMV year {missing.tolist()}")
    dt = float(np.mean(np.diff(years)))
    if not np.allclose(np.diff(years), dt):
        raise ValueError("MTM requires regularly spaced years.")
    frequency, power, ar1, upper95, phi = mtm_ar1_spectrum(completed, dt)

    # Find the largest peak in each consecutive interval above the AR(1) bound.
    # Include the first interval as well as any interval at the edge of the plot.
    within_plot = (frequency >= 1 / 50) & (frequency <= 1 / 3)
    above = np.flatnonzero(within_plot & (power > upper95))
    groups = np.split(above, np.flatnonzero(np.diff(above) > 1) + 1)
    peaks = np.array([group[np.argmax(power[group])] for group in groups if group.size],
                     dtype=int)
    peak_periods = 1 / frequency[peaks]

    # Plot period in years on a reversed logarithmic axis, matching the NAO figure.
    # The spectral calculations still use frequency.
    fig, ax = new_figure("Annual AMV spectrum", figsize=(10, 5.5))
    positive = frequency > 0
    ax.loglog(1 / frequency[positive], power[positive], color="blue", lw=1,
              label="AMV spectrum (MTM)")
    ax.loglog(1 / frequency[positive], upper95[positive], color="black", lw=1.5,
              label=f"AR(1) upper 95% bound (approx.; phi = {phi:.3f})")
    periods = np.array([50, 25, 20, 15, 10, 9, 8, 7, 6, 5, 4, 3])
    ax.set_xlim(50, 3)
    # Label only the selected periods as whole years, without scientific notation.
    ax.xaxis.set_major_locator(FixedLocator(periods))
    ax.xaxis.set_major_formatter(FixedFormatter([str(p) for p in periods]))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set(title="MTM-estimated spectrum of MESACLIP annual AMV index",
           xlabel="Period (years)", ylabel="Spectral density (°C² per radian/sample)")
    ax.grid(True, which="major", alpha=0.3)
    ax.grid(True, which="minor", alpha=0.12, linestyle=":")

    # Mark the highest value in each interval above the approximate bound.
    # Stagger nearby labels and keep the labels at the ends inside the plot.
    if peaks.size:
        ax.scatter(peak_periods, power[peaks], s=24, facecolors="white",
                   edgecolors="blue", linewidths=1.0, zorder=4,
                   label="Peak above AR(1) bound")
        previous_x = None
        previous_offset = 8
        log_range = np.log((1 / 3) / (1 / 50))
        for index, period in zip(peaks, peak_periods):
            x = np.log(frequency[index] / (1 / 50)) / log_range
            offset = 8 if previous_x is None or x - previous_x >= 0.085 else (
                23 if previous_offset == 8 else 8)
            dx, alignment = (0, "center")
            if x > 0.94:
                dx, alignment = (-4, "right")
            elif x < 0.06:
                dx, alignment = (4, "left")
            ax.annotate(f"{period:.1f} yr", (period, power[index]),
                        xytext=(dx, offset), textcoords="offset points",
                        ha=alignment, va="bottom", fontsize=9, color="blue")
            previous_x, previous_offset = x, offset
        # Leave space for the peak labels without changing the spectral values.
        low, high = ax.get_ylim()
        ax.set_ylim(low, high * 1.35)
    ax.legend(loc="upper right", frameon=False, fontsize=9)
    show_figure(fig)

    print(f"MTM: NW=3, 5 tapers; AR(1) coefficient={phi:.3f}")
    print("Peak periods above approximate AR(1) bound (years):", np.round(peak_periods, 1))
    print("These crossings are exploratory, not a formal MTM significance test.")
    return {"frequency": frequency, "mtm_power": power, "ar1_power": ar1,
            "ar1_upper95_approx": upper95, "ar1_coefficient": phi,
            "peak_periods": peak_periods}


# %% [markdown]
# ## 16. Display the figures
# Display figures as they finish in an inline plotting backend and close them to reduce
# memory use.

# %%
def show_figure(fig):
    """Display each finished figure in Spyder or Jupyter's inline backend."""
    backend = plt.get_backend().lower()
    if backend == "inline" or backend.endswith(".backend_inline"):
        from IPython.display import display

        try:
            # Display the plot and free the figure before making the next one.
            display(fig)
        finally:
            plt.close(fig)


# %% [markdown]
# ## 17. Read the ocean grid-cell areas
# Use the model TAREA variable for area weighting. If reading TAREA fails or times out,
# estimate relative areas from the latitude and longitude grid and label the figures
# accordingly.

# %%
def read_area_worker(first_file, output_file, row_start, row_stop, col_start, col_stop, stride):
    from netCDF4 import Dataset

    # Read a contiguous region first. Strided NetCDF reads can be very slow.
    with Dataset(first_file) as dataset:
        area = read_netcdf(dataset, "TAREA", nlat=slice(row_start, row_stop),
                           nlon=slice(col_start, col_stop))
    np.save(output_file, area[::stride, ::stride])


def estimate_grid_areas(grid, stride):
    # Estimate areas from the actual curvilinear grid, not just cosine latitude.
    # Convert grid centers to unit-sphere XYZ, then take local grid derivatives.
    lon, lat = np.deg2rad(grid.longitude), np.deg2rad(grid.latitude)
    xyz = np.stack((np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon),
                    np.sin(lat)), axis=-1)
    along_rows, along_columns = np.gradient(xyz, axis=(0, 1))
    # Relative areas are sufficient because the EOF normalizes the weights.
    area = np.linalg.norm(np.cross(along_rows, along_columns), axis=-1)
    return area[::stride, ::stride]


def get_eof_area(first_file, grid, stride):
    # Read TAREA outside Spyder so a stuck NetCDF call cannot freeze its kernel.
    print("Reading ocean grid-cell areas in a separate process.", flush=True)
    with tempfile.TemporaryDirectory(prefix="mesaclip_area_") as folder:
        output = Path(folder) / "area.npy"
        command = [sys.executable, str(SCRIPT_PATH), "--area-worker",
                   str(first_file), str(output), str(grid.rows.start), str(grid.rows.stop),
                   str(grid.columns.start), str(grid.columns.stop), str(stride)]
        env = os.environ.copy()
        env["MPLBACKEND"] = "Agg"
        env["PYTHONIOENCODING"] = "utf-8"
        for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
            env[name] = "1"
        try:
            worker = subprocess.run(command, env=env, capture_output=True, text=True,
                                    encoding="utf-8", errors="replace", timeout=45)
            if worker.returncode != 0 or not output.is_file():
                raise RuntimeError(f"TAREA reader exit code {worker.returncode}: {worker.stderr.strip()}")
            area = np.load(output, allow_pickle=False)
            inside = grid.inside[::stride, ::stride]
            if area.shape != inside.shape or not np.any(inside & np.isfinite(area) & (area > 0)):
                raise ValueError("TAREA does not match the regional grid or has no valid areas.")
            print("Finished reading model TAREA weights.", flush=True)
            return area, "TAREA"
        except (subprocess.TimeoutExpired, OSError, ValueError, RuntimeError) as error:
            print(f"Could not read model TAREA: {error}", flush=True)
    print("Using approximate cell areas calculated from TLAT/TLONG instead.", flush=True)
    return estimate_grid_areas(grid, stride), "estimated from TLAT/TLONG"



# %% [markdown]
# ## 18. Run the selected analysis
# Load the annual AMV index already calculated in MATLAB and run the selected parts of the
# analysis. The raw NetCDF files are read only when needed by the selected workflow; the
# source files are not modified.

# %%
def main():
    # Start with the AMV index already calculated in MATLAB.
    path = DATA_FOLDER / "AMV_index_MESACLIP_BRCP85_member_1.mat"
    if not path.is_file():
        raise FileNotFoundError(f"AMV index not found: {path}\nCheck DATA_FOLDER at the top.")
    amv_file = loadmat(path, variable_names=("years", "annualAMV"))
    years = amv_file["years"].astype(int).ravel()
    annual_amv = amv_file["annualAMV"].astype(float).ravel()
    if len(years) != len(annual_amv) or not np.array_equal(years, np.arange(2006, 2101)):
        raise ValueError("Expected a saved annual AMV index for 2006–2100.")

    if SPECTRUM_ONLY:
        spectrum = plot_spectrum(years, annual_amv)
        plt.show()
        return {"years": years, "annual_amv": annual_amv, "spectrum": spectrum}

    # Use every third grid point on each axis for the annual and seasonal EOFs.
    stride = EOF_STRIDE
    if not EOF_TARGETS or any(v not in VARIABLES for v in EOF_TARGETS):
        raise ValueError('Set EOF_TARGETS to ("SST",), ("SSS",), or ("SST", "SSS").')
    if EOF_ONLY:
        eof_results = {}
        for variable in dict.fromkeys(EOF_TARGETS):
            blocks = discover_files(DATA_FOLDER, variable, years)
            first_file = blocks[0][0]
            grid = load_grid(first_file, ATLANTIC)
            eof_results[variable] = analyze_eof_variable(
                years, annual_amv, blocks, grid, stride, variable)
        plt.show()
        print("MESACLIP EOF analysis complete.", flush=True)
        return {"years": years, "annual_amv": annual_amv, "eofs": eof_results,
                **eof_results.get("SST", {})}

    smoothed, threshold, positive, negative = select_phases(annual_amv)
    counts = (positive.sum(), negative.sum())
    print(f"AMV phases: +{counts[0]} years, −{counts[1]} years; threshold {threshold:.4f} °C")
    print("Positive years:", years[positive].tolist())
    print("Negative years:", years[negative].tolist())

    plot_amv(years, annual_amv, smoothed, threshold, positive, negative)
    plot_spectrum(years, annual_amv)

    grids, blocks, maps = {}, {}, {}
    for variable in ("SSS", "SST"):
        blocks[variable] = discover_files(DATA_FOLDER, variable, years)
        grids[variable] = load_grid(blocks[variable][0][0], ATLANTIC)
        maps[variable], annual, _ = analyze_ocean(
            blocks[variable], variable, grids[variable], years, positive, negative,
            annual=variable == "SSS", eof_stride=None)
        if MAKE_COMPOSITE_MAPS:
            print(f"Building {variable} composite maps.", flush=True)
            plot_composites(grids[variable], maps[variable], annual, variable, counts)

    cells, distance = shared_core_cell((grids["SST"], grids["SSS"]),
                                       (maps["SST"], maps["SSS"]))
    months = np.column_stack([read_point_series(blocks[v], v, c)
                              for v, c in zip(("SST", "SSS"), cells)])
    core_summer, core_detrended, monthly_lag_r = plot_core_diagnostics(
        years, months, positive, negative, distance)

    # Run each variable separately so both sets of EOFs do not have to stay in memory.
    # Keep the other results if one of the EOF calculations fails.
    eof_results = {}
    eof_errors = {}
    for variable in dict.fromkeys(EOF_TARGETS):
        try:
            eof_results[variable] = analyze_eof_variable(
                years, annual_amv, blocks[variable], grids[variable], stride, variable)
        except Exception as error:
            print(f"{variable} EOF did not finish: {error}", flush=True)
            eof_errors[variable] = str(error)

    plt.show()
    if eof_errors:
        print("MESACLIP analysis finished except for the EOF.", flush=True)
    else:
        print("MESACLIP analysis complete.", flush=True)
    # Keep the main outputs together so I can check them in Spyder.
    return {
        "years": years, "annual_amv": annual_amv, "smoothed_amv": smoothed,
        "positive_years": years[positive], "negative_years": years[negative],
        "seasonal_anomalies": maps, "grids": grids,
        "core_cell_distance_km": distance, "core_monthly": months,
        "core_jja": core_summer, "core_jja_detrended": core_detrended,
        "monthly_lag_r": monthly_lag_r, "eofs": eof_results,
        "eof_errors": eof_errors, **eof_results.get("SST", {}),}


# %% [markdown]
# ## 19. Start the analysis
# Run the selected analysis and keep the returned values in results. When the script is
# started as a worker, only run the requested worker function.

# %%
if __name__ == "__main__":
    if len(sys.argv) == 4 and sys.argv[1] == "--eof-worker":
        eof_worker(sys.argv[2], sys.argv[3])
    elif len(sys.argv) == 9 and sys.argv[1] == "--area-worker":
        read_area_worker(sys.argv[2], sys.argv[3], *map(int, sys.argv[4:]))
    else:
        results = main()
