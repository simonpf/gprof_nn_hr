"""
gprof_nn_hr.visualization
=========================

Visualization functions for EarthCARE/MRMS collocation samples.

The functions operate on an xarray.Dataset with a single 'pixels' dimension
holding one collocation pixel per sample, as produced by the collocation
analysis notebook. They expect the variables 'latitude', 'longitude',
'ec_rain', 'ec_snow', 'lowest_clutter_free_bin', 'mrms_surface_precip',
'mrms_precip_fraction' and 'mrms_snow_fraction'.
"""
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd
import xarray as xr
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, LogNorm, Normalize


#: Longitude and latitude extent of the CONUS domain: (lon_min, lon_max, lat_min, lat_max).
CONUS_EXTENT = (-130.0, -60.0, 20.0, 55.0)


def get_ec_surface_precip(samples: xr.Dataset) -> np.ndarray:
    """
    Calculate EarthCARE surface precipitation as the sum of rain and snow.

    ACM-CAP rain and snow rates are NaN where no rain or snow was retrieved, so
    NaN is treated as 0. Samples without a valid lowest clutter-free bin are NaN.

    Args:
        samples: The collocation samples.

    Return:
        A numpy array containing the EarthCARE surface precipitation in mm/h.
    """
    rain = np.nan_to_num(samples.ec_rain.data, nan=0.0)
    snow = np.nan_to_num(samples.ec_snow.data, nan=0.0)
    valid = samples.lowest_clutter_free_bin.data >= 0
    return np.where(valid, rain + snow, np.nan)


def get_mrms_rain_and_snow(samples: xr.Dataset) -> Tuple[np.ndarray, np.ndarray]:
    """
    Split MRMS surface precipitation into rain and snow.

    The snow share is the smoothed snow fraction divided by the smoothed precipitation
    fraction, clipped to [0, 1]. Rain is the remainder.

    Args:
        samples: The collocation samples.

    Return:
        A tuple (rain, snow) of numpy arrays in mm/h.
    """
    precip = samples.mrms_surface_precip.data
    precip_fraction = samples.mrms_precip_fraction.data
    snow_fraction = samples.mrms_snow_fraction.data
    with np.errstate(invalid="ignore", divide="ignore"):
        snow_share = np.where(
            precip_fraction > 0, np.clip(snow_fraction / precip_fraction, 0.0, 1.0), 0.0
        )
    snow_share = np.where(np.isfinite(precip_fraction) & np.isfinite(snow_fraction), snow_share, np.nan)
    snow = precip * snow_share
    return precip - snow, snow


def get_precip_fields(samples: xr.Dataset) -> Dict[str, np.ndarray]:
    """
    Raw EarthCARE and MRMS rain and snowfall rates.

    The EarthCARE fields are the ACM-CAP rain and snowfall rates at the lowest
    clutter-free bin without any phase assignment or filtering. NaN means no rain or
    snow and is set to 0; samples without a valid lowest clutter-free bin are NaN.

    Args:
        samples: The collocation samples.

    Return:
        A dict mapping 'ec_rain', 'ec_snow', 'mrms_rain' and 'mrms_snow' to numpy
        arrays in mm/h.
    """
    valid = samples.lowest_clutter_free_bin.data >= 0
    mrms_rain, mrms_snow = get_mrms_rain_and_snow(samples)
    return {
        "ec_rain": np.where(valid, np.nan_to_num(samples.ec_rain.data, nan=0.0), np.nan),
        "ec_snow": np.where(valid, np.nan_to_num(samples.ec_snow.data, nan=0.0), np.nan),
        "mrms_rain": mrms_rain,
        "mrms_snow": mrms_snow,
    }


def calculate_grid_statistics(
        samples: xr.Dataset,
        resolution: float = 1.0,
        extent: Tuple[float, float, float, float] = CONUS_EXTENT,
        fields: Optional[Dict[str, np.ndarray]] = None,
) -> xr.Dataset:
    """
    Grid sample counts and mean values of per-sample fields on a regular lat/lon grid.

    Only samples for which all fields are finite are counted, so counts and all
    means refer to the same samples.

    Args:
        samples: The collocation samples.
        resolution: The grid resolution in degrees.
        extent: The grid extent as (lon_min, lon_max, lat_min, lat_max).
        fields: Dict mapping names to per-sample arrays to average. Defaults to
            'get_precip_fields(samples)'.

    Return:
        An xarray.Dataset with dimensions 'latitude' and 'longitude' (cell centers)
        containing 'counts' and '<name>_mean' for every field. Means are NaN in empty
        cells.
    """
    if resolution <= 0:
        raise ValueError("'resolution' must be positive.")
    if fields is None:
        fields = get_precip_fields(samples)

    # The grid starts at the lower-left corner of the extent and covers all of it,
    # so the last row and column may reach beyond the extent.
    lon_min, lon_max, lat_min, lat_max = extent
    n_lon = int(np.ceil((lon_max - lon_min) / resolution - 1e-9))
    n_lat = int(np.ceil((lat_max - lat_min) / resolution - 1e-9))
    lon_bins = lon_min + resolution * np.arange(n_lon + 1)
    lat_bins = lat_min + resolution * np.arange(n_lat + 1)

    lons = samples.longitude.data
    lats = samples.latitude.data
    valid = np.isfinite(lons) & np.isfinite(lats)
    for values in fields.values():
        valid &= np.isfinite(values)
    lons, lats = lons[valid], lats[valid]

    bins = (lat_bins, lon_bins)
    counts, _, _ = np.histogram2d(lats, lons, bins=bins)
    dims = ("latitude", "longitude")
    variables = {"counts": (dims, counts.astype(np.int64))}
    for name, values in fields.items():
        total, _, _ = np.histogram2d(lats, lons, bins=bins, weights=values[valid])
        with np.errstate(invalid="ignore", divide="ignore"):
            variables[f"{name}_mean"] = (dims, np.where(counts > 0, total / counts, np.nan))

    return xr.Dataset(
        variables,
        coords={
            "latitude": 0.5 * (lat_bins[1:] + lat_bins[:-1]),
            "longitude": 0.5 * (lon_bins[1:] + lon_bins[:-1]),
            "latitude_bounds": ("latitude_edges", lat_bins),
            "longitude_bounds": ("longitude_edges", lon_bins),
        },
        attrs={"resolution": resolution},
    )


def _sequential_cmap(name: str, start: float = 0.15) -> ListedColormap:
    """
    Sequential colormap starting above its white end so that low values stay visible.
    Empty cells (NaN or masked) are drawn white.

    Args:
        name: Name of a matplotlib colormap that starts near white.
        start: Fraction of the colormap to skip at its light end.
    """
    cmap = ListedColormap(plt.get_cmap(name)(np.linspace(start, 1.0, 256)))
    cmap.set_bad("white")
    return cmap


def _draw_map(ax, lon_edges, lat_edges, field, norm, cmap, extent, title, label, extend, shrink=0.8):
    """Draw one gridded field on a cartopy axis with coastlines, borders and states."""
    import cartopy.crs as ccrs
    import cartopy.feature as cfeature

    crs = ccrs.PlateCarree()
    mesh = ax.pcolormesh(
        lon_edges, lat_edges, np.ma.masked_invalid(field), norm=norm,
        cmap=_sequential_cmap(cmap), transform=crs, rasterized=True
    )
    ax.set_extent(extent, crs=crs)
    ax.coastlines(resolution="50m", linewidth=0.6, color="0.3")
    ax.add_feature(cfeature.BORDERS, linewidth=0.5, edgecolor="0.3")
    ax.add_feature(cfeature.STATES, linewidth=0.3, edgecolor="0.6")
    gl = ax.gridlines(draw_labels=True, linewidth=0.3, color="0.8")
    gl.top_labels = False
    gl.right_labels = False
    ax.set_title(title, loc="left")
    plt.colorbar(mesh, ax=ax, label=label, shrink=shrink, extend=extend, orientation="horizontal")
    return mesh


def _default_max(*fields: np.ndarray) -> float:
    """99th percentile of the finite values in the given fields."""
    values = np.concatenate([field[np.isfinite(field)] for field in fields])
    return float(np.percentile(values, 99)) if values.size else 1.0


def plot_grid_counts(
        samples: xr.Dataset,
        resolution: float = 1.0,
        extent: Tuple[float, float, float, float] = CONUS_EXTENT,
        min_count: int = 1,
        fields: Optional[Dict[str, np.ndarray]] = None,
        rain_max: Optional[float] = None,
        snow_max: Optional[float] = None,
) -> Tuple[plt.Figure, Dict[str, plt.Axes]]:
    """
    Map sample counts and mean EarthCARE and MRMS rain and snow on a regular grid.

    Draws five map panels: the number of samples per cell on top, then the mean
    EarthCARE rain and snow and the mean MRMS rain and snow. Rain panels share one
    color scale and snow panels another, so EarthCARE and MRMS can be compared
    directly.

    Args:
        samples: The collocation samples.
        resolution: The grid resolution in degrees.
        extent: The map extent as (lon_min, lon_max, lat_min, lat_max).
        min_count: Cells with fewer samples are left empty in the precipitation panels.
        fields: Optional dict with the per-sample fields 'ec_rain', 'ec_snow',
            'mrms_rain' and 'mrms_snow' in mm/h. Defaults to
            'get_precip_fields(samples)', i.e. the raw ACM-CAP rates.
        rain_max: Upper limit of the rain color scale in mm/h. Defaults to the 99th
            percentile of the MRMS cell means, so that EarthCARE outliers saturate
            the scale rather than stretch it.
        snow_max: Upper limit of the snow color scale in mm/h. Same default as rain_max.

    Return:
        A tuple (fig, axs) containing the figure and a dict mapping the panel names
        'counts', 'ec_rain', 'ec_snow', 'mrms_rain' and 'mrms_snow' to their axes.
    """
    import cartopy.crs as ccrs

    if fields is None:
        fields = get_precip_fields(samples)
    stats = calculate_grid_statistics(samples, resolution=resolution, extent=extent, fields=fields)
    lon_edges = stats.longitude_bounds.data
    lat_edges = stats.latitude_bounds.data
    counts = stats.counts.data
    enough = counts >= min_count
    means = {
        name: np.where(enough, stats[f"{name}_mean"].data, np.nan)
        for name in ["ec_rain", "ec_snow", "mrms_rain", "mrms_snow"]
    }
    if rain_max is None:
        rain_max = _default_max(means["mrms_rain"])
    if snow_max is None:
        snow_max = _default_max(means["mrms_snow"])
    rain_norm = Normalize(0.0, rain_max)
    snow_norm = Normalize(0.0, snow_max)

    fig, axs = plt.subplot_mosaic(
        [["counts", "counts"], ["ec_rain", "ec_snow"], ["mrms_rain", "mrms_snow"]],
        figsize=(14, 13),
        subplot_kw={"projection": ccrs.PlateCarree()},
        layout="constrained",
    )
    _draw_map(
        axs["counts"], lon_edges, lat_edges, np.where(counts > 0, counts, np.nan),
        LogNorm(1, max(counts.max(), 2)), "Greys", extent, "(a) Samples",
        "Number of samples", "neither", shrink=0.4,
    )
    panels = [
        ("ec_rain", rain_norm, "Blues", "(b) EarthCARE rain (ACM-CAP, raw)"),
        ("ec_snow", snow_norm, "Purples", "(c) EarthCARE snow (ACM-CAP, raw)"),
        ("mrms_rain", rain_norm, "Blues", "(d) MRMS rain"),
        ("mrms_snow", snow_norm, "Purples", "(e) MRMS snow"),
    ]
    for name, norm, cmap, title in panels:
        kind = "rain" if "rain" in name else "snow"
        _draw_map(
            axs[name], lon_edges, lat_edges, means[name], norm, cmap, extent, title,
            f"Mean {kind}fall rate (mm/h)", "max",
        )

    valid_cells = enough & (counts > 0)
    fig.suptitle(
        f"{counts.sum():,} samples on a {resolution:g}° grid"
        + (f"; precipitation shown for cells with ≥ {min_count} samples" if min_count > 1 else "")
        + f" ({valid_cells.sum()} cells)",
        fontsize=10, x=0.02, ha="left",
    )
    return fig, axs


#: Names of the AC-TC synergetic target classes ('synergetic_detection').
HTYPE_NAMES = {
    -1: "unknown / invalid", 0: "ground", 1: "clear",
    2: "possible rain (clutter)", 3: "possible snow (clutter)", 4: "possible cloud (clutter)",
    5: "heavy rain", 6: "heavy mixed-phase precipitation", 7: "no rain or ice (possible liquid)",
    8: "liquid cloud", 9: "drizzling liquid cloud", 10: "warm rain", 11: "cold rain",
    12: "melting snow", 13: "snow (possible liquid)", 14: "snow (no liquid)",
    15: "rimed snow (possible liquid)", 16: "rimed snow and supercooled liquid",
    17: "snow and supercooled liquid", 18: "supercooled liquid", 19: "ice cloud (possible liquid)",
    20: "ice and supercooled liquid", 21: "ice cloud (no liquid)", 22: "stratospheric ice",
    23: "STS (PSC Type I)", 24: "NAT (PSC Type II)", 25: "insects", 26: "dust", 27: "sea salt",
    28: "continental pollution", 29: "smoke", 30: "dusty smoke", 31: "dusty mix",
    32: "stratospheric ash", 33: "stratospheric sulfate", 34: "stratospheric smoke",
}

#: Variables holding the hydrometeor type in the bins selectable in 'calculate_totals_by_htype'.
HTYPE_BINS = {
    "lowest_clutter_free": "htype_lcb",
    "lowest": "htype_above_surface",
}

#: Bar colors for rain and snow. MRMS bars are distinguished from EarthCARE bars by hatching.
RAIN_COLOR = "#ec4647"
SNOW_COLOR = "#257de0"


def _htype_label(htype: int) -> str:
    """Label of a hydrometeor type: its number and name."""
    return f"{htype}: {HTYPE_NAMES.get(htype, 'unknown')}"


def _other_label(minor: list) -> str:
    """Label of the group of minor hydrometeor types."""
    if len(minor) <= 6:
        return f"other ({', '.join(str(htype) for htype in minor)})"
    return f"other ({len(minor)} types)"


def _split_minor_htypes(totals: pd.DataFrame, min_share: float) -> Tuple[list, list]:
    """
    Split hydrometeor types into major and minor ones.

    A type is minor if its share of every one of the EarthCARE and MRMS rain and snow
    totals is below 'min_share'.

    Args:
        totals: Totals by hydrometeor type as returned by 'calculate_totals_by_htype'.
        min_share: The minimum share of any total for a type to be major.

    Return:
        A tuple (major, minor) of lists of hydrometeor types.
    """
    names = ["ec_rain", "mrms_rain", "ec_snow", "mrms_snow"]
    shares = totals[names] / totals[names].sum().replace(0, np.nan)
    keep = (shares >= min_share).any(axis=1)
    return list(totals.index[keep]), list(totals.index[~keep])


def calculate_totals_by_htype(
        samples: xr.Dataset,
        bin: str = "lowest_clutter_free",
        fields: Optional[Dict[str, np.ndarray]] = None,
) -> pd.DataFrame:
    """
    Sum EarthCARE and MRMS rain and snow over samples grouped by EarthCARE hydrometeor type.

    Only samples for which all fields are finite are used, matching
    'calculate_grid_statistics'.

    Args:
        samples: The collocation samples.
        bin: The bin whose hydrometeor type groups the samples: 'lowest_clutter_free'
            for the lowest clutter-free bin or 'lowest' for the lowest bin above the
            surface.
        fields: Dict mapping names to per-sample arrays to sum. Defaults to
            'get_precip_fields(samples)'.

    Return:
        A pandas.DataFrame indexed by hydrometeor type with a 'counts' column and one
        column per field holding the sum of the field over the samples of that type.
    """
    if bin not in HTYPE_BINS:
        raise ValueError(f"'bin' must be one of {list(HTYPE_BINS)}, not '{bin}'.")
    if fields is None:
        fields = get_precip_fields(samples)
    htype = samples[HTYPE_BINS[bin]].data.astype(np.int64)
    valid = np.ones(htype.shape, dtype=bool)
    for values in fields.values():
        valid &= np.isfinite(values)

    frame = pd.DataFrame({name: values[valid] for name, values in fields.items()})
    frame["htype"] = htype[valid]
    totals = frame.groupby("htype").sum()
    totals.insert(0, "counts", frame.groupby("htype").size())
    return totals.sort_index()


def plot_totals_by_htype(
        samples: xr.Dataset,
        bin: str = "lowest_clutter_free",
        fields: Optional[Dict[str, np.ndarray]] = None,
        min_share: float = 0.005,
        log: bool = False,
) -> Tuple[plt.Figure, plt.Axes]:
    """
    Bar plot of total EarthCARE and MRMS rain and snow by EarthCARE hydrometeor type.

    Draws one panel with four horizontal bars per hydrometeor type: the EarthCARE and
    MRMS rain and snow totals (sum of rates over all samples of that type). Rain is
    red and snow blue; EarthCARE bars are solid and MRMS bars hatched. Types
    contributing less than 'min_share' to every total are merged into 'other'.

    Args:
        samples: The collocation samples.
        bin: The bin whose hydrometeor type groups the samples: 'lowest_clutter_free'
            for the lowest clutter-free bin or 'lowest' for the lowest bin above the
            surface.
        fields: Optional dict with the per-sample fields 'ec_rain', 'ec_snow',
            'mrms_rain' and 'mrms_snow' in mm/h. Defaults to
            'get_precip_fields(samples)', i.e. the raw ACM-CAP rates.
        min_share: Types whose share of each of the four totals is below this value
            are merged into 'other'.
        log: Use a logarithmic axis for the totals, spanning five decades below the
            largest total.

    Return:
        A tuple (fig, ax) containing the figure and the axes.
    """
    totals = calculate_totals_by_htype(samples, bin=bin, fields=fields)
    names = ["ec_rain", "mrms_rain", "ec_snow", "mrms_snow"]
    major, minor = _split_minor_htypes(totals, min_share)
    shown = totals.loc[major]
    labels = [_htype_label(htype) for htype in major]
    if minor:
        shown = pd.concat([shown, totals.loc[minor].sum().to_frame("other").T])
        labels.append(_other_label(minor))

    bin_label = {"lowest_clutter_free": "lowest clutter-free bin", "lowest": "lowest bin above the surface"}[bin]
    n_types = len(shown)
    fig, ax = plt.subplots(figsize=(10, 0.75 * n_types + 1.5), layout="constrained")

    # Four bars per type: EarthCARE rain, MRMS rain, EarthCARE snow, MRMS snow.
    # EarthCARE bars are solid, MRMS bars are hatched in the same color.
    bars = [
        ("ec_rain", RAIN_COLOR, False, "EarthCARE rain"),
        ("mrms_rain", RAIN_COLOR, True, "MRMS rain"),
        ("ec_snow", SNOW_COLOR, False, "EarthCARE snow"),
        ("mrms_snow", SNOW_COLOR, True, "MRMS snow"),
    ]
    y = np.arange(n_types)
    height = 0.2
    with plt.rc_context({"hatch.linewidth": 1.0}):
        for ind, (name, color, hatched, label) in enumerate(bars):
            values = shown[name].to_numpy()
            offset = (ind - 1.5) * height
            total = f"{values.sum():,.0f}"
            if hatched:
                ax.barh(
                    y + offset, values, height=height * 0.9, facecolor="white", edgecolor=color,
                    hatch="////", linewidth=1.0, label=f"{label} ({total})",
                )
            else:
                ax.barh(y + offset, values, height=height * 0.9, color=color, label=f"{label} ({total})")

    if log:
        # Start the axis five decades below the largest total so that tiny totals
        # do not stretch it.
        ax.set_xscale("log")
        top = max(float(shown[names].to_numpy().max()), 1e-6)
        ax.set_xlim(top * 1e-5, top * 2)
    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    ax.set_xlabel("Total precipitation rate (sum over samples, mm/h)")
    ax.grid(axis="x", color="0.9", linewidth=0.6)
    ax.set_axisbelow(True)
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)
    ax.legend(loc="lower right", frameon=False, title="Totals (mm/h)", alignment="left")
    ax.set_title(
        f"Totals by EarthCARE hydrometeor type in the {bin_label} "
        f"({int(totals.counts.sum()):,} samples)",
        loc="left", fontsize=11,
    )
    return fig, ax


#: Bin edges of the joint EarthCARE/MRMS histograms in mm/h. The first bin starts
#: at 0 so that it includes zero rates; it is drawn from JOINT_RATE_MIN on the log
#: axes. The bins are about 13.5 per decade.
JOINT_RATE_MIN = 0.01
JOINT_RATE_MAX = 500.0
JOINT_BIN_EDGES_PLOT = np.logspace(np.log10(JOINT_RATE_MIN), np.log10(JOINT_RATE_MAX), 65)
JOINT_BIN_EDGES = JOINT_BIN_EDGES_PLOT.copy()
JOINT_BIN_EDGES[0] = 0.0

#: Kinds of EarthCARE rates shown on the y-axis of the joint histograms.
JOINT_KINDS = ("rain", "snow", "total")

#: Default colormap of the joint histograms. It starts dark, so that cells with a
#: single sample are clearly distinct from empty cells, which are drawn white.
JOINT_CMAP = "viridis"


def plot_joint(
        ax: plt.Axes,
        ec: np.ndarray,
        mrms: np.ndarray,
        title: str = "",
        cmap: str = JOINT_CMAP,
        norm: Optional[Normalize] = None,
        xlabel: str = "MRMS (mm/h)",
        ylabel: str = "EarthCARE (mm/h)",
):
    """
    Plot the joint distribution of EarthCARE and MRMS rates as a log-log 2D histogram.

    Args:
        ax: The matplotlib axes to plot into.
        ec: EarthCARE rates in mm/h.
        mrms: MRMS rates in mm/h.
        title: The panel title.
        cmap: Name of the colormap. Empty cells are drawn white, so it should not
            start at white.
        norm: Optional color normalization of the counts. Defaults to a LogNorm
            spanning the counts of this panel.
        xlabel: Label of the x-axis (MRMS).
        ylabel: Label of the y-axis (EarthCARE).

    Return:
        The QuadMesh of the histogram.
    """
    valid = np.isfinite(ec) & np.isfinite(mrms)
    ec, mrms = ec[valid], mrms[valid]
    counts, _, _ = np.histogram2d(mrms, ec, bins=(JOINT_BIN_EDGES, JOINT_BIN_EDGES))
    counts = np.ma.masked_equal(counts, 0)
    if norm is None:
        norm = LogNorm(1, max(counts.max() if counts.count() else 1, 2))

    mesh = ax.pcolormesh(
        JOINT_BIN_EDGES_PLOT, JOINT_BIN_EDGES_PLOT, counts.T, norm=norm,
        cmap=cmap, rasterized=True,
    )
    limits = [JOINT_RATE_MIN, JOINT_RATE_MAX]
    ax.plot(limits, limits, c="0.4", lw=1, ls="--")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(*limits)
    ax.set_ylim(*limits)
    ax.set_aspect("equal")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title, loc="left", fontsize=10)

    inside = (ec <= JOINT_BIN_EDGES[-1]) & (mrms <= JOINT_BIN_EDGES[-1])
    both = (ec >= JOINT_RATE_MIN) & (mrms >= JOINT_RATE_MIN)
    log_corr = (
        np.corrcoef(np.log10(ec[both]), np.log10(mrms[both]))[0, 1] if both.sum() > 2 else np.nan
    )
    mrms_total = mrms[inside].sum()
    ratio = ec[inside].sum() / mrms_total if mrms_total > 0 else np.nan
    text = (
        f"n = {ec.size:,}\n"
        f"EC / MRMS sum (≤ {JOINT_RATE_MAX:g}) = {ratio:.2f}\n"
        f"r (log, both ≥ {JOINT_RATE_MIN:g}) = {log_corr:.2f}\n"
        f"outside bins (> {JOINT_RATE_MAX:g}) = {(~inside).sum()}"
    )
    ax.text(0.03, 0.97, text, transform=ax.transAxes, va="top", ha="left", fontsize=8,
            bbox=dict(facecolor="white", alpha=0.85, edgecolor="none"))
    return mesh


def plot_scatter_by_htype(
        samples: xr.Dataset,
        bin: str = "lowest_clutter_free",
        kind: str = "rain",
        fields: Optional[Dict[str, np.ndarray]] = None,
        min_share: float = 0.0,
        ncols: int = 5,
        cmap: str = JOINT_CMAP,
) -> Tuple[plt.Figure, np.ndarray]:
    """
    Scatter plots (2D histograms) of EarthCARE rates vs. MRMS total precipitation by
    EarthCARE hydrometeor type.

    The x-axis always shows MRMS total precipitation (rain + snow); the y-axis shows
    the EarthCARE rate selected by 'kind'. Draws one log-log 2D histogram for all samples followed by one for each
    hydrometeor type present in the samples. With 'min_share' > 0, types whose share
    of both the EarthCARE and the MRMS total of 'kind' is below it are omitted. All
    panels share one color scale.

    Args:
        samples: The collocation samples.
        bin: The bin whose hydrometeor type groups the samples: 'lowest_clutter_free'
            for the lowest clutter-free bin or 'lowest' for the lowest bin above the
            surface.
        kind: The EarthCARE rate on the y-axis: 'rain', 'snow' or 'total' (rain + snow).
        fields: Optional dict with the per-sample fields 'ec_rain', 'ec_snow',
            'mrms_rain' and 'mrms_snow' in mm/h. Defaults to
            'get_precip_fields(samples)', i.e. the raw ACM-CAP rates.
        min_share: Minimum share of the EarthCARE or MRMS total for a type to be
            shown. The default 0 shows every type.
        ncols: Number of panel columns.
        cmap: Name of the colormap. Empty cells are drawn white, so it should not
            start at white.

    Return:
        A tuple (fig, axs) containing the figure and the 2D array of axes. Unused
        axes are hidden.
    """
    if bin not in HTYPE_BINS:
        raise ValueError(f"'bin' must be one of {list(HTYPE_BINS)}, not '{bin}'.")
    if kind not in JOINT_KINDS:
        raise ValueError(f"'kind' must be one of {list(JOINT_KINDS)}, not '{kind}'.")
    if fields is None:
        fields = get_precip_fields(samples)
    # The x-axis always shows MRMS total precipitation, so that EarthCARE rain or snow
    # can be compared against all precipitation MRMS sees, whatever its phase.
    if kind == "total":
        ec = fields["ec_rain"] + fields["ec_snow"]
    else:
        ec = fields[f"ec_{kind}"]
    mrms = fields["mrms_rain"] + fields["mrms_snow"]

    # Use the same samples as the other functions: all four fields finite.
    valid = np.ones(ec.shape, dtype=bool)
    for values in fields.values():
        valid &= np.isfinite(values)
    htype = samples[HTYPE_BINS[bin]].data.astype(np.int64)[valid]
    ec, mrms = ec[valid], mrms[valid]

    totals = pd.DataFrame({"ec": ec, "mrms": mrms, "htype": htype}).groupby("htype").sum()
    shares = totals / totals.sum().replace(0, np.nan)
    htypes = list(totals.index[(shares >= min_share).any(axis=1)])

    panels = [("All types", np.ones(ec.shape, dtype=bool))]
    panels += [(f"{h}: {HTYPE_NAMES.get(h, 'unknown')}", htype == h) for h in htypes]

    # Shared color scale spanning the largest bin count of any panel, ignoring the
    # bin where both rates are below the first bin edge, which holds most samples and would
    # wash out the scale. That bin saturates the colormap instead.
    def max_count(mask):
        counts = np.histogram2d(mrms[mask], ec[mask], bins=(JOINT_BIN_EDGES, JOINT_BIN_EDGES))[0]
        counts[0, 0] = 0
        return counts.max()

    norm = LogNorm(1, max(max(max_count(mask) for _, mask in panels), 2))

    ec_label = {"rain": "rain", "snow": "snow", "total": "rain + snow"}[kind]
    nrows = int(np.ceil(len(panels) / ncols))
    fig, axs = plt.subplots(
        nrows, ncols, figsize=(3.6 * ncols, 3.6 * nrows + 0.8), squeeze=False,
        layout="constrained",
    )
    for ax, (title, mask) in zip(axs.flat, panels):
        mesh = plot_joint(
            ax, ec[mask], mrms[mask], title=title, cmap=cmap, norm=norm,
            xlabel="MRMS total (mm/h)", ylabel=f"EarthCARE {ec_label} (mm/h)",
        )
    for ax in axs.flat[len(panels):]:
        ax.set_visible(False)
    for ax in axs.flat:
        if not ax.get_subplotspec().is_first_col():
            ax.set_ylabel("")
        if not ax.get_subplotspec().is_last_row():
            ax.set_xlabel("")
    fig.colorbar(mesh, ax=axs, label="Number of samples", shrink=min(0.6, 2.5 / nrows), extend="max")

    bin_label = {"lowest_clutter_free": "lowest clutter-free bin", "lowest": "lowest bin above the surface"}[bin]
    fig.suptitle(
        f"EarthCARE {ec_label} vs. MRMS total precipitation by hydrometeor type in the {bin_label}",
        fontsize=11, x=0.01, ha="left",
    )
    return fig, axs


def plot_cumulative_by_htype(
        samples: xr.Dataset,
        bin: str = "lowest_clutter_free",
        fields: Optional[Dict[str, np.ndarray]] = None,
        min_share: float = 0.005,
        normalize: bool = False,
        ncols: int = 4,
) -> Tuple[plt.Figure, np.ndarray]:
    """
    Cumulative precipitation volume by precipitation rate for each hydrometeor type.

    Draws one panel for all samples followed by one for each hydrometeor type. Each
    panel shows, for EarthCARE and MRMS rain and snow, the sum of the rates of all
    samples with a rate up to the value on the x-axis. Rain is red and snow blue;
    EarthCARE curves are solid and MRMS curves dashed. Types whose share of every
    total is below 'min_share' are merged into one 'other' panel.

    Args:
        samples: The collocation samples.
        bin: The bin whose hydrometeor type groups the samples: 'lowest_clutter_free'
            for the lowest clutter-free bin or 'lowest' for the lowest bin above the
            surface.
        fields: Optional dict with the per-sample fields 'ec_rain', 'ec_snow',
            'mrms_rain' and 'mrms_snow' in mm/h. Defaults to
            'get_precip_fields(samples)', i.e. the raw ACM-CAP rates.
        min_share: Types whose share of each of the four totals is below this value
            are merged into 'other'.
        normalize: Divide each curve by its total so that all curves end at 1.
        ncols: Number of panel columns.

    Return:
        A tuple (fig, axs) containing the figure and the 2D array of axes. Unused
        axes are hidden.
    """
    if bin not in HTYPE_BINS:
        raise ValueError(f"'bin' must be one of {list(HTYPE_BINS)}, not '{bin}'.")
    if fields is None:
        fields = get_precip_fields(samples)
    names = ["ec_rain", "mrms_rain", "ec_snow", "mrms_snow"]
    valid = np.ones(fields["ec_rain"].shape, dtype=bool)
    for values in fields.values():
        valid &= np.isfinite(values)
    htype = samples[HTYPE_BINS[bin]].data.astype(np.int64)[valid]
    values = {name: fields[name][valid] for name in names}

    totals = calculate_totals_by_htype(samples, bin=bin, fields=fields)
    major, minor = _split_minor_htypes(totals, min_share)
    panels = [("All types", np.ones(htype.shape, dtype=bool))]
    panels += [(_htype_label(h), htype == h) for h in major]
    if minor:
        panels.append((_other_label(minor), np.isin(htype, minor)))

    # Rate bins: 0.01 mm/h up to the decade above the largest rate. Smaller rates
    # fall into the first bin, so every curve ends at its total.
    rate_max = max(float(v.max()) for v in values.values() if v.size)
    upper = 10 ** np.ceil(np.log10(max(rate_max, 1.0)))
    edges = np.logspace(-2, np.log10(upper), 50 * int(np.log10(upper) + 2) + 1)
    hist_edges = edges.copy()
    hist_edges[0] = 0.0

    curves = [
        ("ec_rain", RAIN_COLOR, "-", "EarthCARE rain"),
        ("mrms_rain", RAIN_COLOR, "--", "MRMS rain"),
        ("ec_snow", SNOW_COLOR, "-", "EarthCARE snow"),
        ("mrms_snow", SNOW_COLOR, "--", "MRMS snow"),
    ]
    nrows = int(np.ceil(len(panels) / ncols))
    fig, axs = plt.subplots(
        nrows, ncols, figsize=(4.0 * ncols, 3.2 * nrows + 0.8), squeeze=False,
        sharex=True, sharey=normalize, layout="constrained",
    )
    for ax, (title, mask) in zip(axs.flat, panels):
        text = []
        for name, color, style, label in curves:
            rates = values[name][mask]
            volume, _ = np.histogram(rates, bins=hist_edges, weights=rates)
            cumulative = np.concatenate([[0.0], np.cumsum(volume)])
            total = cumulative[-1]
            if normalize:
                cumulative = cumulative / total if total > 0 else np.full_like(cumulative, np.nan)
            ax.plot(edges, cumulative, color=color, ls=style, lw=1.6, label=label)
            text.append(f"{label}: {total:,.0f}")
        ax.set_xscale("log")
        ax.set_xlim(edges[0], edges[-1])
        ax.set_ylim(bottom=0)
        ax.grid(color="0.9", linewidth=0.6)
        ax.set_axisbelow(True)
        for side in ["top", "right"]:
            ax.spines[side].set_visible(False)
        ax.set_title(f"{title} (n = {mask.sum():,})", loc="left", fontsize=10)
        ax.text(
            0.03, 0.97, "Totals (mm/h)\n" + "\n".join(text), transform=ax.transAxes,
            va="top", ha="left", fontsize=8,
            bbox=dict(facecolor="white", alpha=0.85, edgecolor="none"),
        )
    for ax in axs.flat[len(panels):]:
        ax.set_visible(False)
    ylabel = "Fraction of total" if normalize else "Cumulative volume (mm/h)"
    for ax in axs[:, 0]:
        ax.set_ylabel(ylabel)
    for ax in axs.flat[:len(panels)]:
        row, col = np.unravel_index(list(axs.flat).index(ax), axs.shape)
        if row == nrows - 1 or (row + 1) * ncols + col >= len(panels):
            ax.set_xlabel("Precipitation rate (mm/h)")
            ax.xaxis.set_tick_params(labelbottom=True)

    fig.legend(
        *axs.flat[0].get_legend_handles_labels(), loc="outside upper right", ncols=4,
        frameon=False,
    )
    bin_label = {"lowest_clutter_free": "lowest clutter-free bin", "lowest": "lowest bin above the surface"}[bin]
    fig.suptitle(
        f"Cumulative precipitation by rate and hydrometeor type in the {bin_label}",
        fontsize=11, x=0.01, ha="left",
    )
    return fig, axs


#: Color of the collocation bounding boxes (categorical slot 1).
BOX_COLOR = "#257de0"


def _box_polygons(stats: xr.Dataset) -> list:
    """
    Corner coordinates of the bounding boxes of the scenes in a statistics dataset.

    Boxes crossing the antimeridian (longitude_min > longitude_max) are split into
    one box on each side.
    """
    polygons = []
    lon_min = stats["longitude_min"].data
    lon_max = stats["longitude_max"].data
    lat_min = stats["latitude_min"].data
    lat_max = stats["latitude_max"].data
    valid = np.isfinite(lon_min) & np.isfinite(lat_min)
    for x0, x1, y0, y1 in zip(lon_min[valid], lon_max[valid], lat_min[valid], lat_max[valid]):
        spans = [(x0, x1)] if x0 <= x1 else [(x0, 180.0), (-180.0, x1)]
        for left, right in spans:
            polygons.append([(left, y0), (right, y0), (right, y1), (left, y1)])
    return polygons


def plot_collocation_boxes(
        stats: Dict[str, xr.Dataset],
        extent: Optional[Tuple[float, float, float, float]] = None,
        ncols: int = 2,
        color: str = BOX_COLOR,
        show_centers: bool = True,
) -> Tuple[plt.Figure, np.ndarray]:
    """
    Map the bounding boxes of the training scenes of each subset.

    Draws one map panel per subset, so boxes of different subsets never need to be
    told apart by color. Boxes are drawn as thin outlines with a light, translucent
    fill, so that regions sampled by many scenes appear darker.

    Args:
        stats: A dict mapping subset names to the statistics datasets returned by
            'GPROFNNHRDataset.calculate_statistics'.
        extent: The map extent (lon_min, lon_max, lat_min, lat_max). Defaults to
            the whole globe.
        ncols: The number of panel columns.
        color: The color of the boxes and center markers.
        show_centers: Whether to mark the central pixel of each scene.

    Return:
        A tuple (fig, axs) containing the figure and the array of map axes. Unused
        panels are removed.
    """
    import cartopy.crs as ccrs
    import cartopy.feature as cfeature
    from matplotlib.collections import PolyCollection

    subsets = list(stats)
    if len(subsets) == 0:
        raise ValueError("No subsets to plot.")
    ncols = min(ncols, len(subsets))
    nrows = int(np.ceil(len(subsets) / ncols))
    crs = ccrs.PlateCarree()
    fig, axs = plt.subplots(
        nrows, ncols, figsize=(5.5 * ncols, 3.2 * nrows), squeeze=False,
        subplot_kw={"projection": crs}, layout="constrained",
    )
    for ax, subset in zip(axs.flat, subsets):
        data = stats[subset]
        polygons = _box_polygons(data)
        if polygons:
            ax.add_collection(PolyCollection(
                polygons, facecolors=color, edgecolors=color, alpha=0.15,
                linewidths=0.6, transform=crs,
            ))
        if show_centers:
            ax.scatter(
                data["longitude_center"], data["latitude_center"], s=4, color=color,
                linewidths=0, transform=crs, zorder=3,
            )
        if extent is None:
            ax.set_global()
        else:
            ax.set_extent(extent, crs=crs)
        ax.coastlines(resolution="110m", linewidth=0.5, color="0.3")
        ax.add_feature(cfeature.BORDERS, linewidth=0.3, edgecolor="0.6")
        gl = ax.gridlines(draw_labels=True, linewidth=0.3, color="0.8")
        gl.top_labels = False
        gl.right_labels = False
        n_scenes = int(data.sizes.get("files", 0))
        ax.set_title(f"{subset} (n = {n_scenes:,} scenes)", loc="left", fontsize=10)
    for ax in axs.flat[len(subsets):]:
        ax.remove()
    return fig, axs
