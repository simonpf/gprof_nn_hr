"""
gprof_nn_hr.utils
=================

A collection of utility functions for the 'gprof_nn_hr' package.
"""
from typing import List, Optional, Union

import numpy as np
import xarray as xr


def great_circle_distance(
        lats_1: Union[np.ndarray, float],
        lons_1: Union[np.ndarray, float],
        lats_2: Union[np.ndarray, float],
        lons_2: Union[np.ndarray, float],
):
    """
    Approximate distance between locations on earth.

    Uses haversine formulat with an earth radius of 6 371 km.

    Args:
        lats_1: Latitude coordinates of starting points.
        lons_1: Longitude coordinates of starting points.
        lats_2: Latitude coordinates of target points.
        lons_2: Longitude coordinates of target points.

    Return:
        The distance between the points described by the input
        arrays in m.
    """
    lats_1 = np.deg2rad(lats_1)
    lons_1 = np.deg2rad(lons_1)
    lats_2 = np.deg2rad(lats_2)
    lons_2 = np.deg2rad(lons_2)

    d_lons = lons_2 - lons_1
    d_lats = lats_2 - lats_1

    a = np.sin(d_lats / 2.0) ** 2 + np.cos(lats_1) * np.cos(lats_2) * np.sin(
        d_lons / 2.0) ** 2
    c = 2 * np.arcsin(np.sqrt(a))

    R = 6371e3
    return R * c


def get_lowest_clutter_free_bin(data: xr.Dataset) -> np.ndarray:
    """
    Determine the index of the lowest clutter-free bin.

    Args:
        data: An xarray.Dataset containing the synergetic hydrometeor
            type classification.

    Return:
        A xarray.DataArray containing the index of the lowest clutter-free bin.
    """
    mask = data.cpr_detection.data
    valid = np.flip(~np.isin(mask, [0, -1, 9, 10, 11, 12]), -1)
    inds = []
    for ind in range(valid.shape[0]):
        locs = np.where(valid[ind])[0]
        if 0 < len(locs):
            inds.append(np.min(locs))
        else:
            inds.append(-1)

    inds = np.array(inds)
    invalid = inds < 0
    inds = data.range_bins.size - 1 - np.array(inds)
    inds[invalid] = -1

    return xr.DataArray(
        inds,
        dims=("rays",)
    )


def extract_scenes(
        data: xr.Dataset,
        n_scans: int = 128,
        n_pixels: int = 128,
        min_valid: int = 20,
        overlapping: bool = False,
        reference_var: str = "surface_precip",
        offset: Optional[int] = None
) -> List[xr.Dataset]:
    """
    Extract scenes from an xr.Dataset containing satellite
    observations.

    Args:
        data: xarray.Dataset containing GPM observations from which to
            extract training scenes.
        n_scans: The number of scans in a single scene.
        n_pixels: The number of pixels in a single scene.
        min_valid: The minimum number of pixels with valid surface
            precipitation.
        overlapping: Boolean flag indicating whether or not the
            extracted scenes should be overlapping or not.
        reference_var: The variable to use to determine valid
            pixels.
        offset: An optional, random offset  applied to the center of each extracted
            scene.

    Return:
        A list of scenes extracted from the provided observations.
    """
    n_scans_tot = data.scans.size
    n_pixels_tot = data.pixels.size

    def get_valid(dataset):
        if isinstance(reference_var, (list, tuple)):
            valid = np.isfinite(dataset[reference_var[0]])
            for ref_var in reference_var[1:]:
                valid *= np.isfinite(dataset[ref_var])
        else:
            valid = np.isfinite(dataset[reference_var])
        if valid.ndim > 2:
            valid = valid.any([dim for dim in valid.dims if not dim in ["scans", "pixels"]])
        return valid

    valid = np.stack(np.where(get_valid(data)), -1)
    valid_inds = list(np.random.permutation(valid.shape[0]))

    scenes = []

    while len(valid_inds) > 0:

        ind = np.random.choice(valid_inds)
        scan_cntr, pixel_cntr = valid[ind]

        if offset is not None:
            lower_bound = scan_cntr - offset
            upper_bound = scan_cntr + offset
            if lower_bound < upper_bound:
                scan_cntr = max(np.random.randint(lower_bound, upper_bound), n_scans // 2)
                scan_cntr = min(scan_cntr, n_scans_tot - n_scans // 2)

            lower_bound = pixel_cntr - offset
            upper_bound = pixel_cntr + offset
            if lower_bound < upper_bound:
                pixel_cntr = max(np.random.randint(lower_bound, upper_bound), n_pixels // 2)
                pixel_cntr = min(pixel_cntr, n_pixels_tot - n_pixels // 2)

        scan_start = min(max(scan_cntr - n_scans // 2, 0), n_scans_tot - n_scans)
        scan_end = scan_start + n_scans
        pixel_start = min(max(pixel_cntr - n_pixels // 2, 0), n_pixels_tot - n_pixels)
        pixel_end = pixel_start + n_pixels

        subscene = data[
            {
                "scans": slice(scan_start, scan_end),
                "pixels": slice(pixel_start, pixel_end),
            }
        ]
        if (subscene.scans.size < n_scans) or (subscene.pixels.size < n_pixels):
            valid_inds.remove(ind)
            continue

        n_valid = get_valid(subscene).sum()
        if n_valid >= min_valid:
            scenes.append(subscene)
            if overlapping:
                covered = (
                    (valid[..., 0] >= scan_start - n_scans // 2) *
                    (valid[..., 0] < scan_end + n_scans // 2) *
                    (valid[..., 1] >= pixel_start - n_pixels // 2) *
                    (valid[..., 1] < pixel_end + n_pixels // 2)
                )
            else:
                covered = (
                    (valid[..., 0] >= scan_start) *
                    (valid[..., 0] < scan_end) *
                    (valid[..., 1] >= pixel_start) *
                    (valid[..., 1] < pixel_end)
                )
            covered = np.where(covered)[0]
            valid_inds = [ind for ind in valid_inds if not ind in covered]
        else:
            valid_inds.remove(ind)

    return scenes


def get_snow_std(data: xr.Dataset):
    """
    Calculate the relative standard deviation of snowfall in the three
    lowest bins.
    Args:
        data: A dataset containing the EarthCARE data as well as the
            location of the lowest clutter-free bin.

    Return:
        The relative standard deviation in the lowermost bins in
        percent.
    """
    lcb = data.lowest_clutter_free_bin.data
    valid_lcb = 0 <= lcb
    lcb_1 = np.where(valid_lcb, lcb - 1, -1)
    lcb_2 = np.where(valid_lcb, lcb - 2, -1)

    rays = np.arange(data.rays.size)
    rr = np.where(valid_lcb, data.snowfall_rate.data[rays, lcb], 0.0)
    rr_1 = np.where(valid_lcb, data.snowfall_rate.data[rays, lcb_1], 0.0)
    rr_2 = np.where(valid_lcb, data.snowfall_rate.data[rays, lcb_2], 0.0)

    rr_all = np.stack((rr, rr_1, rr_2))
    rr_all = np.nan_to_num(rr_all, nan=0.0)
    rr_std = np.std(rr_all, axis=0)
    rr_mean = np.mean(rr_all, axis=0)

    rr_std = 100.0 * rr_std / rr_mean
    return rr_std


def get_rain_std(data: xr.Dataset):
    """
    Calculate the relative standard deviation of snowfall in the three
    lowest bins.

    Args:
        data: A dataset containing the EarthCARE data as well as the
            location of the lowest clutter-free bin.

    Return:
        The relative standard deviation in the lowermost bins in
        percent.
    """
    lcb = data.lowest_clutter_free_bin.data
    valid_lcb = 0 <= lcb
    lcb_1 = np.where(valid_lcb, lcb - 1, -1)
    lcb_2 = np.where(valid_lcb, lcb - 2, -1)

    rays = np.arange(data.rays.size)
    rr = np.where(valid_lcb, data.rain_rate.data[rays, lcb], 0.0)
    rr_1 = np.where(valid_lcb, data.rain_rate.data[rays, lcb_1], 0.0)
    rr_2 = np.where(valid_lcb, data.rain_rate.data[rays, lcb_2], 0.0)

    rr_all = np.stack((rr, rr_1, rr_2))
    rr_all = np.nan_to_num(rr_all, nan=0.0)
    rr_std = np.std(rr_all, axis=0)
    rr_mean = np.mean(rr_all, axis=0)

    rr_std = 100.0 * rr_std / rr_mean
    return rr_std


def get_surface_bin(data: xr.Dataset):
    """
    Calculate the index of the last bin containing the surface.

    Args:
        data: A dataset containing the EarthCARE data as well as the
            location of the lowest clutter-free bin.

    Return:
        A numpy array containing the bin indixes of the highest bin classified
        as surface.
    """
    ground = []
    for ind in range(data.rays.size):
        col = data.synergetic_detection.data[ind]
        grnd = np.where(col == 0)[0]
        if 0 < len(grnd):
            ground.append(grnd[0])
        else:
            ground.append(-1)
    ground = np.array(ground)
    return ground


def get_phase_lowest_bin(data: xr.Dataset):
    """
    Determine the precipitation phase in the lowest bin above the surface.

    Args:
        data: A dataset containing the EarthCARE data as well as the
            location of the lowest clutter-free bin.

    Return:
        A classification of the observed precipitation with classes 0 = clear,
        1 = rain, 2 = mixed precipitation, 3 = snow.
    """
    ground = []
    for ind in range(data.rays.size):
        col = data.synergetic_detection.data[ind]
        grnd = np.where(col == 0)[0]
        if 0 < len(grnd):
            ground.append(grnd[0])
        else:
            ground.append(-1)
    ground = np.array(ground)
    invalid = ground < 0
    htypes = data.synergetic_detection.data[
        np.arange(data.rays.size), ground - 1
    ]
    clear = np.isin(htypes, [1, 4, 7, 8, 19, 20, 21])
    rain = np.isin(htypes, [2, 5, 9, 10, 11])
    mixed = np.isin(htypes, [6, 12, 13, 15])
    snow = np.isin(htypes, [3,  14, 16, 17])

    phase = np.nan * np.zeros_like(clear, dtype=np.float32)
    phase[clear] = 0.0
    phase[rain] = 1.0
    phase[mixed] = 2.0
    phase[snow] = 3.0

    return phase


def get_type_lowest_bin(data: xr.Dataset):
    """
    Extract the hydrometeor class in the lowest bin above the
    surface.

    Args:
        data: A dataset containing the EarthCARE data as well as the
            location of the lowest clutter-free bin.

    Return:
        An array containing the hydrometeor type as detected in the lowest
        non-surface bin.
    """
    ground = []
    for ind in range(data.rays.size):
        col = data.synergetic_detection.data[ind]
        grnd = np.where(col == 0)[0]
        if 0 < len(grnd):
            ground.append(grnd[0])
        else:
            ground.append(-1)
    ground = np.array(ground)
    invalid = ground < 0
    htypes = data.synergetic_detection.data[
        np.arange(data.rays.size), ground - 1
    ]
    return np.array(htypes)


def get_type_lowest_clutter_free_bin(data: xr.Dataset):
    """
    Extract the hydrometeor class in the lowest clutter-free bin.

    Args:
        data: A dataset containing the EarthCARE data as well as the
            location of the lowest clutter-free bin.

    Return:
        An array containing the hydrometeor type as detected in the lowest
        non-surface bin. If no valid clutter-free been was detected -1 is returned.
    """
    lcb = data.lowest_clutter_free_bin.data
    valid_lcb = 0 <= lcb
    rays = np.arange(data.rays.size)
    return np.where(
        valid_lcb,
        data.synergetic_detection.data[rays, lcb],
        -1
    )


def get_surface_snow(data: xr.Dataset):
    """
    Get surface snow including no snow.

    Args:
        data: The xarray.Dataset containing the EarthCARE input data.

    Return:
        A numpy array containing the near-surface snowfall rate.
    """
    htype = data.synergetic_detection[{"range_bins": data.lowest_clutter_free_bin}]
    htype = htype.astype(np.float32)
    htype[data.lowest_clutter_free_bin < 0] = np.nan
    snow = data.snowfall_rate[{"range_bins": data.lowest_clutter_free_bin}] * 3.6e3
    return snow


def get_surface_rain(data: xr.Dataset):
    """
    Get liquid surface precip.

    Args:
        data: The xarray.Dataset containing the EarthCARE input data.

    Return:
        A numpy array containing the near-surface rainfall rate.
    """
    htype = data.synergetic_detection[{"range_bins": data.lowest_clutter_free_bin}]
    htype = htype.astype(np.float32)
    htype[data.lowest_clutter_free_bin < 0] = np.nan
    rain = data.rain_rate[{"range_bins": data.lowest_clutter_free_bin}] * 3.6e3
    return rain
