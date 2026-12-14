"""
gprof_nn_hr.merged_ir
=====================

This module provides functionality to add IR window channel Tbs.
"""
import logging
from functools import cache

import numpy as np
import pansat.environment as penv
from pansat.time import TimeRange
from pansat.products.satellite.gpm import merged_ir
import xarray as xr


LOGGER = logging.getLogger(__name__)


@cache
def get_merged_ir_index():
    """
    Get pansat index for merged IR files.
    """
    idx = penv.get_index(merged_ir)
    return idx


def add_merged_ir(dataset: xr.Dataset) -> xr.Dataset:
    """
    Add merged IR observations to microwave observations.

    Args:
        dataset: A xr.Dataset containing GPM microwave observations with longitude,
            latitude, and scan time coordinates.

    Return:
        A copy of the input dataset with the IR Tbs contained in the 'tbs_ir' variable.
    """
    lon = dataset.longitude
    lat = dataset.latitude
    scan_time = dataset.scan_time
    valid_times = scan_time.data[np.isfinite(scan_time)]
    time_min = valid_times.min()
    time_max = valid_times.max()
    time_range = TimeRange(
        time_min - np.timedelta64(30, "m"),
        time_max + np.timedelta64(30, "m"),
    )

    granules = get_merged_ir_index().find(time_range=time_range)
    if len(granules) == 0:
        LOGGER.warning(
            "Didn't find any Merged-IR data for input data in time range %s -- %s.",
            time_min,
            time_max
        )
        return dataset
    ir_files = set([granule.file_record.local_path for granule in granules])

    valid_lats = lat.data[np.isfinite(lat.data)]
    valid_lons = lon.data[np.isfinite(lon.data)]
    lat_min = valid_lats.min()
    lat_max = valid_lats.max()
    lon_min = valid_lons.min()
    lon_max = valid_lons.max()

    if 180 <= np.abs(lon_max - lon_min):
        lon_min = -180
        lon_max = 180

    ir_data_all = []
    for ir_file in ir_files:
        with xr.open_dataset(ir_file) as ir_data:
            lat_ir = ir_data.lat.data
            lon_ir = ir_data.lon.data
            lat_mask = (lat_min <= lat_ir) * (lat_ir <= lat_max)

            # Collocation might be outside of lat range.
            if not lat_mask.any():
                tbs_ir = np.nan * np.zeros(
                    (dataset.scans.size, dataset.pixels.size),
                    dtype=np.float32
                )
                dataset["tbs_ir"] = (("scans", "pixels"), tbs_ir)
                return dataset

            lat_start, lat_end = np.where(lat_mask)[0][[0, -1]]
            lon_mask = (lon_min <= lon_ir) * (lon_ir <= lon_max)
            lon_start, lon_end = np.where(lon_mask)[0][[0, -1]]
            ir_data = ir_data[{
                "lat": slice(lat_start, lat_end), "lon": slice(lon_start, lon_end)
            }]
            ir_data_all.append(ir_data)

    ir_data = xr.concat(ir_data_all, dim="time")
    tbs_ir = ir_data.Tb.interp(
        lat=dataset.latitude,
        lon=dataset.longitude,
        time=dataset.scan_time
    )

    dataset = dataset.copy(deep=True)
    dataset["tbs_ir"] = (("scans", "pixels"), tbs_ir.data)
    return dataset
