"""
gprof_nn_hr.reference_sensors
=============================

This module defines the reference sensors (GPM DPR, and EarthCARE) that
are used as training targets by the GPROF-NN HR retrieval.
"""
from typing import Set


import numpy as np
from pansat.granule import Granule
from pansat.products.satellite.gpm import (
    l2b_corra2022_gpm_dprgmi_v07c,
    l2a_gpmslh_gpm_dpr_v07c
)
from pansat.products.satellite.earth_care import (
    l2b_acm_cap,
    l2b_ac__tc_,
    l2b_acm_clp,
)
from pansat.utils import resample_data, resample_unique
from pyresample.geometry import SwathDefinition
from scipy.stats import binned_statistic
import xarray as xr

from gprof_nn_hr.utils import (
    get_lowest_clutter_free_bin,
    get_surface_rain,
    get_surface_snow,
    get_type_lowest_clutter_free_bin,
    get_type_lowest_bin,
)


_ALL_SENSORS = {}


class ReferenceSensor:
    """
    Represents a sensor from which reference precipitation estimates are
    extracted to be used a training targets for GPROF-NN HR.
    """
    def __init__(
            self,
            name,
            pansat_product,
            load_targets
    ):
        self.name = name
        self.pansat_product = pansat_product
        self.load_targets = load_targets

        global _ALL_SENSORS
        _ALL_SENSORS[name] = self


def get_reference_sensor(name: str) -> ReferenceSensor:
    """
    Retrieve reference sensor object by name.

    Args:
        name: The name of the sensor.

    Return:
        A sensor object representing the sensor.
    """
    if not name in _ALL_SENSORS:
        raise ValueError(
            f"Sensor '{name}' is not known. Available input sensors are {list(_ALL_SENSORS)}.",
        )
    return _ALL_SENSORS[name]


################################################################################
# GPM DPR
################################################################################


def load_combined_target_data(
        cmb_granule: Granule,
        input_obs: xr.Dataset
) -> xr.Dataset:
    """
    Load and resample combined reference data to input data swath.

    Args:
        cmb_graules: The combined granules matched to the input observations.
        input_obs: The input observations.

    Return:
        The loaded CMB training data
    """
    cmb_data = cmb_granule.open()
    cmb_data = cmb_data.where(0 <= cmb_data["estim_surf_precip_tot_rate"])
    ptype = cmb_data["precipitationType"].data
    invalid = ptype < 0
    precip_type = ptype // 10_000_000


    cmb_data["precipitationType"] = cmb_data["precipitationType"].astype(np.float32).where(0 <= cmb_data["precipitationType"])
    cmb_data["precipTotWaterCont"] = cmb_data["precipTotWaterCont"].where(0 <= cmb_data["precipTotWaterCont"])
    cmb_data["precipLiqWaterCont"] = cmb_data["precipLiqWaterCont"].where(0 <= cmb_data["precipLiqWaterCont"])
    cmb_data["cloudIceWaterCont"] = cmb_data["cloudIceWaterCont"].where(0 <= cmb_data["cloudIceWaterCont"])
    cmb_data = cmb_data.coarsen(vertical_bins=4).mean().isel(vertical_bins=slice(None, None, -1)).isel(vertical_bins=slice(0, 20))
    cmb_data = cmb_data.reset_index(("vertical_bins",)).drop_vars(("vertical_bins",))

    rwc = cmb_data["precipLiqWaterCont"]
    swc = cmb_data["precipTotWaterCont"] - cmb_data["precipLiqWaterCont"]
    lwc = cmb_data["cloudLiqWaterCont"]
    iwc = cmb_data["cloudIceWaterCont"]

    slc_rec = l2a_gpmslh_gpm_dpr_v07c.get(cmb_data.scan_time.data[0])
    slc_data = l2a_gpmslh_gpm_dpr_v07c.open(
        slc_rec[0],
        slcs={"scans": slice(*cmb_granule.primary_index_range)}
    )
    slc_data = slc_data.where(-1000 <= slc_data.latent_heating).coarsen(vertical_bins=4).mean()

    input_swath = SwathDefinition(lons=input_obs.longitude.data, lats=input_obs.latitude.data)
    slc_data = slc_data.drop_vars(("latitude", "longitude", "scan_time"))
    slc_data = slc_data.reset_index(("vertical_bins",)).drop_vars(("vertical_bins",))

    surface_precip_tot = cmb_data["estim_surf_precip_tot_rate"]
    surface_rain = cmb_data["estim_surf_precip_liq_rate"]
    surface_snow = surface_precip_tot - surface_rain

    data = xr.Dataset({
        "latitude": cmb_data["latitude"],
        "longitude": cmb_data["longitude"],
        "time": cmb_data["scan_time"],
        "surface_precip": surface_precip_tot,
        "surface_rain": surface_rain,
        "surface_snow": surface_snow,
        "precipitation_type": cmb_data["precipitationType"].astype(np.float32),
        "rain_water_content": rwc,
        "snow_water_content": swc,
        "liquid_water_content": lwc,
        "ice_water_content": iwc,
        "latent_heating": slc_data.latent_heating,
    })
    data_r = resample_data(
        data,
        input_swath,
        radius_of_influence=5e3,
        new_dims=("scans", "pixels")
    )

    time_diff = np.abs(data_r.time - input_obs.scan_time)
    data_r = data_r.where(time_diff < np.timedelta64(15, "m"))

    data = xr.merge((input_obs, data_r))
    return data


gpm_dpr = ReferenceSensor(
    "gpm_dpr",
    l2b_corra2022_gpm_dprgmi_v07c,
    load_combined_target_data
)


################################################################################
# EarthCARE
################################################################################


def load_earth_care_target_data(
        earth_care_granule: Granule,
        input_obs: xr.Dataset
) -> xr.Dataset:
    """
    Load and resample EarthCARE data to match input observations.

    Args:
        earth_care_granule: The combined granules matched to the input observations.
        input_obs: The input observations.

    Return:
        The loaded CMB training data
    """
    ec_data = earth_care_granule.open()
    ec_data["lowest_clutter_free_bin"] = get_lowest_clutter_free_bin(ec_data)

    time_range = earth_care_granule.time_range
    central_time = time_range.start + 0.5 * (time_range.end - time_range.start)
    cap_rec = l2b_acm_cap.get(central_time)
    if len(cap_rec) == 0:
        raise ValueError(
            "No ACM CAP record for granule %s.", earth_care_granule
        )
    lons_tc = ec_data.longitude.data
    lats_tc = ec_data.latitude.data
    swath = SwathDefinition(lons=lons_tc, lats=lats_tc)
    cap_data = resample_data(cap_rec[0].open(), swath, new_dims=("rays",))

    cap_vars = [
        "rain_rate", "snowfall_rate", "ice_water_content", "rain_water_content",
        "liquid_water_content", "snowfall_rate",
    ]
    for cap_var in cap_vars:
        ec_data[cap_var] = cap_data[cap_var]

    htype = ec_data.synergetic_detection
    htype_lowest = get_type_lowest_bin(ec_data)
    htype_lcb = get_type_lowest_clutter_free_bin(ec_data)
    rain = get_surface_rain(ec_data)
    snow = get_surface_snow(ec_data)

    precipitating = np.isin(htype_lowest, (2, 3, 5))
    rain = rain.where(precipitating, 0.0)
    snow = snow.where(precipitating, 0.0)
    valid_vals = (0.0 <= rain) * (rain < 10.0) * (0.0 <= snow) * (snow < 10.0)
    snow = snow.where(valid_vals)
    rain = rain.where(valid_vals)

    cloud = ~((htype == 1) + (21 < htype))
    invalid = htype.isin((-1, 0, 2, 3, 4))
    iwc = cap_data.ice_water_content.where(~invalid, 0.0)
    lwc = cap_data.liquid_water_content.where(~invalid, 0.0)
    rwc = cap_data.rain_water_content.where(~invalid, 0.0)

    height = cap_data.height

    iwc_profiles = []
    rwc_profiles = []
    lwc_profiles = []
    height_bins = np.linspace(0, 20, 21)
    for ray in iwc.rays.data:
        iwc_c = iwc[{"rays": ray}]
        lwc_c = lwc[{"rays": ray}]
        rwc_c = rwc[{"rays": ray}]
        height_c = height[{"rays": ray}]

        if np.isnan(height_c).any():
            iwc_profiles.append(np.nan * np.ones(height_bins.size - 1))
            rwc_profiles.append(np.nan * np.ones(height_bins.size - 1))
            lwc_profiles.append(np.nan * np.ones(height_bins.size - 1))
        else:
            iwc_c = binned_statistic(height_c / 1e3, iwc_c, bins=height_bins)[0]
            iwc_profiles.append(iwc_c)
            rwc_c = binned_statistic(height_c / 1e3, rwc_c, bins=height_bins)[0]
            rwc_profiles.append(rwc_c)
            lwc_c = binned_statistic(height_c / 1e3, lwc_c, bins=height_bins)[0]
            lwc_profiles.append(lwc_c)

    iwc = xr.DataArray(
        np.stack(iwc_profiles),
        dims=("rays", "height")
    )
    lwc = xr.DataArray(
        np.stack(lwc_profiles),
        dims=("rays", "height")
    )
    rwc = xr.DataArray(
        np.stack(rwc_profiles),
        dims=("rays", "height")
    )
    height = 0.5 * (height_bins[1:] + height_bins[:-1])

    max_len = cap_data.rays.size // 5 * 5
    lats = cap_data.latitude[{"rays": slice(2, max_len, 5)}]
    lons = cap_data.longitude[{"rays": slice(2, max_len, 5)}]
    iwc = iwc.coarsen(rays=5, boundary="trim").mean().reset_coords(drop=True)
    lwc = lwc.coarsen(rays=5, boundary="trim").mean().reset_coords(drop=True)
    rwc = rwc.coarsen(rays=5, boundary="trim").mean().reset_coords(drop=True)
    rain = rain.coarsen(rays=5, boundary="trim").mean().reset_coords(drop=True)
    snow = snow.coarsen(rays=5, boundary="trim").mean().reset_coords(drop=True)
    htype_lowest = htype_lowest[2:max_len:5]
    htype_lcb = htype_lcb[2:max_len:5]

    ec_data = xr.Dataset({
        "time": ec_data.time[{"rays": slice(2, max_len, 5)}].reset_coords(drop=True),
        "latitude": lats,
        "longitude": lons,
        "ice_water_content": iwc,
        "rain_water_content": rwc,
        "liquid_water_content": lwc,
        "surface_rain": rain,
        "surface_snow": snow,
        "surface_precip": rain + snow,
        "htype_lowest": (("rays",), htype_lowest),
        "htype_lcb": (("rays",), htype_lcb),
    })

    swath = SwathDefinition(
        lons=input_obs.longitude.data,
        lats=input_obs.latitude.data
    )

    ec_data = resample_unique(
        ec_data,
        swath,
        new_dims=("scans", "pixels"),
        maximum_distance=5e3
    )
    valid = np.abs(ec_data.time - input_obs.scan_time) < np.timedelta64(15, "m")
    target_vars = [
        "ice_water_content", "rain_water_content", "surface_rain", "surface_snow",
        "surface_precip", "htype_lowest", "htype_lcb"
    ]
    ec_data = ec_data.where(valid)
    return xr.merge((input_obs, ec_data))


earth_care = ReferenceSensor(
    "earth_care",
    l2b_ac__tc_,
    load_earth_care_target_data
)
