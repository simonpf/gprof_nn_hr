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
from pansat.utils import resample_data
from pyresample.geometry import SwathDefinition
import xarray as xr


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
    cmb_data["precipitationType"] = cmb_data["precipitationType"].astype(np.float32).where(0 <= cmb_data["precipitationType"])
    cmb_data["precipTotWaterCont"] = cmb_data["precipTotWaterCont"].where(0 <= cmb_data["precipTotWaterCont"])
    cmb_data["precipLiqWaterCont"] = cmb_data["precipLiqWaterCont"].where(0 <= cmb_data["precipLiqWaterCont"])
    cmb_data["cloudIceWaterCont"] = cmb_data["cloudIceWaterCont"].where(0 <= cmb_data["cloudIceWaterCont"])
    cmb_data = cmb_data.coarsen(vertical_bins=2).mean().isel(vertical_bins=slice(None, None, -1)).isel(vertical_bins=slice(0, 40))
    for var in [
            "precipTotWaterCont",
            "precipLiqWaterCont",
            "cloudIceWaterCont",
            "cloudLiqWaterCont"
    ]:
        cmb_data[var] = cmb_data[var].bfill(dim="vertical_bins")

    rwc = cmb_data["precipLiqWaterCont"]
    swc = cmb_data["precipTotWaterCont"] - cmb_data["precipLiqWaterCont"]
    lwc = cmb_data["cloudLiqWaterCont"]
    iwc = cmb_data["cloudIceWaterCont"]

    slc_rec = l2a_gpmslh_gpm_dpr_v07c.get(cmb_data.scan_time.data[0])
    slc_data = l2a_gpmslh_gpm_dpr_v07c.open(
        slc_rec[0],
        slcs={"scans": slice(*cmb_granule.primary_index_range)}
    )
    slc_data = slc_data.where(-1000 <= slc_data.latent_heating).coarsen(vertical_bins=2).mean()
    slc_data = slc_data.bfill("vertical_bins")

    input_swath = SwathDefinition(lons=input_obs.longitude.data, lats=input_obs.latitude.data)
    slc_data = slc_data.drop_vars(("latitude", "longitude", "scan_time"))

    surface_precip_tot = cmb_data["estim_surf_precip_tot_rate"]
    surface_rain = cmb_data["estim_surf_precip_liq_rate"]
    surface_snow = surface_precip_tot - surface_rain

    data = xr.Dataset({
        "latitude": cmb_data["latitude"],
        "longitude": cmb_data["longitude"],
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
