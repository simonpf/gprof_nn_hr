"""
gprof_nn_hr.input_sensors
=========================

Defines the sensors supported by the high-resolution GPROF retrieval.
"""
from copy import copy
from pathlib import Path
from typing import Callable, List

import numpy as np
from pansat.products import Product
from pansat.products.satellite.gpm import (
    l1c_r_xcal2016c_gpm_gmi_v08a,
    l1c_xcal2021v_f16_ssmis_v08a,
    l1c_xcal2021v_f17_ssmis_v08a,
    l1c_xcal2021v_f18_ssmis_v08a,
    l1c_xcal2016v_gcomw1_amsr2_v08a,
    l1c_xcal2026v_gosatgw_amsr3_v08a,
    l1c_xcal2026v_gosatgw_amsr3_parv821,
    l1c_xcal2026v_wsfm1_mwi_v08a,
)
from pansat.products.satellite.noaa.gaasp import (
    l1b_gaasp_gw1_amsr2,
    l1b_gaasp_ggw_amsr3,
)
from pansat.utils import resample_data
from pyresample import kd_tree
from pyresample.geometry import SwathDefinition
import xarray as xr


SLOT_MAPS = {
    "gmi": {
        0: (1, 0),
        1: (1, 1),
        2: (1, 2),
        3: (1, 3),
        4: (1, 4),
        6: (1, 5),
        7: (1, 6),
        8: (1, 7),
        9: (1, 8),
        10: (2, 0),
        11: (2, 1),
        13: (2, 2),
        14: (2, 3),
    },
    "ssmis": {
        2: (1, 0),
        3: (1, 1),
        4: (1, 2),
        6: (2, 0),
        7: (2, 1),
        8: (4, 0),
        9: (4, 1),
        11: (3, 0),
        12: (3, 1),
        13: (3, 2),
        14: (3, 3),
    },
    "mwi": {
        0: (1, 0),
        1: (1, 1),
        2: (2, 0),
        3: (2, 1),
        4: (3, 0),
        6: (4, 0),
        7: (4, 1),
        8: (5, 0),
        9: (5, 1),
    },
    "amsr2": {
        0: (1, 0),
        1: (1, 1),
        2: (2, 0),
        3: (2, 1),
        4: (3, 0),
        5: (3, 1),
        6: (4, 0),
        7: (4, 1),
        8: (5, 0),
        9: (5, 1),
    },
    "amsr2_noaa": {
        0: (1, 0),
        1: (1, 1),
        2: (1, 2),
        3: (1, 3),
        4: (1, 4),
        5: (1, 5),
        6: (1, 6),
        7: (1, 7),
        8: (2, 0),
        9: (2, 1),
    },
    "amsr3": {
        0: (2, 0),
        1: (2, 1),
        2: (3, 0),
        3: (3, 1),
        4: (4, 0),
        5: (4, 1),
        6: (5, 0),
        7: (5, 1),
        8: (6, 0),
        9: (6, 1),
        10: (8, 0),
        13: (9, 0),
        14: (9, 1),
    },
    "amsr3_noaa": {
        0: (1, 0),
        1: (1, 1),
        2: (2, 0),
        3: (2, 1),
        4: (3, 0),
        5: (3, 1),
        6: (4, 0),
        7: (4, 1),
        8: (5, 0),
        9: (5, 1),
        10: (7, 0),
        13: (8, 0),
        14: (8, 1),
    },
}

_ALL_SENSORS = {}


class InputSensor:
    """
    A passive microwave sensor and the means to read its L1C data.

    Attributes:
        pansat_product: The pansat product representing the sensor's GPM L1C
            product.
        read_l1c: Function that reads an L1C file and interpolates its
            observations to a common swath.
    """

    def __init__(
        self,
        name: str,
        pansat_product: Product,
        load_observations: Callable[[Path], xr.Dataset],
    ):
        """
        Args:
            pansat_product: The pansat product representing the sensor's GPM
                L1C product.
            load_observations: Function that takes the path of an L1C file and returns
                an xarray.Dataset containing the file's observations
                interpolated to a common swath.
        """
        self.name = name
        self.pansat_product = pansat_product
        self.load_observations = load_observations

        global _ALL_SENSORS
        _ALL_SENSORS[self.name] = self

    def matches(self, path: Path) -> bool:
        """
        Check if input file matches given input sensor.
        """
        return self.pansat_product.matches(path)

    def load_observations_from_file(self, path: Path) -> xr.Dataset:
        """
        Load observations from file.

        This uses the Pansat product definition to load the raw data into an xarray.Dataset
        and then preprocesses the observations using the sensor's load_observation method..
        """
        data = self.pansat_product.open(path)
        return self.load_observations(data)


def get_input_sensor(name: str) -> InputSensor:
    """
    Retrieve input sensor object by name.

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


def get_all_sensors() -> List[InputSensor]:
    """
    Retrieve list of all known input sensors.

    Return
        A list containing all known input sensors.
    """
    return copy(_ALL_SENSORS)


def _mask_fill_values(var: xr.Variable) -> np.ndarray:
    """
    Replace the fill values of a variable, which pansat doesn't mask, with NaN.
    """
    values = var.data
    fill_value = var.attrs.get("_FillValue")
    if fill_value is None:
        return values
    return np.where(values == fill_value, np.nan, values).astype(values.dtype)


def remap_swaths(
    data: xr.Dataset,
    target_swath: int,
    radius_of_influence: float = 10e3,
    scan_margin: int = 50,
) -> xr.Dataset:
    """
    Map the observations from all swaths of an L1C file to the pixels of a
    single swath using nearest-neighbor interpolation.

    The swaths of a sensor are observed by different feedhorns, so pixels with
    the same scan and pixel index can be several tens of kilometers apart.
    The remapping is therefore based on the geolocation of each pixel.

    Because the beginning and end of an orbit overlap, the remapping is
    performed separately for the first and the second half of the target
    scans. Each half only uses source scans from the same half extended by
    'scan_margin' scans, which prevents target pixels at the beginning of the
    orbit from being matched with source pixels at its end and vice versa.

    Args:
        data: An xarray.Dataset containing L1C data as loaded by pansat, i.e.,
            with the variables of swath 'i' suffixed with '_s<i>'.
        target_swath: The index of the swath to map the observations to.
        radius_of_influence: The maximum distance in meters between a target
            pixel and its nearest neighbor. Target pixels without a neighbor
            within this distance, or whose nearest neighbor is missing, are
            set to NaN.
        scan_margin: The number of source scans from the other half of the
            orbit to include in the remapping of each half. Must be larger
            than the along-track offset between the swaths in scans.

    Return:
        An xarray.Dataset with dimensions 'scans' and 'pixels' containing the
        latitude and longitude of the target swath and all swath-specific
        variables mapped to the target swath.
    """
    lats_t = _mask_fill_values(data[f"latitude_s{target_swath}"].variable)
    lons_t = _mask_fill_values(data[f"longitude_s{target_swath}"].variable)

    n_scans = lats_t.shape[0]
    half = n_scans // 2
    # Pairs of target scans and the source scans used to remap them.

    remapped = {
        "latitude": (("scans", "pixels"), lats_t),
        "longitude": (("scans", "pixels"), lons_t),
        f"tbs_s{target_swath}": (
            ("scans", "pixels", f"channels_s{target_swath}"), data[f"tbs_s{target_swath}"].data
        ),
    }
    eia_v = f"incidence_angle_s{target_swath}"
    if eia_v in data:
        remapped[eia_v] = (("scans", "pixels"), data[f"incidence_angle_s{target_swath}"].data)

    swaths = sorted(
        int(name[len("latitude_s"):])
        for name in data.variables
        if name.startswith("latitude_s")
    )
    for swath in swaths:

        if swath == target_swath:
            continue

        lats = _mask_fill_values(data[f"latitude_s{swath}"].variable)
        lons = _mask_fill_values(data[f"longitude_s{swath}"].variable)
        swath_vars = [f"tbs_s{swath}"]
        if f"incidence_angle_s{swath}" in data:
            swath_vars.append(f"incidence_angle_s{swath}")

        results = {
            name: np.full(lats_t.shape + data[name].shape[2:], np.nan, dtype=data[name].dtype)
            for name in swath_vars
        }

        n_scans_s = lats.shape[0]
        half_s = n_scans_s // 2
        halves = [
            (slice(0, half), slice(0, min(half_s + scan_margin, n_scans_s))),
            (slice(half, n_scans), slice(max(half_s - scan_margin, 0), n_scans_s)),
        ]

        for target_scans, source_scans in halves:
            target = SwathDefinition(
                lons=lons_t[target_scans], lats=lats_t[target_scans]
            )
            source = SwathDefinition(
                lons=lons[source_scans], lats=lats[source_scans]
            )
            valid_in, valid_out, inds, _ = kd_tree.get_neighbour_info(
                source, target, radius_of_influence=radius_of_influence, neighbours=1
            )
            for name in swath_vars:
                results[name][target_scans] = kd_tree.get_sample_from_neighbour_info(
                    "nn",
                    target.shape,
                    _mask_fill_values(data[name])[source_scans],
                    valid_in,
                    valid_out,
                    inds,
                    fill_value=np.nan,
                )

        for name in swath_vars:
            remapped[name] = (("scans", "pixels") + data[name].dims[2:], results[name])

    return xr.Dataset(remapped)


################################################################################
# GMI
################################################################################


def load_gmi_observations(data: xr.Dataset) -> xr.Dataset:
    """
    Read GMI L1C observations and upsample to ~5 km along-swath resolution.

    Since this input sensors uses the L1C-R product no remapping of the observations
    is required.

    Args:
        data: The xarray.Dataset containing the loaded observations.

    Return:
        An xarray.Dataset containing the brightness temperatures and incidence
        angles at ~5km along-swath resolution.
    """
    n_scans = data.scans.size
    scans_u = np.linspace(0, n_scans - 1, 3 * n_scans - 2)
    scan_time = data.scan_time.astype("uint64").interp(scans=scans_u, method="nearest")
    scan_time = scan_time.astype("datetime64[ns]")
    data = data.reset_coords(("scan_time",)).interp(scans=scans_u)
    data["scan_time"] = scan_time.astype("datetime64[ns]")

    shape = data["tbs_s1"].data.shape[:2]
    tbs = np.nan * np.zeros((15,) + shape, dtype="float32")
    eia = np.nan * np.zeros((15,) + shape, dtype="float32")

    for slot, (swath, chan) in SLOT_MAPS["gmi"].items():
        tbs[slot] = data[f"tbs_s{swath}"][..., chan]
        eia[slot] = data[f"incidence_angle_s{swath}"]

    data = {
        "latitude": (("scans", "pixels"), data.latitude_s1.data),
        "longitude": (("scans", "pixels"), data.longitude_s1.data),
        "scan_time": (("scans",  data.scan_time.data)),
        "tbs": (("channels", "scans", "pixels"), tbs),
        "eia": (("channels", "scans", "pixels"), eia),
    }
    return xr.Dataset(data)


gmi = InputSensor(
    "gmi",
    l1c_r_xcal2016c_gpm_gmi_v08a,
    load_gmi_observations
)


################################################################################
# SSMIS
################################################################################


def load_ssmis_observations(data: xr.Dataset) -> xr.Dataset:
    """
    Read SSMIS L1C observations and upsample to ~6 km along-swath resolution.

    Args:
        data: The xarray.Dataset containing the loaded observations.

    Return:
        An xarray.Dataset containing the brightness temperatures and incidence
        angles at ~5km along-swath resolution.
    """
    n_pixels = data.pixels_s1.size
    pixels_u = np.linspace(0, n_pixels - 1, 4 * n_pixels - 3)
    data = data.interp(pixels_s1=pixels_u)
    data = data.interp(pixels_s2=pixels_u)

    n_pixels = data.pixels_s3.size
    pixels_u = np.linspace(0, n_pixels - 1, 2 * n_pixels - 1)
    data = data.interp(pixels_s3=pixels_u)
    data = data.interp(pixels_s4=pixels_u)

    scan_time = data.scan_time
    data =  remap_swaths(data, target_swath=4)

    n_scans = data.scans.size
    scans_u = np.linspace(0, n_scans - 1, 2 * n_scans - 1)
    data = data.interp(scans=scans_u)
    scan_time = scan_time.astype("uint64").interp(scans=scans_u, method="nearest")
    scan_time = scan_time.astype("datetime64[ns]")

    shape = data["tbs_s1"].data.shape[:2]
    tbs = np.nan * np.zeros((15,) + shape, dtype="float32")
    eia = np.nan * np.zeros((15,) + shape, dtype="float32")

    for slot, (swath, chan) in SLOT_MAPS["ssmis"].items():
        tbs[slot] = data[f"tbs_s{swath}"][..., chan]
        eia[slot] = data[f"incidence_angle_s{swath}"]

    data = {
        "latitude": (("scans", "pixels"), data.latitude.data),
        "longitude": (("scans", "pixels"), data.longitude.data),
        "tbs": (("channels", "scans", "pixels"), tbs),
        "eia": (("channels", "scans", "pixels"), eia),
        "scan_time": (("scans", scan_time.data)),
    }
    return xr.Dataset(data)


f16_ssmis = InputSensor(
    "f16_ssmis",
    l1c_xcal2021v_f16_ssmis_v08a,
    load_ssmis_observations
)

f17_ssmis = InputSensor(
    "f17_ssmis",
    l1c_xcal2021v_f17_ssmis_v08a,
    load_ssmis_observations
)

f18_ssmis = InputSensor(
    "f18_ssmis",
    l1c_xcal2021v_f18_ssmis_v08a,
    load_ssmis_observations
)


################################################################################
# AMSR2
################################################################################


def load_amsr2_observations(data: xr.Dataset) -> xr.Dataset:
    """
    Read AMSR2 L1C observations, combines the 89 GHz A and B swaths and maps all
    channels to the resulting combined 89 GHz channel.

    Args:
        data: The xarray.Dataset containing the loaded observations.

    Return:
        An xarray.Dataset containing the brightness temperatures and incidence
        angles from all swaths mapped to the pixels of swath 8.
    """
    a_swath = data[["latitude_s5", "longitude_s5", "tbs_s5", "incidence_angle_s5"]]
    lons = a_swath.longitude_s5.data
    lats = a_swath.latitude_s5.data
    lons_c = 0.5 * (lons[1:] + lons[:-1])
    lats_c = 0.5 * (lats[1:] + lats[:-1])
    swath = SwathDefinition(lons_c, lats_c)

    b_swath = data[["latitude_s6", "longitude_s6", "tbs_s6", "incidence_angle_s6"]].rename(
        longitude_s6="longitude",
        latitude_s6="latitude"
    )
    b_swath = resample_data(b_swath, swath, radius_of_influence=10e3)

    scan_time = data.scan_time
    scans_u = np.linspace(0, data.scans.size, 2 * data.scans.size - 1)
    scan_time = scan_time.astype("uint64").interp(scans=scans_u, method="nearest")
    scan_time = scan_time.astype("datetime64[ns]")

    lons_h = np.zeros((lons.shape[0] * 2 - 1,) + lons.shape[1:])
    lons_h[::2] = lons
    lons_h[1::2] = lons_c
    lats_h = np.zeros_like(lons_h)
    lats_h[::2] = lats
    lats_h[1::2] = lats_c
    tbs_h = np.zeros(lons_h.shape + (2,))
    tbs_h[::2] = a_swath.tbs_s5.data
    tbs_h[1::2] = b_swath.tbs_s6.data
    eia_h = np.zeros(lons_h.shape)
    eia_h[::2] = a_swath.incidence_angle_s5.data
    eia_h[1::2] = b_swath.incidence_angle_s6.data

    data = data.drop_vars((
        "tbs_s5",
        "incidence_angle_s5",
        "latitude_s5",
        "longitude_s5",
        "tbs_s6",
        "incidence_angle_s6",
        "latitude_s6",
        "longitude_s6"
    ))
    data["longitude_s5"] = (("scans_ref", "pixels_ref"), lons_h)
    data["latitude_s5"] = (("scans_ref", "pixels_ref"), lats_h)
    data["tbs_s5"] = (("scans_ref", "pixels_ref", "channels_ref"), tbs_h)
    data["incidence_angle_s5"] = (("scans_ref", "pixels_ref"), eia_h)

    data_r =  remap_swaths(data, target_swath=5)

    shape = data_r["tbs_s1"].data.shape[:2]
    tbs = np.nan * np.zeros((15,) + shape, dtype="float32")
    eia = np.nan * np.zeros((15,) + shape, dtype="float32")

    for slot, (swath, chan) in SLOT_MAPS["amsr2"].items():
        tbs[slot] = data_r[f"tbs_s{swath}"][..., chan]
        eia[slot] = data_r[f"incidence_angle_s{swath}"]

    data = {
        "latitude": (("scans", "pixels"), data_r.latitude.data),
        "longitude": (("scans", "pixels"), data_r.longitude.data),
        "tbs": (("channels", "scans", "pixels"), tbs),
        "eia": (("channels", "scans", "pixels"), eia),
        "scan_time": (("scans",), scan_time.data)
    }

    return xr.Dataset(data)


amsr2 = InputSensor(
    "amsr2",
    l1c_xcal2016v_gcomw1_amsr2_v08a,
    load_amsr2_observations
)


def load_amsr2_noaa_observations(data: xr.Dataset) -> xr.Dataset:
    """
    Read NOAA GAASP AMSR2 L1C observations, combines the 89 GHz A and B swaths and maps all
    channels to the resulting combined 89 GHz channel.

    Args:
        data: The xarray.Dataset containing the loaded observations.

    Return:
        An xarray.Dataset containing the brightness temperatures and incidence
        angles from all swaths mapped to the pixels of swath 8.
    """
    a_swath = data[["latitude_s2", "longitude_s2", "tbs_s2"]]
    lons = a_swath.longitude_s2.data
    lats = a_swath.latitude_s2.data
    lons_c = 0.5 * (lons[1:] + lons[:-1])
    lats_c = 0.5 * (lats[1:] + lats[:-1])
    swath = SwathDefinition(lons_c, lats_c)

    b_swath = data[["latitude_s3", "longitude_s3", "tbs_s3"]].rename(
        longitude_s3="longitude",
        latitude_s3="latitude"
    )
    b_swath = resample_data(b_swath, swath, radius_of_influence=10e3)

    scan_time = data.scan_time
    scans_u = np.linspace(0, data.scans.size, 2 * data.scans.size - 1)
    scan_time = scan_time.astype("uint64").interp(scans=scans_u, method="nearest")
    scan_time = scan_time.astype("datetime64[ns]")

    lons_h = np.zeros((lons.shape[0] * 2 - 1,) + lons.shape[1:])
    lons_h[::2] = lons
    lons_h[1::2] = lons_c
    lats_h = np.zeros_like(lons_h)
    lats_h[::2] = lats
    lats_h[1::2] = lats_c
    tbs_h = np.zeros(lons_h.shape + (2,))
    tbs_h[::2] = a_swath.tbs_s2.data
    tbs_h[1::2] = b_swath.tbs_s3.data

    data = data.drop_vars((
        "tbs_s2",
        "latitude_s2",
        "longitude_s2",
        "tbs_s3",
        "latitude_s3",
        "longitude_s3"
    ))
    data["longitude_s2"] = (("scans_ref", "pixels_ref"), lons_h)
    data["latitude_s2"] = (("scans_ref", "pixels_ref"), lats_h)
    data["tbs_s2"] = (("scans_ref", "pixels_ref", "channels_ref"), tbs_h)

    data_r =  remap_swaths(data, target_swath=2)

    swath = SwathDefinition(lons=data_r.longitude.data, lats=data_r.latitude.data)
    data_eia = data[["longitude_s1", "latitude_s1", "incidence_angle"]].rename(
        latitude_s1="latitude",
        longitude_s1="longitude"
    )
    data_eia = resample_data(data_eia, swath, radius_of_influence=10e3)

    shape = data_r["tbs_s1"].data.shape[:2]
    tbs = np.nan * np.zeros((15,) + shape, dtype="float32")
    eia = np.nan * np.zeros((15,) + shape, dtype="float32")

    for slot, (swath, chan) in SLOT_MAPS["amsr2_noaa"].items():
        tbs[slot] = data_r[f"tbs_s{swath}"][..., chan]
    eia[:] = data_eia["incidence_angle"].data[:]

    data = {
        "latitude": (("scans", "pixels"), data_r.latitude.data),
        "longitude": (("scans", "pixels"), data_r.longitude.data),
        "tbs": (("channels", "scans", "pixels"), tbs),
        "eia": (("channels", "scans", "pixels"), eia),
        "scan_time": (("scans",), scan_time.data)
    }

    return xr.Dataset(data)


amsr2_noaa = InputSensor(
    "amsr2_noaa",
    l1b_gaasp_gw1_amsr2,
    load_amsr2_noaa_observations
)

################################################################################
# AMSR3
################################################################################


def load_amsr3_observations(data: xr.Dataset) -> xr.Dataset:
    """
    Read AMSR3 L1C observations, combines the 89 GHz A and B swaths and maps all
    channels to the resulting combined 89 GHz channel.

    Args:
        data: The xarray.Dataset containing the loaded observations.

    Return:
        An xarray.Dataset containing the brightness temperatures and incidence
        angles from all swaths mapped to the pixels of swath 8.
    """
    a_swath = data[["latitude_s6", "longitude_s6", "tbs_s6", "incidence_angle_s6"]]
    lons = a_swath.longitude_s6.data
    lats = a_swath.latitude_s6.data

    lons_c = 0.5 * (lons[1:] + lons[:-1])
    lats_c = 0.5 * (lats[1:] + lats[:-1])
    swath = SwathDefinition(lons_c, lats_c)

    scan_time = data.scan_time
    scans_u = np.linspace(0, data.scans.size, 2 * data.scans.size - 1)
    scan_time = scan_time.astype("uint64").interp(scans=scans_u, method="nearest")
    scan_time = scan_time.astype("datetime64[ns]")

    b_swath = data[["latitude_s7", "longitude_s7", "tbs_s7", "incidence_angle_s7"]].rename(
        longitude_s7="longitude",
        latitude_s7="latitude"
    )
    b_swath = resample_data(b_swath, swath, radius_of_influence=10e3)

    lons_h = np.zeros((lons.shape[0] * 2 - 1,) + lons.shape[1:])
    lons_h[::2] = lons
    lons_h[1::2] = lons_c
    lats_h = np.zeros_like(lons_h)
    lats_h[::2] = lats
    lats_h[1::2] = lats_c
    tbs_h = np.zeros(lons_h.shape + (2,))
    tbs_h[::2] = a_swath.tbs_s6.data
    tbs_h[1::2] = b_swath.tbs_s7.data
    eia_h = np.zeros(lons_h.shape)
    eia_h[::2] = a_swath.incidence_angle_s6.data
    eia_h[1::2] = b_swath.incidence_angle_s7.data

    data = data.drop_vars((
        "tbs_s6",
        "incidence_angle_s6",
        "latitude_s6",
        "longitude_s6",
        "tbs_s7",
        "incidence_angle_s7",
        "latitude_s7",
        "longitude_s7"
    ))
    data["longitude_s6"] = (("scans_ref", "pixels_ref"), lons_h)
    data["latitude_s6"] = (("scans_ref", "pixels_ref"), lats_h)
    data["tbs_s6"] = (("scans_ref", "pixels_ref", "channels_ref"), tbs_h)
    data["incidence_angle_s6"] = (("scans_ref", "pixels_ref"), eia_h)

    data_r =  remap_swaths(data, target_swath=6)

    shape = data_r["tbs_s1"].data.shape[:2]
    tbs = np.nan * np.zeros((15,) + shape, dtype="float32")
    eia = np.nan * np.zeros((15,) + shape, dtype="float32")

    for slot, (swath, chan) in SLOT_MAPS["amsr3"].items():
        tbs[slot] = data_r[f"tbs_s{swath}"][..., chan]
        eia[slot] = data_r[f"incidence_angle_s{swath}"]

    data = {
        "latitude": (("scans", "pixels"), data_r.latitude.data),
        "longitude": (("scans", "pixels"), data_r.longitude.data),
        "tbs": (("channels", "scans", "pixels"), tbs),
        "eia": (("channels", "scans", "pixels"), eia),
        "scan_time": (("scans",), scan_time.data)
    }

    return xr.Dataset(data)


amsr3 = InputSensor(
    "amsr3",
    l1c_xcal2026v_gosatgw_amsr3_parv821,
    load_amsr3_observations
)


def load_amsr3_noaa_observations(data: xr.Dataset) -> xr.Dataset:
    """
    Read AMSR3 L1C observations, combines the 89 GHz A and B swaths and maps all
    channels to the resulting combined 89 GHz channel.

    Args:
        data: The xarray.Dataset containing the loaded observations.

    Return:
        An xarray.Dataset containing the brightness temperatures and incidence
        angles from all swaths mapped to the pixels of swath 8.
    """
    a_swath = data[["latitude_s5", "longitude_s5", "tbs_s5", "incidence_angle_s5"]]
    lons = a_swath.longitude_s5.data
    lats = a_swath.latitude_s5.data

    lons_c = 0.5 * (lons[1:] + lons[:-1])
    lats_c = 0.5 * (lats[1:] + lats[:-1])
    swath = SwathDefinition(lons_c, lats_c)

    scan_time = data.scan_time
    scans_u = np.linspace(0, data.scans.size, 2 * data.scans.size - 1)
    scan_time = scan_time.astype("uint64").interp(scans=scans_u, method="nearest")
    scan_time = scan_time.astype("datetime64[ns]")

    b_swath = data[["latitude_s6", "longitude_s6", "tbs_s6", "incidence_angle_s6"]].rename(
        longitude_s6="longitude",
        latitude_s6="latitude"
    )
    b_swath = resample_data(b_swath, swath, radius_of_influence=10e3)

    lons_h = np.zeros((lons.shape[0] * 2 - 1,) + lons.shape[1:])
    lons_h[::2] = lons
    lons_h[1::2] = lons_c
    lats_h = np.zeros_like(lons_h)
    lats_h[::2] = lats
    lats_h[1::2] = lats_c
    tbs_h = np.zeros(lons_h.shape + (2,))
    tbs_h[::2] = a_swath.tbs_s5.data
    tbs_h[1::2] = b_swath.tbs_s6.data
    eia_h = np.zeros(lons_h.shape)
    eia_h[::2] = a_swath.incidence_angle_s5.data
    eia_h[1::2] = b_swath.incidence_angle_s6.data

    data = data.drop_vars((
        "tbs_s5",
        "incidence_angle_s5",
        "latitude_s5",
        "longitude_s5",
        "tbs_s6",
        "incidence_angle_s6",
        "latitude_s6",
        "longitude_s6"
    ))
    data["longitude_s5"] = (("scans_ref", "pixels_ref"), lons_h)
    data["latitude_s5"] = (("scans_ref", "pixels_ref"), lats_h)
    data["tbs_s5"] = (("scans_ref", "pixels_ref", "channels_ref"), tbs_h)
    data["incidence_angle_s5"] = (("scans_ref", "pixels_ref"), eia_h)

    data_r =  remap_swaths(data, target_swath=5)

    shape = data_r["tbs_s1"].data.shape[:2]
    tbs = np.nan * np.zeros((15,) + shape, dtype="float32")
    eia = np.nan * np.zeros((15,) + shape, dtype="float32")

    for slot, (swath, chan) in SLOT_MAPS["amsr3_noaa"].items():
        tbs[slot] = data_r[f"tbs_s{swath}"][..., chan]
        eia[slot] = data_r[f"incidence_angle_s{swath}"]

    data = {
        "latitude": (("scans", "pixels"), data_r.latitude.data),
        "longitude": (("scans", "pixels"), data_r.longitude.data),
        "tbs": (("channels", "scans", "pixels"), tbs),
        "eia": (("channels", "scans", "pixels"), eia),
        "scan_time": (("scans",), scan_time.data)
    }

    return xr.Dataset(data)


amsr3_noaa = InputSensor(
    "amsr3_noaa",
    l1b_gaasp_ggw_amsr3,
    load_amsr3_noaa_observations
)

################################################################################
# AMSR3
################################################################################


def load_mwi_observations(data: xr.Dataset) -> xr.Dataset:
    """
    Read MWI L1C observations and upsample to ~6 km along-swath resolution.

    Args:
        data: The xarray.Dataset containing the loaded observations.

    Return:
        An xarray.Dataset containing the brightness temperatures and incidence
        angles at ~5km along-swath resolution.
    """
    n_pixels = data.pixels_s1.size
    scan_time = data.scan_time
    data =  remap_swaths(data, target_swath=1)

    n_scans = data.scans.size
    scans_u = np.linspace(0, n_scans - 1, 3 * n_scans - 2)
    data = data.interp(scans=scans_u)
    scan_time = scan_time.astype("uint64").interp(scans=scans_u, method="nearest")
    scan_time = scan_time.astype("datetime64[ns]")

    shape = data["tbs_s1"].data.shape[:2]
    tbs = np.nan * np.zeros((15,) + shape, dtype="float32")
    eia = np.nan * np.zeros((15,) + shape, dtype="float32")

    for slot, (swath, chan) in SLOT_MAPS["mwi"].items():
        tbs[slot] = data[f"tbs_s{swath}"][..., chan]
        eia[slot] = data[f"incidence_angle_s{swath}"]

    data = {
        "latitude": (("scans", "pixels"), data.latitude.data),
        "longitude": (("scans", "pixels"), data.longitude.data),
        "tbs": (("channels", "scans", "pixels"), tbs),
        "eia": (("channels", "scans", "pixels"), eia),
        "scan_time": (("scans", scan_time.data)),
    }
    return xr.Dataset(data)


mwi = InputSensor(
    "mwi",
    l1c_xcal2026v_wsfm1_mwi_v08a,
    load_mwi_observations
)
