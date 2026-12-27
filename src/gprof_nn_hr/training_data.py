"""
gprof_nn_hr.training_data
=========================

Functionality to extract and load training data for the GPROF-NN HR retrieval.
"""
from calendar import monthrange
from datetime import datetime
import logging
from pathlib import Path

import click
import numpy as np
from pansat.granule import merge_granules
from pansat.products import Product
from pansat.time import TimeRange
import pansat.environment as penv
from pansat.catalog.index import find_matches
from tqdm import tqdm
import xarray as xr

from . import input_sensors, reference_sensors, merged_ir
from gprof_nn_hr.utils import extract_scenes


LOGGER = logging.getLogger(__name__)


def extract_collocations_combined(
        input_product: Product,
        year: int,
        month: int,
        day: int
):
    pass


def extract_training_data(
        input_sensor: input_sensors.InputSensor,
        reference_sensor: reference_sensors.ReferenceSensor,
        start_time: np.datetime64,
        end_time: np.datetime64,
        output_path: Path
):
    """
    Extract training data during given time period.

    Args:
        input_sensor: A sensor object representing the input sensor.
        reference_sensor: A sensor object representing the reference sensor.
        start_time: The start time of the time interval for which to extract collocations.
        end_time: The end time of the time interval for which to extract collocations.
        output_path: The location to which to write the extracted training scenes.
    """
    output_path = Path(output_path)

    time_range = TimeRange(start_time, end_time)
    input_index = penv.get_index(input_sensor.pansat_product)
    input_index = input_index.subset(time_range=time_range)
    LOGGER.info("Found %s input granules.", len(input_index))
    reference_index = penv.get_index(reference_sensor.pansat_product)
    reference_index = reference_index.subset(time_range=time_range)
    LOGGER.info("Found %s reference granules.", len(reference_index))

    matches = find_matches(
        input_index,
        reference_index,
        time_diff=np.timedelta64(15, "m")
    )
    for mtch in matches:
        try:
            input_granule, ref_granules = mtch
            input_data = input_granule.open()
            input_obs = input_sensor.load_observations(input_data)
            ref_granule = merge_granules(list(ref_granules))[0]
            collocation = reference_sensor.load_targets(ref_granule, input_obs)
        except Exception as exc:
            LOGGER.exception(
                "Encounterred an error when processing match %s",
                mtch
            )
            continue

        try:
            collocation = merged_ir.add_merged_ir(collocation)
        except Exception as exc:
            LOGGER.exception(
                "Encounterred an error when adding IR observations to match %s.",
                mtch
            )
            continue

        scenes = extract_scenes(
            collocation,
            n_scans=128,
            n_pixels=128,
            min_valid=10,
            overlapping=True,
            offset=32
        )
        LOGGER.info(
            "Extracted %s training scenes from %s.",
            len(scenes),
            input_granule
        )

        date = input_granule.time_range.start
        date_str = date.strftime("%Y%m%d%H%M%S")
        fname = f"{input_sensor.name}_{reference_sensor.name}_{date_str}"

        for ind, scene in enumerate(scenes):
            for var in scene:
                scene[var].encoding = {"zlib": True}

            output_fname = fname + f"_{ind:03}.nc"
            scene.to_netcdf(output_path / output_fname)


@click.argument("input_sensor", type=str)
@click.argument("reference_sensor", type=str)
@click.argument("year", type=int)
@click.argument("month", type=int)
def cli(
        input_sensor: str,
        reference_sensor: str,
        year: int,
        month: int,
) -> None:
    """
    \b
    Extract GPROF-NN HR training data for a given GPM INPUT_SENSOR and
    REFERENCE_SENSOR.
    """

    input_sensor = input_sensors.get_input_sensor(input_sensor)
    reference_sensor = reference_sensors.get_reference_sensor(reference_sensor)

    output_dir = Path(f"{input_sensor.name}_{reference_sensor.name}")
    output_dir.mkdir(exist_ok=True)

    _, n_days = monthrange(year, month)
    for day in tqdm(range(1, n_days)):
        start_time = np.datetime64(datetime(year, month, day))
        end_time = start_time + np.timedelta64(1, "D")
        extract_training_data(
            input_sensor,
            reference_sensor,
            start_time,
            end_time,
            output_dir,
        )
