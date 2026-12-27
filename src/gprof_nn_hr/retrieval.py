"""
==================
gprof_nn_hr.retrieval
==================

Inference functionality for the GPROF-NN HR retrieval.
"""
from functools import cache
from importlib.metadata import version
import logging
from pathlib import Path
import sys
from typing import Dict, List, Optional, Union, Tuple

import click
import numpy as np
from pytorch_retrieve import load_model
from pytorch_retrieve.inference import InferenceConfig
from pytorch_retrieve.architectures import MLP, EncoderDecoder, RetrievalModel
from pytorch_retrieve.inference import InferenceRunner, SequentialInferenceRunner
import toml
import torch
from torch import nn
import xarray as xr

from gprof_nn_hr.input_sensors import (
    InputSensor,
    get_all_sensors
)


LOGGER = logging.getLogger(__name__)


def load_inference_config(
        model: RetrievalModel,
        device: "str",
) -> InferenceConfig:
    """
    Load inference config for GPROF-IR model.

    Args:
        model:
    """
    config_path = Path(__file__).parent / "config_files" / "inference_config.toml"
    inference_config = toml.loads(open(config_path).read())
    inference_config = InferenceConfig.parse(
        model.output_config,
        inference_config
    )
    if device == "cpu":
        inference_config.batch_size = 1
    return inference_config


class GPROFNNHRInputLoader:
    """
    Input loader for GPROF-NN HR retrievals.

    This class loads input data from one or several input files for running the
    GPROF-NN HR retrieval.
    """
    def __init__(
            self,
            path: Path,
            sensors: Optional[InputSensor] = None,
    ):
        """
        Args:
            path: A path object pointing to an input file or folder containing the
                input data.
            sensors: A list of sensor objects defining the sensors from which input
                data should be loaded.
        """
        path = Path(path)

        if sensors is not None:
            if isinstance(sensors, (list, tuple)):
                self.sensors = sensors
            else:
                self.sensors = [sensor]
        else:
            self.sensors = list(get_all_sensors().values())

        if not path.is_dir():
            input_files = [path]
        else:
            input_files = []
            sensors = []
            files = path.glob("**/*")
            for path in files:
                for sensor in self.sensors:
                    if sensor.pansat_product.matches(path):
                        input_files.append(path)
                        sensors.append(sensor)
                        continue
            sensor_names = list(set([sensor.name for sensor in sensors]))
            sensors = [get_sensor(sensor_name) for sensor_name in sensor_names]
            self.sensors = sensors

        self.input_files = input_files


    def __len__(self):
        return len(self.input_files)


    def __getitem__(self, index: int):

        path = self.input_files[index]
        sensor = None
        for snsr in self.sensors:
            if snsr.pansat_product.matches(path):
                sensor = snsr
                break

        input_data = sensor.load_observations_from_file(path)

        tbs = torch.tensor(input_data.tbs.data.astype("float32"))
        tbs_ir = torch.nan * torch.zeros_like(tbs[:1])
        tbs = torch.cat([tbs, tbs_ir])

        inpt = {
            "tbs": tbs[None]
        }
        aux = {
            "latitude": input_data.latitude.data,
            "longitude": input_data.longitude.data,
        }
        return inpt, aux, "results.nc"


    def finalize_results(
            self,
            results: Dict[str, torch.Tensor],
            aux: Dict[str, np.ndarray],
            filename: str,
            output_path: Path,
    ) -> Tuple[xr.Dataset, str]:
        """
        Combines retrieval results with auxiliary data into orbit-based retrieval
        result files. This method does is called as part of the inference method
        provided by pytorch_retrieve.

        Args:
            results: A dictionary mapping retrieval output names to tensor containing
                corresponding results.
            aux: A dictionary containing auxiliary data passed along from the
                retrieval input.
            filename: The filename of the input file.

        Return:
            A tuple ``(results, filename)`` containing the retrieval results as
            xarray.Dataset in ``results`` and the filename to use to store the
            results in ``filename``.
        """
        lons = aux["longitude"]
        lats = aux["latitude"]
        shape = lons.shape

        output = xr.Dataset()
        output["longitude"] = (("scans", "pixels"), lons)
        output["latitude"] = (("scans", "pixels"), lats)

        for var, tensor in results.items():

            # Discard dummy dimensions.
            tensor = tensor.cpu().float().squeeze()

            output[var] = (("scans", "pixels"), tensor)
            output[var].encoding = {"dtype": "float32", "zlib": True}

        if output_path is not None:
            output.to_netcdf(output_path / filename)

        return output


def run_retrieval(
        model: nn.Module,
        input_path: Path,
        output_path: Optional[Path] = None,
        device: str = "cpu",
        dtype: str = "float32",
        n_input_loaders: int = 1,
        retrieval_model: Optional[str] = None,
        batch_size: Optional[int] = None,
        no_profiles: bool = False
) -> Union[List[xr.Dataset], List[Path]]:
    """
    Run GPROF-NN HR retrieval.

    Args:
        input_path: A path object pointing to a single input file or a directory tree
            containing multiple input files.
        output_path: If given, output files will written to the given directory.
        device: A string identifying the torch device to run the retrieval on.
        dtype: A string identifying the floating point type to use to run the
            retrieval.
        output_format: The output format to use for the output files. Should be one
            of ['NETCDF', 'BINARY']
        n_input_loaders: The number of processes to use to load the input data.
        retrieval_model: Optional path to an existing retrieval model. If not given
            the default retrieval for each sensor is used.
        no_profiles: Set to 'True' to disable calculation of profiles.

    Return:
        If no 'output_path' is given, will return a list of xarray.Datasets containing
        the retrieval results for all files found in the 'input_path'. If 'output_path'
        is given, will return a list of path objects pointing to the files containing
        the results for each input file found in 'input_path'.
    """
    input_loader = GPROFNNHRInputLoader(
        input_path,
    )

    inference_config = load_inference_config(model, device=device)

    if batch_size is not None:
        model.inference_config.batch_size = batch_size

    if output_path is not None:
        output_path = Path(output_path)

    device = torch.device(device)
    dtype = getattr(torch, dtype)

    if n_input_loaders > 1:
        runner = InferenceRunner(
            model,
            input_loader,
            inference_config,
            n_input_loaders=n_input_loaders,
        )
    else:
        runner = SequentialInferenceRunner(
            model,
            input_loader,
            inference_config,
            progress=True
        )
    return runner.run(output_path=output_path, device=device, dtype=dtype)


#@click.argument("input_path", type=str)
#@click.option(
#    "--output_path",
#    type=str,
#    metavar="PATH",
#    default=None,
#    help=(
#        "A directory to which write the retrieval results to."
#    )
#)
#@click.option(
#    "--device",
#    type=str,
#    default="cpu",
#    help=(
#        "The torch device on which to perform inference, i.e., 'cpu', 'cuda', etc."
#    )
#)
#@click.option(
#    "--dtype",
#    type=str,
#    default="float32",
#    help=(
#        "The floating point type to use for inference."
#    )
#)
#@click.option(
#    "--ancillary_config",
#    type=str,
#    default="CLI",
#    help=(
#        "The ancillary data configuration to use for inference."
#    )
#)
#@click.option(
#    "--output_format",
#    type=str,
#    default="netcdf",
#    help=(
#        "The format to use to store the retrieval results. Shoule be 'netcdf' for NetCDF4 format"
#        " (default) or 'binary' for GPROF binary format."
#    )
#)
#@click.option(
#    "--n_input_loaders",
#    type=int,
#    default=1,
#    help=(
#        "The number of processes to use to load the input data."
#    )
#)
#@click.option(
#    "--retrieval_model",
#    type=str,
#    help="Path pointing to a model file to use for the retrieval."
#)
#@click.option(
#    "--no_profiles",
#    is_flag=True
#)
#@click.option(
#    "--log_file",
#    type=str,
#    help="Log retrieval progress to the given file."
#)
#@click.option(
#    "--no_bias_correction",
#    is_flag=True
#)
#def cli(
#        input_path: Path,
#        output_path: Optional[Path] = None,
#        device: str = "cpu",
#        dtype: str = "float32",
#        ancillary_config: str = "CLI",
#        output_format: str = "NETCDF",
#        n_input_loaders: int = 1,
#        retrieval_model: Optional[str] = None,
#        no_profiles: bool = False,
#        log_file: Optional[str] = None,
#        no_bias_correction: bool = False,
#) -> None:
#    """
#    Run the GPROF-NN retrieval on a single input file or a folder of input files located at INPUT_PATH and write the results to the current working directory.
#
#    Exit codes: 0 = Retrieval ran successfully; 1 = General processing error; 2 = Insufficient scans in file.
#    """
#    if log_file is not None:
#        enable_file_logging(log_file)
#
#    if retrieval_model is None:
#        input_loader = GPROFNNInputLoader(
#            input_path,
#            config="3d",
#            ancillary_config=ancillary_config,
#            output_format=output_format,
#            bias_correction=not no_bias_correction,
#        )
#        sensor = input_loader.infer_sensor()
#        model = get_model(sensor)
#    else:
#        try:
#            LOGGER.debug("Loading retrieval model %s.", retrieval_model)
#            model = load_model(retrieval_model).eval()
#        except Exception:
#            LOGGER.exception(
#                "Encountered the following error when trying to load the model from "
#                " file '%s'.",
#                model
#            )
#            return 1
#
#        if isinstance(model, MLP):
#            config = "1d"
#        elif isinstance(model, EncoderDecoder):
#            config = "3d"
#        else:
#            LOGGER.error(
#                "Encountered unsupported model type '%s'.",
#                type(model)
#            )
#            return 1
#
#        input_loader = GPROFNNInputLoader(
#            input_path,
#            config=config,
#            ancillary_config=ancillary_config,
#            output_format=output_format,
#            bias_correction=not no_bias_correction,
#        )
#
#    if no_profiles:
#        profiles = [
#            "snow_water_content",
#            "rain_water_content",
#            "cloud_water_content",
#            "latent_heat"
#        ]
#        iconf = model.inference_config
#        retrieval_output = {
#            name: outputs for name, outputs in iconf.retrieval_output.items()
#            if not name in profiles
#        }
#        model.inference_config.retrieval_output = retrieval_output
#        for prof in profiles:
#            heads = getattr(model, "heads", getattr(model, "outputs", None))
#            if prof in heads:
#                heads.pop(prof)
#
#    inference_config = model.inference_config
#
#    if output_path is None:
#        output_path = Path(".")
#    else:
#        output_path = Path(output_path)
#
#    device = torch.device(device)
#    dtype = getattr(torch, dtype)
#
#    robust = 1 < len(input_loader)
#    input_loader.robust = robust
#    if n_input_loaders > 1:
#        runner = InferenceRunner(
#            model,
#            input_loader,
#            inference_config,
#            n_input_loaders=n_input_loaders,
#        )
#    else:
#        runner = SequentialInferenceRunner(
#            model,
#            input_loader,
#            inference_config,
#            progress=True,
#            robust=robust
#        )
#
#    try:
#        runner.run(output_path=output_path, device=device, dtype=dtype)
#    except InsufficientScansError:
#        sys.exit(2)
#    except Exception as exc:
#        LOGGER.exception(exc)
#        sys.exit(1)
#    sys.exit(0)
