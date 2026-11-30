"""
gprof_nn_hr.cli
===============

Defines the command line interface for the GRPOF-NN HR retrieval framework.
"""
from importlib.metadata import version, import_module
import logging

import click
from rich.logging import RichHandler


from . import training_data


FORMAT = "%(message)s"
logging.basicConfig(
    level="INFO",
    format=FORMAT,
    datefmt="[%X]",
    handlers=[RichHandler()],
    force=True
)


LOGGER = logging.getLogger(__name__)


@click.group()
@click.version_option(version("gprof_nn_hr"))
def gprof_nn_hr():
    """
    The command line interface for the GPROF-NN HR preciptiation retrieval framework.
    """
    pass


gprof_nn_hr.command(
    name="extract_training_data",
    help="Extract training data for the GPROF-NN HR retrieval"
)(training_data.cli)
