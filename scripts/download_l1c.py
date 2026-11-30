"""
Script to download GPM L1C files of one of the input sensors defined in
'gprof_nn_hr.input_sensors' using pansat.

Available files of the sensor's pansat product are looked up day by day using
'find_files' and subsequently downloaded using the records' 'get' method
using one or multiple threads. Files that fail to download are written to a
text file in the destination folder so that they can be retried later.

The time range is half-open, i.e., it includes the start time but not the end
time. Dates without a time component are interpreted as midnight, so
'2025-01-01 2025-02-01' downloads all of January 2025.

Usage:
    python download_l1c.py gmi 2025-01-01 2025-02-01 --n_threads 4
"""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta
import logging
from pathlib import Path
import time

from pansat.download import accounts
from pansat.time import TimeRange
from tqdm import tqdm

from gprof_nn_hr.input_sensors import _ALL_SENSORS, get_input_sensor

LOGGER = logging.getLogger(__file__)


######################################################################
# Arguments
######################################################################

parser = argparse.ArgumentParser(
    description="Download GPM L1C files of an input sensor using pansat."
)
parser.add_argument(
    "sensor",
    metavar="sensor",
    type=str,
    choices=list(_ALL_SENSORS),
    help=f"The name of the input sensor. One of {list(_ALL_SENSORS)}.",
)
parser.add_argument(
    "start",
    metavar="start",
    type=datetime.fromisoformat,
    help="The start of the time range in ISO format (e.g. 2025-01-01).",
)
parser.add_argument(
    "end",
    metavar="end",
    type=datetime.fromisoformat,
    help="The (exclusive) end of the time range in ISO format.",
)
parser.add_argument(
    "--destination",
    metavar="path",
    type=str,
    default="l1c_data",
    help=(
        "The root folder in which to store the data. Files are stored in "
        "'<destination>/<sensor>'."
    ),
)
parser.add_argument(
    "--n_threads",
    metavar="n",
    type=int,
    default=1,
    help="Number of threads to use for download.",
)
parser.add_argument(
    "--n_retries",
    metavar="n",
    type=int,
    default=3,
    help="Number of times to retry a failed file search or download.",
)

args = parser.parse_args()
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
)

if args.end <= args.start:
    parser.error("The end of the time range must be after its start.")

sensor = get_input_sensor(args.sensor)
product = sensor.pansat_product

destination = Path(args.destination) / sensor.name
destination.mkdir(exist_ok=True, parents=True)


######################################################################
# Find files
######################################################################


def find_files_in_range(product, time_range, n_retries):
    """
    Find available files of a product in a time range, retrying on failure.
    """
    for attempt in range(n_retries + 1):
        try:
            return product.find_files(time_range)
        except Exception:
            if attempt == n_retries:
                raise
            LOGGER.warning(
                "Finding files of product %s for %s failed. Retrying %s more "
                "time(s).",
                product.name,
                time_range,
                n_retries - attempt,
            )
            time.sleep(2**attempt)


def find_files(product, start, end, n_retries):
    """
    Find available files of a product for every day in a time range.

    Return:
        A tuple ``(recs, failed_days)`` containing the file records of all
        unique files sorted by start time and the time ranges for which the
        file search failed.
    """
    recs = {}
    failed = []
    day_start = start
    while day_start < end:
        day_end = min(
            datetime.combine(day_start.date(), datetime.min.time())
            + timedelta(days=1),
            end,
        )
        time_range = TimeRange(day_start, day_end)
        try:
            day_recs = find_files_in_range(product, time_range, n_retries)
        except Exception:
            LOGGER.exception(
                "Finding files of product %s for %s failed.",
                product.name,
                time_range,
            )
            failed.append(time_range)
        else:
            LOGGER.info(
                "Found %s files of product %s for %s.",
                len(day_recs),
                product.name,
                day_start.date(),
            )
            # Granules that cross midnight are found for both days.
            for rec in day_recs:
                recs.setdefault(rec.filename, rec)
        day_start = day_end
    return sorted(recs.values()), failed


######################################################################
# Download files
######################################################################


def download_file(rec, destination, n_retries):
    """
    Get a file, i.e., download it unless it is already available locally,
    and remove partially downloaded files on failure.
    """
    path = destination / rec.filename
    if path.exists():
        LOGGER.debug("Skipping existing file %s.", path)
        return path

    for attempt in range(n_retries + 1):
        try:
            return rec.get(destination=destination).local_path
        except Exception:
            path.unlink(missing_ok=True)
            if attempt == n_retries:
                raise
            LOGGER.warning(
                "Downloading %s failed. Retrying %s more time(s).",
                rec.filename,
                n_retries - attempt,
            )
            time.sleep(2**attempt)


# Unlocking the pansat identities once before starting the download threads
# ensures that the user is prompted for the password only once and that a
# wrong password is detected before the file search.
accounts.authenticate()

recs, failed_ranges = find_files(product, args.start, args.end, args.n_retries)
LOGGER.info(
    "Downloading %s files of product %s to %s.",
    len(recs),
    product.name,
    destination,
)

failed_files = []
with ThreadPoolExecutor(max_workers=args.n_threads) as pool:
    tasks = {
        pool.submit(download_file, rec, destination, args.n_retries): rec
        for rec in recs
    }
    for task in tqdm(as_completed(tasks), total=len(tasks), unit="file"):
        rec = tasks[task]
        try:
            task.result()
        except Exception:
            LOGGER.exception("Downloading %s failed.", rec.filename)
            failed_files.append(rec)

if failed_files:
    fmt = "%Y%m%d%H%M%S"
    failed_path = destination / (
        f"failed_{sensor.name}_{args.start.strftime(fmt)}_"
        f"{args.end.strftime(fmt)}.txt"
    )
    with open(failed_path, "w") as output:
        for rec in failed_files:
            output.write(f"{rec.remote_path}\n")
    LOGGER.warning(
        "Downloading %s files failed. Their URLs were written to %s.",
        len(failed_files),
        failed_path,
    )

for time_range in failed_ranges:
    LOGGER.warning("Finding files for %s failed.", time_range)

if not failed_files and not failed_ranges:
    LOGGER.info("All files downloaded successfully.")
