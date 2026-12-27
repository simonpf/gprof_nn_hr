"""
gprof_nn_hr.datasets
====================

PyTorch datasets for loading GPROF-NN HR training data.

The training data is organized into one folder per subset, i.e., per combination of
input sensor and reference data, for example 'gmi_gpm_dpr' or 'f16_ssmis_gpm_dpr'.
Each folder contains one NetCDF file per 128 x 128 training scene, as written by
'gprof_nn_hr.training_data.extract_training_data'.
"""
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

import cartopy.crs as ccrs
from matplotlib.gridspec import GridSpec
import matplotlib.pyplot as plt

import numpy as np
import torch
from torch.utils.data import Dataset, get_worker_info
import xarray as xr


#: Default input variables.
INPUTS = ("tbs", "eia")

#: Default target variables.
SURFACE_TARGETS = (
    "surface_rain",
    "surface_snow",
)

PROFILE_TARGETS = (
    "ice_water_content",
    "rain_water_content",
    "snow_water_content",
    "liquid_water_content",
    "latent_heating",
)


class GPROFNNHRDataset(Dataset):
    """
    Dataset of GPROF-NN HR training scenes balanced across subsets.

    Every subset contributes the same number of samples per epoch: the number of
    scenes in the smallest subset. The length of the dataset is therefore the size
    of the smallest subset times the number of subsets. Samples are interleaved by
    subset, so that sample 'i' belongs to subset 'i % n_subsets'.

    Scenes of larger subsets are randomly subsampled: the files of each subset are
    split into as many contiguous groups as the smallest subset has scenes, and
    every access to sample slot 'j' of a subset loads a randomly chosen file from
    group 'j'. An epoch therefore never contains a scene twice, a new subsample is
    drawn in every epoch, and every scene is used over the course of training. This
    needs no coordination between DataLoader workers and works with any
    'num_workers' and 'persistent_workers' setting. Since group sizes differ by at
    most one, scenes in smaller groups are drawn slightly more often.

    The random choices are made with the numpy random generator in the 'rng'
    attribute. Pass the 'worker_init_fn' method to the DataLoader so that each
    worker gets its own generator:

        dataset = GPROFNNHRDataset("training_data")
        loader = DataLoader(
            dataset, batch_size=8, shuffle=True, num_workers=4,
            worker_init_fn=dataset.worker_init_fn,
        )

    Without worker processes (num_workers=0), 'rng' is the generator created from
    'seed' at initialization.
    """

    def __init__(
            self,
            path: Union[str, Path],
            validation: bool = False,
            seed: Optional[int] = None,
    ):
        """
        Args:
            path: The folder containing one sub-folder per subset.
            validation: Set to 'True' to make sampling deterministic.
            targets: Names of the target variables to load.
            seed: Seed of the random generator used in the main process, i.e.,
                with num_workers=0. If None, it is seeded from fresh entropy.
        """
        super().__init__()
        self.path = Path(path)
        subsets = sorted(
            folder.name for folder in self.path.iterdir()
            if folder.is_dir() and any(folder.glob("*.nc"))
        )
        if len(subsets) == 0:
            raise ValueError(f"Found no training data subsets in '{self.path}'.")
        self.subsets = subsets

        self.files = {}
        for subset in self.subsets:
            files = sorted((self.path / subset).glob("*.nc"))
            if len(files) == 0:
                raise ValueError(f"Subset '{subset}' in '{self.path}' contains no files.")
            self.files[subset] = files
        self.samples_per_subset = min(len(files) for files in self.files.values())

        self.rng = np.random.default_rng(seed)
        # Boundaries of the groups of files from which each sample slot is drawn.
        self.group_bounds = {
            subset: np.linspace(0, len(files), self.samples_per_subset + 1).round().astype(int)
            for subset, files in self.files.items()
        }

    def worker_init_fn(self, worker_id: int) -> None:
        """
        Initialize the random generator of a DataLoader worker.

        Seeds 'rng' with the worker's seed, so that every worker uses a different
        random stream. PyTorch derives the worker seeds from its global random state,
        so runs seeded with 'torch.manual_seed' are reproducible.

        Args:
            worker_id: The ID of the worker.
        """
        info = get_worker_info()
        if info is None:
            return
        # The dataset in the worker process may be a copy of 'self'.
        dataset = info.dataset
        dataset.rng = np.random.default_rng(info.seed)

    def __len__(self) -> int:
        return self.samples_per_subset * len(self.subsets)

    def get_file(self, index: int) -> Path:
        """
        Randomly choose the file to load for a given sample.

        Args:
            index: The index of the sample.

        Return:
            The path of a NetCDF file randomly chosen from the group of files of the
            sample's slot. Repeated calls may return different files.
        """
        if not 0 <= index < len(self):
            raise IndexError(f"Index {index} out of range for dataset of length {len(self)}.")
        subset = self.subsets[index % len(self.subsets)]
        slot = index // len(self.subsets)
        bounds = self.group_bounds[subset]
        file_index = self.rng.integers(bounds[slot], bounds[slot + 1])
        return self.files[subset][file_index]

    def __getitem__(
            self,
            index: int
    ) -> Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor]]:
        """
        Load a training sample.

        Args:
            index: The index of the sample.

        Return:
            A tuple (inputs, targets) of dicts mapping variable names to float32
            tensors. Invalid values, such as channels the input sensor does not
            observe or pixels outside the reference swath, are NaN.
        """
        path = self.get_file(index)
        with xr.open_dataset(path) as data:
            inputs = {
                name: torch.as_tensor(data[name].data.astype(np.float32))
                for name in ["tbs"]
            }
            targets = {
                name: torch.as_tensor(data[name].data.astype(np.float32))
                for name in ["surface_precip"]
            }
        return inputs, targets

    def calculate_statistics(
            self,
            tb_bins: Optional[np.ndarray] = None,
            precip_bins: Optional[np.ndarray] = None,
            progress: bool = True,
    ) -> Dict[str, xr.Dataset]:
        """
        Calculate input and target distributions and scene locations of all subsets.

        Iterates over all files of every subset, not only the subsample used in an
        epoch, and accumulates histograms of the brightness temperatures of each of
        the 15 channels and of 'surface_precip' and 'surface_snow'. NaN values are
        not counted. Values outside the bins are counted in the 'n_valid' variables
        but not in the histograms. Files without 'surface_snow' count as missing.

        Args:
            tb_bins: Bin edges for the brightness temperatures in K. Defaults to
                1-K bins from 50 to 350 K.
            precip_bins: Bin edges for the precipitation rates in mm/h. Defaults to
                64 logarithmic bins from 1e-3 to 1e3 mm/h with the lowest edge set
                to 0, so that the first bin counts zero precipitation.
            progress: Whether to show a progress bar.

        Return:
            A dict mapping subset names to xarray.Datasets containing:
                - tbs_counts (channels, tbs): The Tb histogram of each channel.
                - tbs_n_valid (channels): The number of non-NaN Tbs of each channel.
                - surface_precip_counts, surface_snow_counts (precip): The
                  precipitation histograms.
                - surface_precip_n_valid, surface_snow_n_valid: The number of
                  non-NaN precipitation values.
                - tbs_bin_edges, precip_bin_edges: The bin edges. The 'tbs' and
                  'precip' coordinates hold the bin centers.
                - filename, time, latitude_min, latitude_max, longitude_min,
                  longitude_max, latitude_center, longitude_center (files): The
                  file name, the scan time and the bounding box of each scene and
                  the coordinates of its central pixel. The bounding box only
                  includes pixels with at least one valid Tb, since pixels without
                  observations may have invalid geolocation. For scenes crossing the
                  antimeridian, longitude_min is larger than longitude_max.
        """
        from tqdm import tqdm

        if tb_bins is None:
            tb_bins = np.arange(50.0, 350.5, 1.0)
        if precip_bins is None:
            precip_bins = np.logspace(-3, 3, 65)
            precip_bins[0] = 0.0
        tb_bins = np.asarray(tb_bins, dtype=np.float64)
        precip_bins = np.asarray(precip_bins, dtype=np.float64)
        targets = ("surface_precip", "surface_snow")

        stats = {}
        for subset in self.subsets:
            files = self.files[subset]
            n_channels = None
            tbs_counts = None
            tbs_n_valid = None
            target_counts = {name: np.zeros(precip_bins.size - 1, np.int64) for name in targets}
            target_n_valid = {name: 0 for name in targets}
            locations = {
                name: np.full(len(files), np.nan) for name in (
                    "latitude_min", "latitude_max", "longitude_min", "longitude_max",
                    "latitude_center", "longitude_center",
                )
            }
            times = np.full(len(files), np.datetime64("NaT"), dtype="datetime64[ns]")

            for file_ind, path in enumerate(tqdm(files, desc=subset, disable=not progress)):
                with xr.open_dataset(path) as data:
                    tbs = data["tbs"].data
                    if tbs_counts is None:
                        n_channels = tbs.shape[0]
                        tbs_counts = np.zeros((n_channels, tb_bins.size - 1), np.int64)
                        tbs_n_valid = np.zeros(n_channels, np.int64)
                    for chan in range(n_channels):
                        tbs_c = tbs[chan]
                        tbs_c = tbs_c[np.isfinite(tbs_c)]
                        tbs_counts[chan] += np.histogram(tbs_c, bins=tb_bins)[0]
                        tbs_n_valid[chan] += tbs_c.size

                    for name in targets:
                        if name not in data:
                            continue
                        values = data[name].data
                        values = values[np.isfinite(values)]
                        target_counts[name] += np.histogram(values, bins=precip_bins)[0]
                        target_n_valid[name] += values.size

                    lats = data["latitude"].data
                    lons = data["longitude"].data
                    times[file_ind] = _central_time(data)

                n_scans, n_pixels = lats.shape
                locations["latitude_center"][file_ind] = lats[n_scans // 2, n_pixels // 2]
                locations["longitude_center"][file_ind] = lons[n_scans // 2, n_pixels // 2]
                # Pixels without observations may have invalid geolocation.
                valid = np.isfinite(tbs).any(axis=0) & np.isfinite(lats) & np.isfinite(lons)
                if valid.any():
                    locations["latitude_min"][file_ind] = lats[valid].min()
                    locations["latitude_max"][file_ind] = lats[valid].max()
                    lon_min, lon_max = _longitude_range(lons[valid])
                    locations["longitude_min"][file_ind] = lon_min
                    locations["longitude_max"][file_ind] = lon_max

            tb_centers = 0.5 * (tb_bins[1:] + tb_bins[:-1])
            precip_centers = np.sqrt(precip_bins[1:] * precip_bins[:-1])
            precip_centers[precip_bins[:-1] == 0.0] = 0.0
            if tbs_counts is None:
                tbs_counts = np.zeros((0, tb_bins.size - 1), np.int64)
                tbs_n_valid = np.zeros(0, np.int64)

            dataset = xr.Dataset(
                {
                    "tbs_counts": (("channels", "tbs"), tbs_counts),
                    "tbs_n_valid": (("channels",), tbs_n_valid),
                    "tbs_bin_edges": (("tbs_bin_edges",), tb_bins),
                    "precip_bin_edges": (("precip_bin_edges",), precip_bins),
                    "filename": (("files",), np.array([path.name for path in files])),
                    "time": (("files",), times),
                    **{name: (("files",), values) for name, values in locations.items()},
                },
                coords={"tbs": tb_centers, "precip": precip_centers},
                attrs={"subset": subset, "n_files": len(files)},
            )
            for name in targets:
                dataset[f"{name}_counts"] = (("precip",), target_counts[name])
                dataset[f"{name}_n_valid"] = target_n_valid[name]
            stats[subset] = dataset

        return stats


def _central_time(data: xr.Dataset) -> np.datetime64:
    """
    The scan time of the central scan of a scene or NaT if not available.
    """
    if "scan_time" not in data:
        return np.datetime64("NaT")
    scan_time = data["scan_time"].data.ravel()
    return scan_time[scan_time.size // 2]


def _longitude_range(lons: np.ndarray) -> Tuple[float, float]:
    """
    Calculate the longitude range of a scene accounting for the antimeridian.

    Return:
        A tuple (lon_min, lon_max) in [-180, 180]. If the scene crosses the
        antimeridian, lon_min > lon_max.
    """
    lon_min, lon_max = np.nanmin(lons), np.nanmax(lons)
    if lon_max - lon_min <= 180.0:
        return float(lon_min), float(lon_max)
    # Shift to [0, 360) and check whether the scene is more compact there.
    lons_360 = np.mod(lons, 360.0)
    min_360, max_360 = np.nanmin(lons_360), np.nanmax(lons_360)
    if max_360 - min_360 < lon_max - lon_min:
        wrap = lambda lon: ((lon + 180.0) % 360.0) - 180.0
        return float(wrap(min_360)), float(wrap(max_360))
    return float(lon_min), float(lon_max)


def plot_sample(x: Dict[str, torch.Tensor], y: Dict[str, torch.Tensor]):
    """
    Plot the brightness temperatures of a sample with surface precipitation contours.

    Args:
        x: The input dict of a sample as returned by GPROFNNHRDataset.
        y: The target dict of a sample as returned by GPROFNNHRDataset.

    Return:
        A tuple (fig, axs) containing the figure and the 5 x 3 array of axes.
    """
    import matplotlib.pyplot as plt

    tbs = np.asarray(x["tbs"])
    precip = np.asarray(y["surface_precip"])
    vmin, vmax = np.nanmin(tbs), np.nanmax(tbs)
    fig, axs = plt.subplots(5, 3, figsize=(8, 13), sharex=True, sharey=True, layout="constrained")
    for ind, ax in enumerate(axs.flat):
        mesh = ax.pcolormesh(tbs[ind], vmin=vmin, vmax=vmax, cmap="magma")

        ax.contour(precip, levels=[0.1, 1.0, 10.0], colors="grey", linestyles=[":", "--", "-"])
        ax.contour(np.isfinite(precip), levels=[0.5], colors="w", linestyles=["--"])

        ax.set_title(f"Channel {ind}")
    fig.colorbar(mesh, ax=axs, label="Tb (K)", shrink=0.5)
    return fig, axs


def plot_earth_care_sample(path: Path) -> plt.Figure:
    """
    Visualize EarthCARE trainining sample.

    Args:
        path: The path pointing to the sample file.

    Return:
        A matplotlib.Figure containing the visualization.

    """
    fig = plt.figure(figsize=(12, 6))
    gs = GridSpec(1, 2)


    # Top View
    ax = fig.add_subplot(gs[0, 0])

    smpl = xr.load_dataset(path)

    lons = smpl.longitude.data
    lats = smpl.latitude.data
    tbs = smpl.tbs.data
    surface_rain = smpl.surface_rain.data
    surface_snow = smpl.surface_snow.data

    valid = np.isfinite(smpl.liquid_water_content).any("height")
    scans, pixels = np.where(valid.data)
    profiles = xr.Dataset({
        "scans": (("profiles",), scans),
        "pixels": (("profiles",), pixels)
    })
    swath = smpl.isel(scans=profiles.scans, pixels=profiles.pixels)

    ax.pcolormesh(lons, lats, tbs[8], cmap="Greys")
    ax.contour(lons, lats, np.isfinite(surface_rain), colors='red')
    ax.contour(lons, lats, np.isfinite(surface_snow), colors='blue', linestyles="--", alpha=0.5)

    ax.scatter(swath.longitude, swath.latitude)

    # Swath

    ax = fig.add_subplot(gs[0, 1])
    ax.pcolormesh(swath.liquid_water_content.T)
