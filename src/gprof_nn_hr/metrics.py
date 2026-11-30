"""
gprof_nn_hr.metrics
===================

Metrics classes to evaluate precipitation retrievals.
"""
from typing import Optional

import numpy as np
import xarray as xr

from satrain.metrics import QuantificationMetric



class ConditionalDistribution(QuantificationMetric):
    """
    Calculates a 2D histogram of retrieved and reference precipitation conditioned
    on a given class.
    """

    def __init__(
            self,
            n_classes: int,
            bins: Optional[np.ndarray] = None
    ):
        """
        Args:
            n_classes: The number of classes that the distribution is conditioned on.
            bins: A numpy.ndarray defining the bins over which to calculate the
                distribution.
        """
        if bins is None:
            bins = np.concatenate(
                [np.array([0.0]), np.logspace(-1, 3, 41)],
            )
        self.class_bins = np.arange(n_classes + 1)
        self.bins = bins
        n_bins = bins.size - 1
        super().__init__(
            buffers={
                "counts": ((n_classes,) + (n_bins,) * 2, np.float64),
            }
        )

    def update(
            self,
            class_inds: np.ndarray,
            prediction: np.ndarray,
            target: np.ndarray
    ) -> None:
        """
        Update metric values with given prediction.

        Args:
             class_inds: The index defining the class to condition the results on.
             prediction: An np.ndarray containing the predicted values.
             target: An np.ndarray containing the reference values.
        """
        pred = prediction
        valid = np.isfinite(target)
        pred = pred[valid]
        target = target[valid]
        class_inds = class_inds[valid]

        with self.lock:
            self.counts += np.histogramdd(
                np.stack((class_inds, target, pred), -1),
                bins=(self.class_bins, self.bins, self.bins)
            )[0]

    def compute(self) -> xr.Dataset:
        """
        Calculate the joint and marginal distribution as well as KL divergence.

        Return:
            An xarray.Dataset containing a the joint distribution ('joint_distribution'),
            the marginal distributions ('retrieved_distribution' and 'target_distribution'),
            and the KL divergence for the retrieved precipitation rates.
        """
        bins = np.array(self.bins).copy()

        retrieved_dist = np.array(self.counts.data).sum(1)
        target_dist = np.array(self.counts.data).sum(2)
        dist = np.array(self.counts.data)

        hist = xr.Dataset({
            "surface_precip_bins": (("bins",), bins),
            "class": (("class",), np.arange(self.class_bins.size - 1)),
            "retrieved": (("retrieved",), 0.5 * (bins[1:] + bins[:-1])),
            "target": (("target",), 0.5 * (bins[1:] + bins[:-1])),
            "cond_joint_distribution": (("class", "target", "retrieved"), dist),
            "cond_retrieved_distribution": (("class", "retrieved",), retrieved_dist),
            "cond_target_distribution": (("class", "target",), target_dist),
        })
        hist.cond_joint_distribution.attrs["full_name"] = "Conditional Joint Distribution"
        hist.cond_joint_distribution.attrs["unit"] = r"(mm\ h^{-1})^{-2}"
        hist.cond_retrieved_distribution.attrs["full_name"] = "Conditional distribution of retrieved precipitation rates."
        hist.cond_retrieved_distribution.attrs["unit"] = r"(mm h^{-1})^{-1}"
        hist.cond_target_distribution.attrs["full_name"] = "Conditional distribution of target precipitation rates."
        hist.cond_target_distribution.attrs["unit"] = r"(mm h^{-1})^{-1}"

        return hist
