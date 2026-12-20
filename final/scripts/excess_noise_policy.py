"""Policies for handling small negative excess-noise estimates in system tests.

The unconstrained covariance estimator can return a slightly negative point
estimate when the measured residual noise is below the independently measured
shot-noise baseline.  The raw estimate is useful for diagnosing calibration
drift, but a negative excess-noise value is not a physical channel parameter.
"""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np
from scipy.stats import t as student_t

from qosst_skr.gaussian_trusted_heterodyne_asymptotic import (
    GaussianTrustedHeterodyneAsymptotic,
)


DEFAULT_BETA = 0.96


def physical_boundary_excess_noise(excess_noise_estimate: float) -> float:
    """Project an excess-noise point estimate onto the physical domain."""
    return max(0.0, float(excess_noise_estimate))


def asymptotic_point_skr(
    *,
    alice_photon_number: float,
    transmittance: float,
    excess_noise_estimate: float,
    eta: float,
    vel: float,
    beta: float = DEFAULT_BETA,
) -> tuple[float, float]:
    """Return physical-boundary xi and its asymptotic SKR point estimate.

    This is a point-estimate policy for algorithm comparisons.  It is not a
    finite-size security bound; a paper-level secure-key claim should use an
    upper confidence bound for excess noise instead.
    """
    xi_used = physical_boundary_excess_noise(excess_noise_estimate)
    if not np.isfinite(transmittance) or not 0.0 < transmittance < 1.0:
        return xi_used, 0.0

    skr = GaussianTrustedHeterodyneAsymptotic()._skr(
        2.0 * float(alice_photon_number),
        float(transmittance),
        xi_used,
        float(eta),
        float(vel),
        float(beta),
    )
    return xi_used, float(skr)


def one_sided_t_upper_bound(
    estimates: Iterable[float], confidence: float = 0.95
) -> tuple[float, float, float, float]:
    """Return mean, sample std, standard error and one-sided t upper bound."""
    values = np.asarray(list(estimates), dtype=float)
    values = values[np.isfinite(values)]
    if values.size < 2:
        raise ValueError("At least two finite estimates are required")
    if not 0.5 < confidence < 1.0:
        raise ValueError("confidence must be between 0.5 and 1.0")

    mean = float(np.mean(values))
    sample_std = float(np.std(values, ddof=1))
    standard_error = sample_std / np.sqrt(values.size)
    quantile = float(student_t.ppf(confidence, values.size - 1))
    upper = max(0.0, mean + quantile * standard_error)
    return mean, sample_std, float(standard_error), float(upper)
