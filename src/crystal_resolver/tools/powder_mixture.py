"""Linear powder-profile mixture fits with explicit intensity normalization."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from pymatgen.core import Structure
from scipy.optimize import nnls

from .powder import PredictedReflection, predict_reflections


@dataclass(slots=True)
class PowderMixtureFit:
    coefficients: np.ndarray
    components: np.ndarray
    fitted: np.ndarray
    residual: np.ndarray
    weighted_sse: float
    relative_error: float
    signal_fractions: np.ndarray
    coefficient_fractions: np.ndarray


def xrd_mass_profile(
    q: np.ndarray,
    structure: Structure,
    sigma_q: float,
    *,
    q_scale: float = 1.0,
    reflections: Sequence[PredictedReflection] | None = None,
) -> np.ndarray:
    """Approximate XRD-prior profile per mass, with unit-area Gaussian peaks.

    Raw powder intensities are divided by unit-cell mass times volume. This makes
    the profile invariant under supercell representation, and linear coefficients
    proportional to mass under the assumed kinematic powder model. It does not
    establish quantitatively correct TEM scattering powers or measured mass fractions.
    All phases must use the same q grid, width, and diffraction calculation convention.
    Optional precomputed reflections should cover the largest required q interval, with
    one common diffraction convention; they avoid recalculating intensities during fitting.
    """
    q = np.asarray(q, dtype=float)
    if q.ndim != 1 or len(q) < 2 or not np.isfinite(q).all() or np.any(np.diff(q) <= 0):
        raise ValueError("q must be a finite increasing one-dimensional grid")
    if not np.isfinite(sigma_q) or sigma_q <= 0 or not np.isfinite(q_scale) or q_scale <= 0:
        raise ValueError("sigma_q and q_scale must be finite and positive")
    # Margin prevents losing the tails of peaks just outside the fitted interval.
    q_max = (q[-1] + 6 * sigma_q) / q_scale
    lines = predict_reflections(structure, q_max) if reflections is None else reflections
    profile = np.zeros_like(q)
    cell_mass = float(structure.composition.weight)
    normalization = cell_mass * structure.volume * sigma_q * np.sqrt(2 * np.pi)
    for line in lines:
        center = line.q * q_scale
        selected = np.abs(q - center) <= 6 * sigma_q
        profile[selected] += (
            line.intensity / normalization * np.exp(-0.5 * ((q[selected] - center) / sigma_q) ** 2)
        )
    return profile


def fit_powder_mixture(
    q: np.ndarray,
    observed: np.ndarray,
    templates: np.ndarray,
    *,
    weights: np.ndarray | None = None,
) -> PowderMixtureFit:
    """Fit nonnegative phase scales to a background-subtracted profile.

    ``templates`` has one column per phase. Coefficient fractions have an abundance
    interpretation only when templates share a physically consistent per-mass
    normalization. Signal fractions are fitted integrated diffraction contributions,
    not mass or volume fractions. Negative measured residuals are retained, not clipped.
    """
    q = np.asarray(q, dtype=float)
    observed = np.asarray(observed, dtype=float)
    templates = np.asarray(templates, dtype=float)
    if q.ndim != 1 or len(q) < 2 or np.any(np.diff(q) <= 0):
        raise ValueError("q must be an increasing one-dimensional grid")
    if observed.shape != q.shape or templates.ndim != 2 or templates.shape[0] != len(q):
        raise ValueError("observed and template rows must match q")
    if templates.shape[1] == 0 or np.any(templates < 0):
        raise ValueError("provide at least one nonnegative phase template")
    if not all(np.isfinite(a).all() for a in (q, observed, templates)):
        raise ValueError("q, observed, and templates must be finite")
    weights = np.ones_like(q) if weights is None else np.asarray(weights, dtype=float)
    if weights.shape != q.shape or not np.isfinite(weights).all() or np.any(weights <= 0):
        raise ValueError("weights must be finite positive values matching q")
    # Normalize columns for numerical conditioning, then restore original scales.
    scales = np.linalg.norm(templates * weights[:, None], axis=0)
    active = scales > 0
    coefficients = np.zeros(templates.shape[1])
    if np.any(active):
        fitted_scales, _ = nnls(
            templates[:, active] * weights[:, None] / scales[active], observed * weights
        )
        coefficients[active] = fitted_scales / scales[active]
    components = templates * coefficients[None, :]
    fitted = components.sum(axis=1)
    residual = observed - fitted
    weighted_sse = float(np.sum((residual * weights) ** 2))
    denominator = float(np.sum((observed * weights) ** 2))
    relative_error = float(np.sqrt(weighted_sse / denominator)) if denominator else 0.0
    areas = np.trapezoid(components, q, axis=0)
    signal_fractions = areas / areas.sum() if areas.sum() else np.zeros_like(areas)
    coefficient_fractions = (
        coefficients / coefficients.sum() if coefficients.sum() else np.zeros_like(coefficients)
    )
    return PowderMixtureFit(
        coefficients,
        components,
        fitted,
        residual,
        weighted_sse,
        relative_error,
        signal_fractions,
        coefficient_fractions,
    )
