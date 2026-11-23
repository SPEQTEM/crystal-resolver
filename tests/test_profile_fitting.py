import numpy as np
import pytest

from crystal_resolver.tools import fit_local_peak
from crystal_resolver.tools.profile_fitting import LocalPeakFit


def test_local_peak_fit_is_a_structured_result():
    q = np.linspace(.25, .31, 401)
    y = np.exp(-.5 * ((q - .28) / .002) ** 2)
    fit = fit_local_peak(q, y, .28, .012)
    assert isinstance(fit, LocalPeakFit)
    assert fit.success


def test_local_peak_area_and_width_are_independent_of_linear_background():
    q = np.linspace(.25, .31, 401)
    sigma = .002
    center = .2804
    height = 17
    signal = height * np.exp(-.5 * ((q - center) / sigma)**2)
    # Keep negative values in the local residual; do not force their baseline to zero.
    y = signal - 5 + 100 * (q - .28)
    fit = fit_local_peak(q, y, .28, .012, initial_fwhm_q=.006)
    assert fit.success and not fit.bound_limited
    assert fit.center_q == pytest.approx(center, abs=1e-8)
    assert fit.area == pytest.approx(height * sigma * np.sqrt(2 * np.pi), rel=1e-6)
    assert fit.fwhm_q == pytest.approx(sigma * 2.35482, rel=1e-6)


def test_local_peak_rejects_too_small_window():
    q = np.linspace(.25, .31, 20)
    y = np.exp(-.5 * ((q - .28) / .002) ** 2)
    with pytest.raises(ValueError, match="at least nine valid samples"):
        fit_local_peak(q, y, .28, .004)


def test_local_peak_requires_increasing_finite_grid():
    q = np.linspace(.25, .31, 50)[::-1]
    with pytest.raises(ValueError, match="q must increase"):
        fit_local_peak(q, np.ones(50), .28, .01)
