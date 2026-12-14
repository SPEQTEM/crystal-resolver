import numpy as np
import pytest
from scipy.special import voigt_profile

from crystal_resolver.tools import (
    MultiVoigtFit,
    PeakSeed,
    aicc_without_peak,
    find_peak_seeds,
    fit_local_peak,
    fit_multi_voigt,
)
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


def _voigt(q, height, center, sigma, gamma):
    return height * voigt_profile(q - center, sigma, gamma) / voigt_profile(0.0, sigma, gamma)


def test_find_peak_seeds_locates_two_peaks():
    q = np.linspace(.2, .4, 801)
    y = _voigt(q, 10, .25, .001, .0005) + _voigt(q, 5, .35, .0015, .0008) + 0.1
    seeds = find_peak_seeds(q, y)
    assert len(seeds) == 2
    assert [seed.center_q for seed in seeds] == sorted(seed.center_q for seed in seeds)
    assert seeds[0].center_q == pytest.approx(.25, abs=.005)
    assert seeds[1].center_q == pytest.approx(.35, abs=.005)


def test_fit_multi_voigt_recovers_peaks_and_background():
    q = np.linspace(.2, .4, 801)
    background = 0.5 - 2.0 * (q - .3) + 10.0 * (q - .3) ** 2
    y = _voigt(q, 10, .25, .001, .0005) + _voigt(q, 5, .35, .0015, .0008) + background
    fit = fit_multi_voigt(q, y, [PeakSeed(.25), PeakSeed(.35)], background_order=2)
    assert isinstance(fit, MultiVoigtFit)
    assert fit.success
    assert len(fit.peaks) == 2
    centers = sorted(peak.center_q for peak in fit.peaks)
    assert centers[0] == pytest.approx(.25, abs=1e-3)
    assert centers[1] == pytest.approx(.35, abs=1e-3)
    heights = sorted(peak.height for peak in fit.peaks)
    assert heights[0] == pytest.approx(5, rel=.05)
    assert heights[1] == pytest.approx(10, rel=.05)
    for peak in fit.peaks:
        assert peak.area == pytest.approx(
            peak.height / voigt_profile(0.0, peak.sigma_q, peak.gamma_q), rel=1e-9
        )
        assert peak.fwhm_q > 0
    assert float(np.sqrt(np.mean(fit.residual**2))) < 0.05 * 10


def test_fit_multi_voigt_validates_inputs():
    q = np.linspace(.2, .4, 100)
    y = np.ones(100)
    with pytest.raises(ValueError, match="At least one peak seed"):
        fit_multi_voigt(q, y, [])
    with pytest.raises(ValueError, match="Too many Voigt components"):
        fit_multi_voigt(q, y, [PeakSeed(.25 + i * .01) for i in range(30)])
    with pytest.raises(ValueError, match="background_order"):
        fit_multi_voigt(q, y, [PeakSeed(.3)], background_order=-1)


def test_aicc_without_peak_ranks_model_reduction():
    q = np.linspace(.2, .4, 801)
    rng = np.random.default_rng(0)
    y = _voigt(q, 8, .3, .001, .0005) + 0.5 + 0.02 * rng.standard_normal(q.size)
    fit = fit_multi_voigt(q, y, [PeakSeed(.3), PeakSeed(.33)])
    assert len(fit.peaks) == 2
    drop_noise = aicc_without_peak(q, y, fit, 1)
    drop_real = aicc_without_peak(q, y, fit, 0)
    assert drop_noise < fit.aicc
    assert drop_real > fit.aicc
