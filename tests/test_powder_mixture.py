import numpy as np
import pytest
from pymatgen.core import Lattice, Structure

from crystal_resolver.tools.powder_mixture import fit_powder_mixture, xrd_mass_profile


def _templates(q):
    def peak(center):
        return np.exp(-0.5 * ((q - center) / 0.004) ** 2)

    return np.column_stack((4 * peak(0.34) + peak(0.5), 0.8 * peak(0.39) + 0.2 * peak(0.5)))


def test_recovers_mixture_scales_with_overlapping_reflections():
    q = np.linspace(0.25, 0.75, 601)
    templates = _templates(q)
    observed = templates @ np.array([0.7, 0.3])
    fit = fit_powder_mixture(q, observed, templates)
    assert np.allclose(fit.coefficients, [0.7, 0.3])
    assert np.allclose(fit.coefficient_fractions, [0.7, 0.3])
    assert np.allclose(fit.signal_fractions, [3.5 / 3.8, 0.3 / 3.8])
    assert fit.relative_error < 1e-12
    for column in range(2):
        mono = fit_powder_mixture(q, observed, templates[:, column : column + 1])
        assert mono.weighted_sse > fit.weighted_sse + 0.1


def test_absent_phase_does_not_receive_a_positive_coefficient():
    q = np.linspace(0.25, 0.75, 601)
    templates = _templates(q)
    fit = fit_powder_mixture(q, templates[:, 0], templates)
    assert fit.coefficient_fractions[0] > 1 - 1e-12
    assert fit.coefficients[1] < 1e-12


def test_negative_observations_are_retained_and_all_zero_template_is_supported():
    q = np.linspace(0.25, 0.75, 601)
    templates = _templates(q)
    templates[:, 1] = 0
    observed = templates[:, 0] - 0.01
    fit = fit_powder_mixture(q, observed, templates)
    assert fit.coefficients[1] == 0
    assert fit.residual[0] < 0
    assert fit.weighted_sse > 0


def test_mass_normalization_is_invariant_under_supercell_representation():
    primitive = Structure(Lattice.cubic(4), ["Si"], [[0, 0, 0]])
    supercell = primitive.copy()
    supercell.make_supercell([2, 2, 2])
    q = np.linspace(0.2, 0.8, 601)
    a = xrd_mass_profile(q, primitive, 0.003)
    b = xrd_mass_profile(q, supercell, 0.003)
    assert np.allclose(a, b, rtol=1e-8, atol=1e-10)


def test_profile_and_fit_validate_nonphysical_inputs():
    structure = Structure(Lattice.cubic(4), ["Si"], [[0, 0, 0]])
    q = np.linspace(0.2, 0.8, 50)
    with pytest.raises(ValueError, match="sigma_q"):
        xrd_mass_profile(q, structure, 0)
    with pytest.raises(ValueError, match="increasing"):
        xrd_mass_profile(q[::-1], structure, 0.003)
    with pytest.raises(ValueError, match="weights"):
        fit_powder_mixture(q, np.ones(50), np.ones((50, 2)), weights=np.zeros(50))
