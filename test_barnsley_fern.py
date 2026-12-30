"""Automated unit tests for the Barnsley Fern Iterated Function System (IFS)."""

import numpy as np
import pytest

from barnsley_fern import generate_barnsley_fern, get_fern_preset


def test_probabilities_sum_to_one():
    for preset in ("classic", "cyclosorus", "fishbone"):
        ifs = get_fern_preset(preset)
        assert np.isclose(np.sum(ifs.probabilities), 1.0)


def test_all_affine_maps_are_contractions():
    """Spectral radius (max |eigenvalue|) of every 2x2 matrix must be < 1 for convergence."""
    ifs = get_fern_preset("classic")
    for mat in ifs.matrices:
        eigvals = np.linalg.eigvals(mat)
        assert np.max(np.abs(eigvals)) < 1.0


def test_reproducibility_with_fixed_seed():
    x1, y1, t1 = generate_barnsley_fern(num_points=5_000, seed=123)
    x2, y2, t2 = generate_barnsley_fern(num_points=5_000, seed=123)
    assert np.array_equal(x1, x2)
    assert np.array_equal(y1, y2)
    assert np.array_equal(t1, t2)


def test_classic_fern_attractor_bounds_and_empirical_probabilities():
    """Classic Barnsley fern lies inside x in [-2.5, 2.8], y in [0, 10.2] and matches p."""
    xs, ys, tids = generate_barnsley_fern(num_points=100_000, preset="classic", seed=42)

    assert xs.min() > -2.5 and xs.max() < 2.8
    assert ys.min() >= 0.0 and ys.max() < 10.2

    empirical = np.bincount(tids, minlength=4) / tids.size
    expected = np.array([0.01, 0.85, 0.07, 0.07])
    assert np.allclose(empirical, expected, atol=0.005)


def test_invalid_inputs_raise():
    with pytest.raises(ValueError):
        generate_barnsley_fern(num_points=10)
    with pytest.raises(ValueError):
        get_fern_preset("nonexistent")
