"""Self-contained numerical regression tests for illustrative LF-NMR coupling."""

import numpy as np
import pytest

from analysis import coupling, region_fraction


@pytest.fixture
def spectra():
    t1 = {
        "time_ms": np.array([1.0, 10.0, 100.0]),
        "incremental": np.array([2.0, 3.0, 5.0]),
    }
    t2 = {
        "time_ms": np.array([0.5, 5.0, 50.0, 500.0]),
        "incremental": np.array([1.0, 2.0, 3.0, 4.0]),
    }
    return t1, t2


@pytest.mark.parametrize("method", ["rank", "independent"])
def test_joint_mass_and_marginals(spectra, method):
    t1, t2 = spectra
    joint = coupling(t1, t2, method)
    assert np.isfinite(joint).all()
    assert (joint >= 0).all()
    assert np.isclose(joint.sum(), 1, atol=1e-7)
    assert np.allclose(
        joint.sum(axis=1), t1["incremental"] / sum(t1["incremental"]), atol=1e-5
    )
    assert np.allclose(
        joint.sum(axis=0), t2["incremental"] / sum(t2["incremental"]), atol=1e-5
    )


@pytest.mark.parametrize("method", ["rank", "independent"])
def test_region_full_and_empty(spectra, method):
    t1, t2 = spectra
    joint = coupling(t1, t2, method)
    share, _ = region_fraction(
        joint, t1["time_ms"], t2["time_ms"], (0.1, 1000.0, 0.1, 1000.0)
    )
    assert np.isclose(share, 1)
    with pytest.raises(ValueError, match="No grid-cell"):
        region_fraction(
            joint, t1["time_ms"], t2["time_ms"], (600.0, 700.0, 600.0, 700.0)
        )


def test_independent_outer_product(spectra):
    t1, t2 = spectra
    expected = np.outer(t1["incremental"] / 10, t2["incremental"] / 10)
    assert np.allclose(coupling(t1, t2, "independent"), expected)


def test_rank_overlap_and_mixture(spectra):
    rank = coupling(*spectra, "rank")
    np.testing.assert_allclose(
        rank, np.array([[1, 1, 0, 0], [0, 1, 2, 0], [0, 0, 1, 4]]) / 10, atol=1e-14
    )
    np.testing.assert_allclose(
        coupling(*spectra, "mixture"), (rank + coupling(*spectra, "independent")) / 2
    )
    assert region_fraction(rank, *[v["time_ms"] for v in spectra], (50, 5, 10, 1))[
        0
    ] == pytest.approx(0.4)


def test_cutoff():
    from analysis import contour_mass

    j = np.array([[4, 1], [2, 2]])
    share, mask = contour_mass(j, 50)
    assert mask.sum() == 3
    assert share == pytest.approx(800 / 9)
    assert contour_mass(j, 100)[0] == pytest.approx(400 / 9)


@pytest.mark.parametrize("method", ["rank", "independent", "mixture"])
def test_sparse_marginals(method):
    rng = np.random.default_rng(7)
    p, q = rng.random(123), rng.random(46)
    p[::2] = 0
    q[::3] = 0
    j = coupling({"incremental": p}, {"incremental": q}, method)
    np.testing.assert_allclose(j.sum(axis=1), p / p.sum(), atol=1e-14)
    np.testing.assert_allclose(j.sum(axis=0), q / q.sum(), atol=1e-14)
    assert j.sum() == pytest.approx(1)


@pytest.mark.parametrize("invalid", [[0, 0], [-1, 2], [1, np.nan], [np.inf, 1]])
def test_invalid_weights(invalid):
    with pytest.raises(ValueError):
        coupling({"incremental": invalid}, {"incremental": [1, 2]})
