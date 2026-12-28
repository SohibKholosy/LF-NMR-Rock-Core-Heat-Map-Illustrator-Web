import json

import numpy as np
import pytest
from scipy.integrate import quad_vec
from scipy.stats import invgamma, lognorm

import p2drm


def signals(model):
    # Generate independent reference kernels with adaptive quadrature.
    law = lognorm(0.65, scale=25) if model == "A" else invgamma(3, scale=75)
    data = {}
    for kind in ["T1", "T2"]:
        t = np.geomspace(0.2, 3000, 45)

        def kernel(x):
            rate = 1 / x if kind == "T2" else 0.001 + 0.32 / x
            return np.exp(-t * rate) * law.pdf(x)

        y = 0.78 * quad_vec(kernel, 0, np.inf)[0] + 0.22 * np.exp(
            -t / (210 if kind == "T2" else 500)
        )
        data[kind] = dict(
            time_ms=t, real=3 * y if kind == "T2" else -7 * (1 - 2 * y), imag=0 * t
        )
    return data


@pytest.mark.parametrize("model", ["A", "B"])
def test_recovery(model, tmp_path):
    data = signals(model)
    result = p2drm.fit(data, model, repeats=20 if model == "A" else 0)
    meta, trace, channels = result
    p = meta["parameters"]
    assert p["epsilon"] == pytest.approx(0.32, rel=0.01)
    assert p["K_per_ms"] == pytest.approx(0.001, rel=0.01)
    assert p["T1_point_ms"] == pytest.approx(500, rel=0.01)
    assert p["T2_point_ms"] == pytest.approx(210, rel=0.01)
    assert trace["bin_mass"].sum() + meta["point_mass"] == pytest.approx(1, abs=0.00003)
    assert np.allclose(
        1 / trace["T1_ms"], p["K_per_ms"] + p["epsilon"] / trace["T2_ms"]
    )
    for k in channels:
        np.testing.assert_allclose(channels[k]["fitted"], data[k]["real"], atol=1e-5)
    if model == "A":
        assert meta["noise_percentiles_95"]["epsilon"]
    p2drm.export_fit(tmp_path, result, {})
    assert (
        p2drm.CORRECTION
        in json.loads((tmp_path / "P2DRM_fit.json").read_text(encoding="utf8"))[
            "reference"
        ]
    )
    constrained = p2drm.fit(data, model, bulk=(500, 320))[0]["parameters"]
    assert constrained["K_per_ms"] == pytest.approx(
        1 / 500 - constrained["epsilon"] / 320
    )
    with pytest.raises(InterruptedError):
        p2drm.fit(data, cancel=lambda: True)


def test_invalid():
    with pytest.raises(ValueError, match="both"):
        p2drm.fit({})
    with pytest.raises(ValueError, match="bulk"):
        p2drm.fit({}, bulk=(20, 50))
    with pytest.raises(ValueError, match="cross zero"):
        p2drm.fit({"T1": dict(time_ms=np.arange(10), real=np.arange(10))})
