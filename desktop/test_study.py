import numpy as np
import pytest

from core_study import TARGETS, calibrate, descriptor, from_signals, quick_values


def test_log_mean():
    d = descriptor(
        {
            "T1": {"time_ms": [1, 100], "incremental": [1, 3]},
            "T2": {"time_ms": [1, 10], "incremental": [2, 2]},
        }
    )
    assert d["ratio"] == pytest.approx(10)


def test_differential():
    t = np.geomspace(1, 800, 40)
    signals = {
        "T1": dict(time_ms=t, real=1 - 2 * np.exp(-t / 80)),
        "T2": dict(time_ms=t, real=np.exp(-t / 25)),
    }
    dry = {k: dict(time_ms=t, real=np.full_like(t, 0.01)) for k in signals}
    wet = {k: dict(time_ms=t, real=signals[k]["real"] + 0.01) for k in signals}
    diff, diag = from_signals(wet, dry)
    baseline, _ = from_signals(signals)
    assert descriptor(diff)["ratio"] == pytest.approx(descriptor(baseline)["ratio"])
    assert diag["T2_relative_residual"] < 0.15
    dry["T1"]["time_ms"] = t + 1
    with pytest.raises(ValueError, match="grids"):
        from_signals(wet, dry)


def dataset(target):
    return [
        dict(
            sample_id=str(i),
            state="dry",
            source="Raw",
            T1lm_ms=x,
            T2lm_ms=1,
            ratio=x,
            role="train" if i < 5 else "predict",
            **{target: str(0.1 * x) if i < 5 else ""},
        )
        for i, x in enumerate([1, 2, 3, 4, 5, 2.5, 6])
    ]


@pytest.mark.parametrize("target", TARGETS)
def test_holdout(target):
    rows = dataset(target)
    a, b = calibrate(rows, target)
    assert a["PI95_low"] <= a["predicted"] <= a["PI95_high"]
    assert b["predicted"] == ""
    if target == "permeability_mD":
        assert a["predicted"] == pytest.approx(0.25)
    rows[5][target] = "0.73"
    new = calibrate(rows, target)[0]
    assert new["predicted"] == a["predicted"]
    assert new["error"] == pytest.approx(a["predicted"] - 0.73)
    rows[5]["sample_id"] = "0"
    with pytest.raises(ValueError, match="unique"):
        calibrate(rows, target)


def test_sdr_scenario():
    t2 = {"time_ms": np.array([10, 1000]), "incremental": np.array([0.1, 0.1])}
    row = quick_values({"T2": t2}, scale=0.5, coefficient=2)
    assert row["T2_reported_pct"] == pytest.approx(20)
    assert row["T2_scaled_pct"] == pytest.approx(10)
    assert row["T2lm_ms"] == pytest.approx(100)
    assert row["baseline_SDR_mD"] == pytest.approx(64)
    assert row["scenario_SDR_mD"] == pytest.approx(2)
    assert quick_values({"T2": t2}, state="Dry")["scenario_SDR_mD"] == ""
    assert quick_values({"T1": t2})["scenario_SDR_mD"] == ""
    for total in (1, 20):
        bad = dict(t2, incremental=np.array([total / 2] * 2))
        assert quick_values({"T2": bad})["baseline_SDR_mD"] == ""


def test_sdr_exponents():
    t2 = {"time_ms": np.array([10, 1000]), "incremental": np.array([0.1, 0.1])}
    spectra = {"T2": t2}
    row = quick_values(spectra, coefficient=2, m=3, n=1.5)
    assert row["baseline_SDR_mD"] == pytest.approx(64)
    assert row["scenario_SDR_mD"] == pytest.approx(16)
    assert quick_values(spectra, n=1000)["scenario_SDR_mD"] == ""
    for invalid in (0, -1, np.inf, np.nan):
        with pytest.raises(ValueError):
            quick_values(spectra, m=invalid)
        with pytest.raises(ValueError):
            quick_values(spectra, n=invalid)
