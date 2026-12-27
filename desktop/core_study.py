"""Independent 1D rock descriptors and optional local calibration."""

import csv
from pathlib import Path

import numpy as np
from scipy.stats import linregress, t

from analysis import fit_1d, summary

DOI = "https://doi.org/10.1038/s41598-024-75945-6"
REFERENCE = (
    "Fajt M., Mazur-Rosmus W., Stefańska A., Kochman A. & Krzyżak A. T. "
    "Chert outcrops differentiation by means of low-field NMR relaxometry. "
    "Scientific Reports 14, 25280 (2024). " + DOI
)
TARGETS = {
    "porosity_pct": (0, 100),
    "permeability_mD": (0, np.inf),
    "quartz_XRD_wt_pct": (0, 100),
    "calcite_XRD_wt_pct": (0, 100),
    "Amott_Harvey": (-1, 1),
    "USBM": (-np.inf, np.inf),
}
KINDS = ("T1", "T2")


def descriptor(spectra):
    means = []
    for k in KINDS:
        x = np.asarray(spectra[k]["time_ms"], float)
        w = np.asarray(spectra[k]["incremental"], float)
        if (
            x.ndim != 1
            or x.shape != w.shape
            or not np.isfinite(x).all()
            or (x <= 0).any()
            or (w < 0).any()
            or not 0 < w.sum() < np.inf
        ):
            raise ValueError("Invalid relaxation bins or weights")
        means.append(
            float(summary(dict(time_ms=x, incremental=w))[0]["geometric_mean_ms"])
        )
    return dict(T1lm_ms=means[0], T2lm_ms=means[1], ratio=means[0] / means[1])


def from_signals(signals, dry=None):
    """Matched real-channel subtraction before inversion. Preserve source arrays."""
    spectra = {}
    diagnostics = {}
    for k in KINDS:
        v = signals[k]
        times = np.asarray(v["time_ms"], float)
        real = np.asarray(v["real"], float)
        if dry is not None:
            d = dry[k]
            if (
                not np.array_equal(times, d["time_ms"])
                or np.shape(d["real"]) != times.shape
            ):
                raise ValueError(f"{k} dry and saturated sampling grids must match")
            real = real - np.asarray(d["real"], float)
        if not np.any(real) or not np.isfinite(times).all():
            raise ValueError(f"No usable {k} signal")
        fit = fit_1d(k, times, real)
        if not fit["solver_success"] or not 0 <= fit["relative_residual"] < 1:
            raise ValueError(f"Check {k} sequence, phase and fit")
        diagnostics[k + "_relative_residual"] = fit["relative_residual"]
        diagnostics[k + "_reversed"] = fit["polarity_reversed"]
        spectra[k] = dict(time_ms=fit["relaxation_ms"], incremental=fit["amplitude"])
    return spectra, diagnostics


def study_row(sample, state, source, spectra, diagnostics, files):
    return dict(
        sample_id=sample.strip(),
        state=state,
        source=source,
        **descriptor(spectra),
        **{
            k + "_" + key: diagnostics.get(k + "_" + key, "")
            for k in KINDS
            for key in ("relative_residual", "reversed")
        },
        role="predict",
        **dict.fromkeys(TARGETS, ""),
        source_hashes=files,
        reference_1D=REFERENCE,
    )


def read_study(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError("No study records")
    return rows


def calibrate(rows, target):
    """Exploratory regression on log ratio. Never train on held-out observations."""
    lower, upper = TARGETS[target]
    permeability = target == "permeability_mD"
    ids = set()
    x, y, train = [], [], []
    for r in rows:
        name = r["sample_id"].strip().casefold()
        if not name or name in ids:
            raise ValueError("Use one row per unique core ID")
        ids.add(name)
        if r["role"] not in ("train", "predict"):
            raise ValueError("Role must be train or predict")
        if (r["source"], r["state"]) != (rows[0]["source"], rows[0]["state"]) or not r[
            "state"
        ].strip():
            raise ValueError("Use one state and acquisition source per study")
        a, b, ratio = map(float, (r["T1lm_ms"], r["T2lm_ms"], r["ratio"]))
        if (
            not np.isfinite([a, b, ratio]).all()
            or min(a, b, ratio) <= 0
            or not np.isclose(a / b, ratio, rtol=1e-6, atol=0)
        ):
            raise ValueError("Invalid log means or inconsistent ratio")
        x.append(np.log(ratio))
        training = r["role"] == "train"
        train.append(training)
        if not training and not r[target].strip():
            y.append(np.nan)
            continue
        value = float(r[target])
        if (
            not np.isfinite(value)
            or not lower <= value <= upper
            or (permeability and value <= 0)
        ):
            raise ValueError(f"Invalid {target} for {name}")
        y.append(value)
    x, y, train = map(np.asarray, (x, y, train))
    u, v = x[train], y[train]
    if len(u) < 5 or len(np.unique(u)) < 3 or np.ptp(v) == 0:
        raise ValueError(
            "Need ≥5 training cores, ≥3 distinct ratios and varying lab results"
        )
    if permeability:
        v = np.log(v)
    fit = linregress(u, v)
    line = fit.intercept + fit.slope * x
    sigma = np.sqrt(np.sum((v - line[train]) ** 2) / (len(u) - 2))
    half = (
        t.ppf(0.975, len(u) - 2)
        * sigma
        * np.sqrt(1 + 1 / len(u) + (x - u.mean()) ** 2 / np.sum((u - u.mean()) ** 2))
    )
    estimates = np.array([line, line - half, line + half])
    if permeability:
        with np.errstate(over="ignore", under="ignore"):
            estimates = np.exp(estimates)
    output = []
    for i, r in enumerate(rows):
        if train[i]:
            continue
        pred, lo, hi = estimates[:, i]
        flag = "exploratory"
        if not u.min() <= x[i] <= u.max():
            flag = "outside calibration range"
        elif (
            not np.isfinite(estimates[:, i]).all()
            or not lower <= pred <= upper
            or (permeability and pred <= 0)
        ):
            flag = "invalid estimate"
        ok = flag == "exploratory"
        output.append(
            dict(
                sample_id=r["sample_id"],
                target=target,
                ratio=r["ratio"],
                status=flag,
                predicted=pred if ok else "",
                PI95_low=lo if ok else "",
                PI95_high=hi if ok else "",
                measured=r[target],
                error=pred - y[i] if ok and np.isfinite(y[i]) else "",
                n_train=len(u),
                slope=fit.slope,
                intercept=fit.intercept,
                training_R2=fit.rvalue**2,
                model="local OLS ln(ratio), ln(target) for permeability only",
                reference_1D_only=REFERENCE,
            )
        )
    if not output:
        raise ValueError("Mark at least one independent core as predict")
    return output


def quick_values(spectra, scale=1.0, coefficient=4.0, state="Unspecified", *, m=4, n=2):
    """Use GeoSpec fractions only. Never treat raw signal amplitude as porosity."""
    if not (0 < scale < np.inf and 0 < coefficient < np.inf):
        raise ValueError("Scale and coefficient must be positive and finite")
    if not (0 < m < np.inf and 0 < n < np.inf):
        raise ValueError("SDR exponents must be positive and finite")
    out = {
        "state": state,
        "source": "GeoSpec 1D incremental fractions",
        "porosity_scale": scale,
        "SDR_A": coefficient,
        "SDR_m": m,
        "SDR_n": n,
        "model": "SDR A * (scale * phi_T2)^m * T2lm_ms^n, assumes full water saturation",
        "baseline_model": "4 * phi_T2^4 * T2lm_ms^2",
        "T2lm_ms": "",
        "baseline_SDR_mD": "",
        "scenario_SDR_mD": "",
        "status": "Import T2 porosity",
    }
    for k in KINDS:
        out[k + "_reported_pct"] = ""
        out[k + "_scaled_pct"] = ""
        if k not in spectra:
            continue
        phi = float(np.sum(spectra[k]["incremental"]))
        if not 0 < phi <= 1:
            if k == "T2":
                out["status"] = "Check T2 units. Expected fractions in (0, 1]."
            continue
        out[k + "_reported_pct"] = 100 * phi
        if phi * scale <= 1:
            out[k + "_scaled_pct"] = 100 * phi * scale
        if k != "T2":
            continue
        lm = float(summary(spectra[k])[0]["geometric_mean_ms"])
        out["T2lm_ms"] = lm
        if state == "Dry":
            out["status"] = "SDR unavailable for dry samples"
            continue
        if phi == 1:
            out["status"] = "Check T2 normalization. Total equals one."
            continue
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            baseline = 4 * phi**4 * np.power(lm, 2)
        if not 0 < baseline < np.inf:
            out["status"] = "Baseline outside numerical range"
            continue
        out["baseline_SDR_mD"] = baseline
        if phi * scale >= 1:
            out["status"] = "Adjusted fraction must be below one"
            continue
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            estimate = coefficient * np.power(phi * scale, m) * np.power(lm, n)
        if not 0 < estimate < np.inf:
            out["status"] = "Adjusted value outside numerical range"
            continue
        out["scenario_SDR_mD"] = estimate
        out["status"] = "Exploratory only. Assumes full water saturation."
    return out
