"""Two-stage pseudo-2D relaxation fit adapted from Williamson et al. (2016).

All times are in ms. See desktop/README.md for constraints and assumptions.
"""

import csv
import json
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from scipy.stats import invgamma, lognorm

DOI = "https://doi.org/10.1016/j.jmr.2016.06.009"
CORRECTION = "https://doi.org/10.1016/j.jmr.2016.08.014"
CITATION = (
    "N. H. Williamson, M. Röding, P. Galvosas, S. J. Miklavcic & M. Nydén. "
    "Obtaining T1-T2 distribution functions from 1-dimensional T1 and T2 measurements: "
    "The pseudo 2-D relaxation model. J. Magn. Reson. 269 (2016), 186–195. "
    + DOI
    + " • Corrigendum 271 (2016), 110. "
    + CORRECTION
)
MODELS = ("A • Lognormal", "B • Inverse gamma")
NODES, WEIGHTS = np.polynomial.hermite.hermgauss(64)
WEIGHTS /= np.sqrt(np.pi)


def decay(t, model, center, shape):
    """E[exp(-t/T2)] over the distributed component only."""
    if model == "A":
        rates = np.exp(-np.sqrt(2) * shape * NODES) / center
        # Chunk large echo trains without materializing a large dense matrix.
        return np.concatenate(
            [
                np.exp(-part[:, None] * rates).dot(WEIGHTS)
                for part in np.array_split(t, 1 + len(t) // 4096)
            ]
        )
    # Inverse gamma T2 gives gamma-distributed rates.
    return np.exp(-shape * np.log1p(t / (shape * center)))


def fit_stage(func, starts, low, high, cancel):
    def residual(x):
        if cancel():
            raise InterruptedError("Fit cancelled")
        return func(x)

    best = None
    for start in starts:
        result = least_squares(
            residual,
            np.clip(start, low, high),
            bounds=(low, high),
            max_nfev=400,
            x_scale="jac",
        )
        if result.success and (best is None or result.cost < best.cost):
            best = result
    if best is None:
        raise ValueError("Fit did not converge. Check timing, phase and model choice.")
    return best


def prepare(signals):
    data = {}
    for k in ("T1", "T2"):
        if k not in signals:
            raise ValueError("Import both T1 inversion recovery and T2 CPMG signals.")
        t = np.asarray(signals[k]["time_ms"], float)
        y = np.asarray(signals[k]["real"], float)
        if (
            t.ndim != 1
            or len(t) < 8
            or y.shape != t.shape
            or not np.isfinite(t).all()
            or not np.isfinite(y).all()
            or t[0] < 0
            or (np.diff(t) <= 0).any()
        ):
            raise ValueError(
                f"{k} requires ≥8 finite samples at increasing nonnegative times."
            )
        scale = np.max(np.abs(y))
        if scale == 0 or np.ptp(y) < 1e-6 * scale:
            raise ValueError(f"{k} signal is flat.")
        sign = np.sign(y[-1] - y[0]) if k == "T1" else np.sign(np.mean(y[:3]))
        if not sign or (k == "T1" and not (y[0] * sign < 0 < y[-1] * sign)):
            raise ValueError(
                "Check phase. Signed T1 inversion recovery must cross zero."
            )
        data[k] = (t, y / (sign * scale), float(sign * scale))
    return data


def solve(data, model, bulk, cancel, warm=None):
    t, y, _ = data["T2"]
    lo, hi = np.log([t[t > 0][0] / 10, t[-1] * 10])
    mid = t[np.argmin(abs(y - 0.37))]
    mid = np.clip(mid or t[1], np.exp(lo), np.exp(hi))

    def second(x):
        c, s, w, d, g = x
        return (
            g * (w * decay(t, model, np.exp(c), s) + (1 - w) * np.exp(-t / np.exp(d)))
            - y
        )

    starts = [
        [np.log(mid * f), s, w, np.log(mid * h), 1]
        for f, w, h in [(0.6, 0.75, 5), (1, 0.5, 2), (1.5, 0.8, 0.2)]
        for s in ((0.5, 1.3) if model == "A" else (0.8, 4))
    ]
    if warm is not None:
        starts = [warm[0]]
    fit2 = fit_stage(
        second,
        starts,
        [lo, 0.08, 0.001, lo, 0.1],
        [hi, 2.5 if model == "A" else 60, 0.999, hi, 10],
        cancel,
    )
    c, s, w, d, g = fit2.x
    center, delta = np.exp(c), np.exp(d)
    r2 = fit2.fun.copy()
    t, y, _ = data["T1"]

    def unpack(x):
        epsilon, ratio, gain = x[:3]
        K = x[3] / center if bulk is None else 1 / bulk[0] - epsilon / bulk[1]
        return epsilon, delta * ratio, gain, max(0.0, K)

    def first(x):
        eps, point, gain, K = unpack(x)
        # Push forward the T2 law through 1/T1 = K + epsilon/T2.
        recovery = w * np.exp(-K * t) * decay(eps * t, model, center, s) + (
            1 - w
        ) * np.exp(-t / point)
        return gain * (1 - 2 * recovery) - y

    starts = [[e, r, 1] for e, r in [(0.5, 1.2), (0.2, 3), (0.08, 10), (0.8, 2)]]
    low = [0.0001, 1, 0.1]
    high = [1.0, 1000, 10.0]
    if bulk is None:
        starts = [x + [0.01] for x in starts]
        low.append(0)
        high.append(10.0)
    else:
        high[0] = min(1.0, bulk[1] / bulk[0])
        if high[0] <= low[0]:
            raise ValueError("Bulk times incompatible with the fitted epsilon range")
    if warm is not None:
        starts = [warm[1]]
    fit1 = fit_stage(first, starts, low, high, cancel)
    eps, point, gain, K = unpack(fit1.x)
    p = dict(
        epsilon=eps,
        K_per_ms=K,
        surface_ratio_limit=1 / eps,
        distributed_weight=w,
        T1_point_ms=point,
        T2_point_ms=delta,
        center_ms=center,
        shape=s,
        T1_gain=gain * data["T1"][2],
        T2_gain=g * data["T2"][2],
    )
    return p, dict(T1=fit1.fun, T2=r2), (fit2.x, fit1.x), [fit1, fit2]


def trace(model, p):
    c, s, w = p["center_ms"], p["shape"], p["distributed_weight"]
    law = lognorm(s, scale=c) if model == "A" else invgamma(s, scale=c * s)
    edges = np.geomspace(*law.ppf([1e-5, 1 - 1e-5]), 401)
    x = np.sqrt(edges[:-1] * edges[1:])
    eps, K = p["epsilon"], p["K_per_ms"]
    y = x / (eps + K * x)
    # Eq. 11: density per unit arc length in linear time coordinates.
    density = w * law.pdf(x) / np.hypot(1, eps / (eps + K * x) ** 2)
    mass = w * np.diff(law.cdf(edges))
    return dict(T2_ms=x, T1_ms=y, density_per_ms=density, bin_mass=mass)


def fit(
    signals,
    model="A",
    bulk=None,
    repeats=0,
    cancel=lambda: False,
    progress=lambda n: None,
):
    if model not in ("A", "B"):
        raise ValueError("Choose model A or B")
    if bulk is not None and (
        len(bulk) != 2 or not np.isfinite(bulk).all() or not bulk[0] >= bulk[1] > 0
    ):
        raise ValueError("Use bulk times T1 ≥ T2 > 0 in ms.")
    data = prepare(signals)
    p, res, warm, stages = solve(data, model, bulk, cancel)
    curve = trace(model, p)
    notes = []
    if any(np.any(stage.active_mask) for stage in stages):
        notes.append("Parameter at bound")
    if any(np.linalg.cond(stage.jac) > 1e6 for stage in stages):
        notes.append("Weakly identified fit")
    if np.sum(curve["bin_mass"][curve["T1_ms"] < curve["T2_ms"]]) > 0.001:
        notes.append("Trace includes T1 < T2")
    channels = {}
    for k, (t, y, scale) in data.items():
        channels[k] = dict(
            time_ms=t,
            real=y * scale,
            fitted=(y + res[k]) * scale,
            residual=-res[k] * scale,
        )
        p[k + "_relative_residual"] = np.linalg.norm(res[k]) / np.linalg.norm(y)
    if model == "A":
        p.update(mu_ln_ms=np.log(p["center_ms"]), sigma=p["shape"])
    else:
        p.update(alpha=p["shape"], beta_ms=p["shape"] * p["center_ms"])
    rng = np.random.default_rng(42)
    samples = []
    for i in range(repeats):
        if cancel():
            raise InterruptedError("Fit cancelled")
        sim = {
            k: (t, y + res[k] + rng.normal(0, np.std(res[k], ddof=1), len(y)), scale)
            for k, (t, y, scale) in data.items()
        }
        try:
            draw = solve(sim, model, bulk, cancel, warm)[0]
            samples.append(
                [draw[k] for k in ("epsilon", "K_per_ms", "surface_ratio_limit")]
            )
        except ValueError:
            pass
        progress(i + 1)
    intervals = {}
    if repeats and len(samples) >= max(20, 0.9 * repeats):
        intervals = dict(
            zip(
                ("epsilon", "K_per_ms", "surface_ratio_limit"),
                np.percentile(samples, [2.5, 97.5], axis=0).T.tolist(),
            )
        )
    elif repeats:
        notes.append("Insufficient converged noise refits")
    meta = dict(
        model=model,
        parameters={k: float(v) for k, v in p.items()},
        bulk_ms=bulk,
        warnings=notes,
        noise_refits_requested=repeats,
        noise_refits_successful=len(samples),
        noise_percentiles_95=intervals,
        seed=42,
        reference=CITATION,
        interpretation="Pseudo-2D dominant trace, not a measured joint distribution. "
        "Distributed bins cover central 99.998%. Point mass is separate.",
        point_mass=float(1 - p["distributed_weight"]),
    )
    return meta, curve, channels


def export_fit(folder, result, sources):
    meta, curve, channels = result
    for name, columns in {"trace": curve, **channels}.items():
        with (Path(folder) / f"P2DRM_{name}.csv").open(
            "w", newline="", encoding="utf-8-sig"
        ) as f:
            writer = csv.writer(f)
            writer.writerow(columns)
            writer.writerows(zip(*columns.values()))
    (Path(folder) / "P2DRM_fit.json").write_text(
        json.dumps(
            dict(meta, sources=sources), indent=2, ensure_ascii=False, allow_nan=False
        ),
        encoding="utf8",
    )
