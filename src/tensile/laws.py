"""Законы упрочнения в истинных напряжениях. Деформации в долях единицы."""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize

LAWS = ("Voce", "Swift", "Hockett-Sherby")


@dataclass
class Fit:
    law: str
    E: float
    params: tuple
    last: float
    error: float

    def predict(self, e):
        if not self.params:
            return np.full_like(e, self.last)
        a, b, k, n = self.params
        # Решаем p + sigma(p)/E = ln(1+e) по монотонному закону.
        total = np.log1p(e)
        lo, hi = np.zeros_like(total), total.copy()
        for _ in range(32):
            p = (lo + hi) / 2
            s = a + b * shape(self.law, p, k, n)
            lower = p + s / self.E < total
            lo, hi = np.where(lower, p, lo), np.where(lower, hi, p)
        return np.minimum(s, self.E * total) / (1 + e)


def shape(law, p, k, n):
    if law == "Swift":
        return (p + k) ** n
    return -np.expm1(-k * (p / 0.02) ** n)


def modulus(e, s):
    mask = (e >= 0.00015) & (e <= 0.001)
    x, y = e[mask], s[mask]
    if len(x) >= 3:
        value = x @ y / (x @ x)
        if 150000 <= value <= 250000:
            return value
    return 200000.0


HS = "Hockett-Sherby"
VARIANTS = {"HS-wide": (2, 3000), "HS-n1": (1, 3000), "HS-500": (2, 500), "HS-200": (2, 200)}


def project(z, y, cap, swift=False):
    # Точное решение линейной части с учётом обеих границ.
    origin = np.clip((z @ y) / (z * z).sum(axis=-1), 0, cap)
    if swift:
        b = origin
        a = np.zeros_like(b)
    else:
        mean = z.mean(axis=-1)
        w = z - mean[..., None]
        b = np.clip((w @ (y - y.mean())) / np.maximum((w * w).sum(axis=-1), 1e-25), 0, cap)
        boundary = b * mean > y.mean()
        b = np.where(boundary, origin, b)
        a = np.where(boundary, 0, y.mean() - b * mean)
    res = a[..., None] + b[..., None] * z - y
    return np.mean(res**2, axis=-1), a, b, res


def fit(law, e, s, nmax=2, cap=3000, voce=None):
    E = modulus(e, s)
    stress = s * (1 + e)
    plastic = np.log1p(e) - stress / E
    mask = (plastic >= 0.002) & (stress > 0)
    fallback = Fit(law, E, (), s[-1], np.nan)
    if mask.sum() < 5 or np.ptp(plastic[mask]) < 0.001:
        return fallback
    order = np.argsort(plastic[mask])
    x, y = plastic[mask][order], stress[mask][order]
    p = np.linspace(x[0], x[-1], 40)
    y = np.interp(p, x, y)

    swift = law == "Swift"
    if swift:
        cap = 5000
    bounds = np.log(
        [(1e-5, 0.1), (0.005, 0.7)]
        if swift
        else [(0.005, 20), (1, 1) if law == "Voce" else (0.15, nmax)]
    )
    axes = [
        np.unique(np.linspace(*bound, num)) for bound, num in zip(bounds, (39, 27), strict=True)
    ]
    if law == HS:
        axes[1] = np.unique(np.r_[axes[1], 0.0])
        if voce is None:
            voce = fit("Voce", e, s, cap=cap)
    grid = np.stack(np.meshgrid(*axes)).reshape(2, -1)
    z = shape(law, p, *np.exp(grid[:, :, None]))
    losses = project(z, y, cap, swift)[0]
    starts = [grid[:, losses.argmin()]]
    best = fallback
    if law == HS:
        starts.append(np.log(voce.params[2:]))
        best = Fit(law, E, voce.params, s[-1], voce.error)

    def objective(v, details=False):
        k, n = np.exp(v)
        z = shape(law, p, k, n)
        loss, a, b, res = project(z, y, cap, swift)
        if details:
            return Fit(law, E, (float(a), float(b), k, n), s[-1], np.sqrt(loss))
        if swift:
            grad = z * n * np.array([k / (p + k), np.log(p + k)])
        else:
            t = k * (p / 0.02) ** n
            grad = t * np.exp(-t) * np.array([np.ones_like(p), n * np.log(p / 0.02)])
        return loss, (2 * b / len(p)) * (grad @ res)

    for start in starts:
        local = minimize(
            objective,
            start,
            jac=True,
            method="L-BFGS-B",
            bounds=bounds,
            options={"ftol": 1e-12, "gtol": 1e-9, "maxiter": 120},
        )
        for v in (start, local.x):
            trial = objective(v, True)
            if np.isfinite(trial.error) and (not best.params or trial.error < best.error):
                best = trial
    return best
