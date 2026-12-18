"""Независимый пересчёт по коэффициентам из CSV, без вызовов основной модели."""

import csv
from pathlib import Path

import numpy as np

RESULTS = Path(__file__).resolve().parents[1] / "results"


def newton(grid, parameters, swift):
    E, a, b, k, n = parameters.T[:, :, None]
    total = np.log1p(grid)
    p = total.copy()
    for _ in range(20):
        if swift:
            val = b * (k + p) ** n
            slope = n * val / (k + p)
        else:
            z = k * (p / 0.02) ** n
            val = a + b * (1 - np.exp(-z))
            slope = b * np.exp(-z) * z * n / p
        delta = (p + val / E - total) / (1 + slope / E)
        if np.max(np.abs(delta)) < 1e-14:
            break
        p = np.maximum(p / 2, p - delta)
    assert np.max(np.abs(p + val / E - total)) < 1e-11
    return val / (1 + grid)


def test_all_laws_newton():
    with (RESULTS / "parameters.csv").open(encoding="utf-8") as source:
        fits = list(csv.DictReader(source))
    assert len(fits) == 9258
    maximum = 0.0
    for cut in range(2, 6):
        with np.load(RESULTS / f"forecast_{cut}.npz") as f:
            grid = np.column_stack([f["strain"], f["common_strain"]])
            for law in ("Voce", "Swift", "HS-wide", "HS-n1", "HS-500", "HS-200"):
                rows = [r for r in fits if r["law"] == law and int(r["cut"]) == cut]
                np.testing.assert_array_equal(f["names"], [r["sample"] for r in rows])
                theta = np.array([[float(r[key]) for key in "Eabkn"] for r in rows])
                pred = newton(grid, theta, law == "Swift")
                saved = np.column_stack([f[law], f["common_" + law]])
                maximum = max(maximum, np.max(np.abs(pred - saved)))
    print(f"Максимальное расхождение {maximum:.5g} МПа")
    assert maximum < 1e-6
