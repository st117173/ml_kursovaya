"""Проверки независимого поиска пика и выбора доли измерений."""

from collections import defaultdict

import numpy as np
import pytest

from tensile.analysis import read
from tensile.data import CUTS, OUT, load_data, observe
from tensile.extension import HORIZONS, SHARES, direct_peak, locate, stop_cut
from tensile.models import folds, prepare


@pytest.fixture(scope="module")
def curves():
    return [c for c in load_data()[0] if c.end > 0.05]


def test_position_blind_to_test_peaks(curves):
    batch, _ = prepare(curves, 3, direct_only=True)
    train, test = next(folds(batch))
    ends = np.array([c.end for c in curves])
    forecast, params = direct_peak(batch, ends, train, test)
    ends[test] = 0.99
    batch.truth[test] = np.nan
    batch.query[test] = np.nan
    later, params2 = direct_peak(batch, ends, train, test)
    np.testing.assert_array_equal(later, forecast)
    assert params == params2
    assert locate([0.02], [410], [0.03, 0.04, 0.05], [406, 410, 387]) == (0.02, 410)


def test_peak_grid(curves):
    scores = {
        (r["sample"], int(r["cut"]), r["model"], int(r["horizon"])): r
        for r in read("peak_scores.csv")
    }
    assert len(scores) == 380 * 4 * 11
    for cut in CUTS:
        with np.load(OUT / f"peak_grid_{cut}.npz") as f:
            q = f["grid"]
            np.testing.assert_allclose(q, np.arange(20 * cut + 1, 701) / 2000)
            np.testing.assert_array_equal(f["names"], [c.name for c in curves])
            for name in ("KRR", "MLP", "Swift+MLP"):
                forecasts = f[name]
                for i, c in enumerate(curves):
                    x, s = observe(c.strain, c.stress, cut)
                    for h in HORIZONS:
                        row = scores[c.name, cut, name, h]
                        j = (h - cut) * 20
                        k = np.r_[s, forecasts[i, :j]].argmax()
                        peak = np.r_[x, q[:j]][k]
                        assert float(row["predicted"]) == pytest.approx(100 * peak)
                        assert float(row["abs_pp"]) == pytest.approx(100 * abs(c.end - peak))
                        assert float(row["actual_share"]) == pytest.approx(100 * x[-1] / c.end)


def test_fraction_thresholds(curves):
    c_by_name = {c.name: c for c in curves}
    direct = {
        r["sample"]: float(r["predicted"])
        for r in read("peak_scores.csv")
        if r["cut"] == "2" and r["model"] == "PeakKRR"
    }
    rates = defaultdict(list)
    for r in read("fraction_scores.csv"):
        key = r["sample"]
        c = c_by_name[key]
        q = int(r["share"])
        if r["mode"] == "actual":
            expected = q * c.end
        else:
            expected = max(2, min(5, q * direct[key] / 100))
        assert float(r["cut"]) == pytest.approx(expected)
        assert float(r["actual"]) <= expected / c.end + 1e-8
        rates[r["mode"], q].append(float(r["mae"]) <= 0.05 * c.stress[c.peak])
    assert len(rates) == 2 * len(SHARES)
    assert all(len(results) == 380 for results in rates.values())
    assert min(q for q in SHARES if sum(rates["actual", q]) >= 342) == 16
    assert sum(rates["actual", 16]) == 350
    assert sum(rates["estimated", 20]) == 361
    assert stop_cut(20, 8) == 2
    assert stop_cut(20, 15) == 3
    assert stop_cut(20, 29) == 5
