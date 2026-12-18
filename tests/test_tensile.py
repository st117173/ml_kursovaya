from collections import Counter
from copy import deepcopy

import numpy as np
import pytest

from tensile.analysis import bootstrap, read
from tensile.data import CUTS, OUT, load_data, observe
from tensile.laws import HS, LAWS, VARIANTS, Fit, fit, project, shape
from tensile.models import MODELS, N, folds, forecast, prepare


@pytest.fixture(scope="module")
def data():
    return load_data()


def test_audit(data):
    curves, rows = data
    assert Counter(r["status"] for r in rows) == {
        "paired": 380,
        "early": 23,
        "gap": 1,
        "peak_by_2": 6,
        "duplicate": 13,
    }
    assert len({c.name for c in curves}) == 403
    assert len({c.source for c in curves}) == 11
    assert curves[0].stress.max() == pytest.approx(594.49, abs=0.1)


def test_observation_stops_before_reversal():
    e = np.array([0, 0.01, 0.009, 0.02, 0.023, 0.016])
    x, y = observe(e, np.arange(6), 2)
    np.testing.assert_allclose(x, [0, 0.01, 0.02])
    np.testing.assert_array_equal(y, [0, 1, 3])


@pytest.mark.parametrize("law", LAWS)
def test_engineering_round_trip(law):
    p = np.linspace(0.003, 0.15, 90)
    params = (
        (0, 800, 0.01, 0.22) if law == "Swift" else (280, 350, 0.45, 1 if law == "Voce" else 0.75)
    )
    a, b, k, n = params
    s = a + b * shape(law, p, k, n)
    e = np.expm1(p + s / 200000)
    reg = Fit(law, 200000, params, 0, 0)
    np.testing.assert_allclose(reg.predict(e), s / (1 + e), rtol=1e-8)
    fitted = fit(law, e, s / (1 + e))
    assert fitted.params and fitted.error < 2.0


def test_fallback():
    m = fit("Swift", np.array([0, 0.001]), np.array([0.0, 200.0]))
    assert not m.params
    np.testing.assert_allclose(m.predict(np.array([0.04, 0.1])), 200)


def test_groups_and_hidden_tail(data):
    curves, _ = data
    batch, _ = prepare(curves, 2)
    seen = []
    for i, j in folds(batch):
        assert not set(batch.groups[i]) & set(batch.groups[j])
        assert batch.paired[i].all()
        seen.extend(j)
    assert sorted(seen) == list(range(len(curves)))
    train, test = next(folds(batch))
    changed = deepcopy(batch)
    changed.truth[test] = -1e8
    for law in ("Last", "Swift"):
        args = (train[:24], test[:1], law, "KRR", (0.04, 0.02))
        np.testing.assert_array_equal(forecast(batch, *args), forecast(changed, *args))


def test_future_cannot_change_law_or_features(data):
    c = data[0][0]
    altered = deepcopy(c)
    altered.stress[altered.strain > 0.02] *= 3
    a, _ = prepare([c, altered], 2)
    np.testing.assert_equal(a.features[0], a.features[1])
    for y in a.physics.values():
        np.testing.assert_equal(y[0], y[1])
    assert not np.array_equal(a.truth[0], a.truth[1])


def test_group_bootstrap():
    np.testing.assert_equal(bootstrap(np.full(5, 4.0), ["a", "b", "b", "b", "b"]), [4, 4])


def test_saved_forecasts():
    rows = read("scores.csv")
    assert len(rows) == (380 * 4 + 23) * (len(MODELS) + len(VARIANTS))
    for cut in CUTS:
        with np.load(OUT / f"forecast_{cut}.npz") as f:
            assert np.all(f["strain"] > cut / 100)
            for model in (*MODELS, *VARIANTS):
                subset = [r for r in rows if r["model"] == model and int(r["cut"]) == cut]
                np.testing.assert_array_equal(f["names"], [r["sample"] for r in subset])
                assert f[model].shape == (len(subset), N)
                errors = np.abs(f[model] - f["stress"]).mean(axis=1)
                np.testing.assert_allclose(errors, [float(r["mae"]) for r in subset])


def test_paired_results():
    summary = read("summary.csv")
    for r in read("paired.csv"):
        mae = {
            s["cut"]: float(s["common"])
            for s in summary
            if s["subset"] == "main" and s["model"] == r["model"]
        }
        assert float(r["delta"]) == pytest.approx(mae[r["start"]] - mae[r["end"]])
        assert float(r["low"]) <= float(r["delta"]) <= float(r["high"])


def test_common_grid():
    scores = read("scores.csv")
    baseline = np.load(OUT / "forecast_5.npz")
    for cut in CUTS:
        with np.load(OUT / f"forecast_{cut}.npz") as f:
            keep = np.isin(f["names"], baseline["names"])
            np.testing.assert_array_equal(f["names"][keep], baseline["names"])
            np.testing.assert_allclose(f["common_strain"][keep], baseline["strain"])
            np.testing.assert_allclose(f["common_stress"][keep], baseline["stress"])
            for m in (*MODELS, *VARIANTS):
                rows = [
                    r
                    for r in scores
                    if r["model"] == m and int(r["cut"]) == cut and r["paired"] == "True"
                ]
                err = np.abs(f["common_" + m][keep] - baseline["stress"]).mean(axis=1)
                np.testing.assert_allclose(err, [float(r["common"]) for r in rows])
    baseline.close()


def test_project_boundary():
    z = np.array([0.25, 0.5, 0.75])
    y = np.array([1.0, 4.0, 7.0])
    _, a, b, _ = project(z, y, 20)
    assert a == 0
    assert b == pytest.approx(z @ y / (z @ z))
    _, a, b, _ = project(z, y, 2)
    assert b == 2
    assert a == pytest.approx((y - b * z).mean())
    assert project(z, y, 2, swift=True)[2] == 2


def test_nesting_and_training(data):
    fits = {(r["sample"], r["cut"], r["law"]): r for r in read("parameters.csv")}
    for (sample, cut, law), r in fits.items():
        assert r["fallback"] == "False"
        assert float(r["a"]) >= 0
        assert 0 <= float(r["b"]) <= VARIANTS.get(law, (None, 5000 if law == "Swift" else 3000))[1]
        if law in ("HS-wide", "HS-n1"):
            assert float(r["fit_rmse"]) <= float(fits[sample, cut, "Voce"]["fit_rmse"]) + 1e-8
    c = data[0][0]
    e, s = observe(c.strain, c.stress, 2)
    for nmax, cap in VARIANTS.values():
        assert fit(HS, e, s, nmax, cap).error <= fit("Voce", e, s, cap=cap).error + 1e-8


def test_selection_and_hs_forecast(data):
    choices = read("tuning.csv")
    by_name = {c.name: c.source for c in data[0]}
    for cut in CUTS:
        with np.load(OUT / f"forecast_{cut}.npz") as f:
            sources = np.array([by_name[name] for name in f["names"]])
            for source in np.unique(sources):
                rows = [r for r in choices if int(r["cut"]) == cut and r["source"] == source]
                assert len(rows) == 44
                for model in MODELS[3:]:
                    options = [r for r in rows if r["model"] == model]
                    (winner,) = [r for r in options if r["chosen"] == "True"]
                    assert winner == min(options, key=lambda r: float(r["inner_mae"]))
                    if model == HS:
                        test = sources == source
                        np.testing.assert_array_equal(f[HS][test], f[winner["base"]][test])
                        train = (~test) & (f["strain"][:, -1] > 0.05)
                        for key, r in zip(VARIANTS, options, strict=True):
                            mae = np.abs(f[key][train] - f["stress"][train]).mean()
                            assert float(r["inner_mae"]) == pytest.approx(mae)


def test_experiments():
    population = read("population.csv")
    for cut, count in zip(CUTS, [403, 388, 383, 380], strict=True):
        with np.load(OUT / f"sensitivity_{cut}.npz") as f:
            assert len(f["names"]) == count
            for r in population:
                if int(r["cut"]) != cut:
                    continue
                mask = f["strain"][:, -1] > (0.05 if r["testing"] == "paired" else 0)
                errors = np.abs(f[r["model"] + "_" + r["training"]] - f["stress"]).mean(axis=1)
                assert int(r["count"]) == mask.sum()
                assert int(r["hits"]) == (errors[mask] <= 0.05 * f["stress"][mask, -1]).sum()
                assert float(r["mae"]) == pytest.approx(errors[mask].mean())
