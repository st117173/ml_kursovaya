"""Два дополнительных опыта. Доля пути до пика и прогноз самого пика."""

import os
from ast import literal_eval
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

from .analysis import bootstrap, read
from .data import CUTS, OUT, load_data, observe, save
from .laws import Fit
from .models import CONFIG, TRAIN, N, design, features, folds, predict_delta, prepare

HORIZONS = (25, 30, 35)
SHARES = range(10, 41)
ABS_CUTS = (0.5, 1, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10, 12)
NET = ((24, 12), 0.1)


def profile(c, cut):
    e, s = observe(c.strain, c.stress, cut)
    return np.r_[features(e, s, cut), cut / 100], s[-1], e[-1]


def fraction_design(curves, requested, training, estimated=None):
    X, Y, ids, actual = [], [], [], []
    for i, c in enumerate(curves):
        for value in requested:
            cut = value if training else value * c.end
            if estimated is not None:
                cut = stop_cut(value, estimated[c.name])
            if cut / 100 >= c.end:
                continue
            vec, last, observed = profile(c, cut)
            q = np.linspace(cut / 100, c.end, N + 1)[1:]
            if training:
                q = q[TRAIN]
            X.append(np.c_[np.tile(vec, (len(q), 1)), q])
            Y.append(c.truth(q) - last)
            ids.append(i)
            actual.append(observed / c.end * 100)
    return tuple(map(np.array, (X, Y, ids, actual)))


def predict_share(args):
    with threadpool_limits(1):
        xt, yt, xq = args
        return predict_delta(xt.reshape(-1, 13), yt, xq.reshape(-1, 13), "MLP", NET).reshape(
            xq.shape[:2]
        )


def stop_cut(share, peak_percent):
    """После 2% остановиться на доле оценённого пика, в пределах 2–5%."""
    return float(np.clip(share * peak_percent / 100, 2.0, 5.0))


def fractions(curves, pool):
    # Положение пика нужен только организатору ретроспективного теста. Обучение
    # использует лишь фиксированные абсолютные границы для каждой кривой.
    x, y, i, _ = fraction_design(curves, ABS_CUTS, True)
    estimated = {
        r["sample"]: float(r["predicted"])
        for r in read("peak_scores.csv")
        if r["cut"] == "2" and r["model"] == "PeakKRR"
    }
    trials = [fraction_design(curves, SHARES, False, est) for est in (None, estimated)]
    z, true, j, actual = [np.concatenate(values) for values in zip(*trials, strict=True)]
    g = np.array([c.source for c in curves])
    groups = np.unique(g)
    jobs = [(x[g[i] != s], y[g[i] != s], z[g[j] == s]) for s in groups]
    pred = np.empty_like(true)
    for s, values in zip(groups, pool.map(predict_share, jobs), strict=True):
        pred[g[j] == s] = values
    mae = np.abs(pred - true).mean(axis=1)
    rows = []
    for t, index in enumerate(j):
        c = curves[index]
        rows.append(
            {
                "sample": c.name,
                "source": c.source,
                "terminal": c.terminal,
                "mode": "actual" if t < len(trials[0][0]) else "estimated",
                "share": SHARES[t % len(SHARES)],
                "actual": actual[t],
                "cut": z[t, 0, -2] * 100,
                "mae": mae[t],
                "relative": 100 * mae[t] / c.stress[c.peak],
            }
        )
    save("fraction_scores.csv", rows)
    print("Доли кривой проверены", flush=True)


def locate(observed_e, observed_s, future_e, future_s):
    e = np.r_[observed_e, future_e]
    s = np.r_[observed_s, future_s]
    j = np.argmax(s)
    return e[j], s[j]


def direct_peak(x, end, train, test):
    """Настройка отдельной регрессии координаты максимума по ошибке удлинения."""
    groups = x.groups
    options = CONFIG["KRR"]
    scores = []
    for params in options:
        errors = []
        for a, b in GroupKFold(3).split(train, groups=groups[train]):
            i, j = train[a], train[b]
            y = predict_delta(x.features[i], end[i], x.features[j], "KRR", params)
            errors.extend(abs(y - end[j]))
        scores.append(np.mean(errors))
    best = options[np.argmin(scores)]
    return predict_delta(x.features[train], end[train], x.features[test], "KRR", best), best


def peak_run(cut):
    with threadpool_limits(1):
        curves = [c for c in load_data()[0] if c.end > 0.05]
        batch, _ = prepare(curves, cut, direct_only=True)
        end = np.array([c.end for c in curves])
        peaks = np.array([c.stress[c.peak] for c in curves])
        obs = [observe(c.strain, c.stress, cut) for c in curves]
        ids = np.arange(len(curves))
        grid = np.arange(cut * 20 + 1, max(HORIZONS) * 20 + 1) / 2000
        # Испытуемому образцу задаём одну и ту же сетку независимо от его конца.
        fits = {
            r["sample"]: r
            for r in read("parameters.csv")
            if r["law"] == "Swift" and int(r["cut"]) == cut
        }

        def swift(c):
            r = fits[c.name]
            return Fit("Swift", float(r["E"]), tuple(float(r[k]) for k in "abkn"), 0, 0)

        batch.physics["Swift"] = np.array(
            [swift(c).predict(q) for c, q in zip(curves, batch.query, strict=True)]
        )
        last = np.array([s[-1] for _, s in obs])
        base = {
            "Last": np.broadcast_to(last[:, None], (len(ids), len(grid))),
            "Swift": np.array([swift(c).predict(grid) for c in curves]),
        }
        params = {
            (r["source"], r["model"]): literal_eval(r["parameters"])
            for r in read("tuning.csv")
            if int(r["cut"]) == cut and r["chosen"] == "True"
        }
        methods = {"MLP": ("Last", "MLP"), "KRR": ("Last", "KRR"), "Swift+MLP": ("Swift", "MLP")}
        predictions = {name: np.zeros_like(base["Last"]) for name in methods}
        records = []
        with np.load(OUT / f"forecast_{cut}.npz") as f:
            paired = f["strain"][:, -1] > 0.05
            np.testing.assert_array_equal(f["names"][paired], [c.name for c in curves])
            archived = {name: f[name][paired] for name in methods}
        for train, test in folds(batch):
            source = batch.groups[test[0]]
            pos, best = direct_peak(batch, end, train, test)
            for name, (law, method) in methods.items():
                x, b = design(batch, train, law, TRAIN)
                query = np.column_stack(
                    [np.repeat(batch.features[test], len(grid), axis=0), np.tile(grid, len(test))]
                )
                if law == "Swift":
                    query = np.c_[query, (base[law][test] - last[test, None]).ravel()]
                original, old_base = design(batch, test, law, slice(0, N))
                # Контроль совпадения исходной модели. Эталонные запросы никак
                # не участвуют в поиске максимума или обучении.
                out = predict_delta(
                    x,
                    batch.truth[train][:, TRAIN] - b,
                    np.vstack([query, original]),
                    method,
                    params[source, name],
                )
                predictions[name][test] = base[law][test] + out[: len(query)].reshape(len(test), -1)
                np.testing.assert_allclose(
                    old_base + out[len(query) :].reshape(old_base.shape),
                    archived[name][test],
                    atol=1e-6,
                    rtol=0,
                )
            for index, i in enumerate(test):
                c = curves[i]
                e, s = obs[i]

                def log(name, horizon, ph, sh, config="", c=c, i=i, e=e):
                    records.append(
                        {
                            "sample": c.name,
                            "source": c.source,
                            "cut": cut,
                            "model": name,
                            "horizon": horizon,
                            "terminal": c.terminal,
                            "peak": end[i] * 100,
                            "predicted": ph * 100,
                            "abs_pp": abs(ph - end[i]) * 100,
                            "bias_pp": (ph - end[i]) * 100,
                            "stress": peaks[i],
                            "pred_stress": sh,
                            "abs_mpa": abs(sh - peaks[i]),
                            "at_upper": bool(np.isclose(ph, horizon / 100)),
                            "observed_peak": bool(ph <= cut / 100),
                            "nominal_share": cut / end[i],
                            "actual_share": 100 * e[-1] / end[i],
                            "config": config,
                        }
                    )

                log("Median", 30, np.median(end[train]), np.nan)
                location = np.clip(pos[index], cut / 100, 0.30)
                height = np.interp(location, grid, predictions["MLP"][i], left=last[i])
                log("PeakKRR", 30, location, height, str(best))
                for name, y in predictions.items():
                    for h in HORIZONS:
                        mask = grid <= h / 100
                        ph, sh = locate(e, s, grid[mask], y[i, mask])
                        log(name, h, ph, sh)
        np.savez_compressed(
            OUT / f"peak_grid_{cut}.npz", names=[c.name for c in curves], grid=grid, **predictions
        )
        print(f"Максимумы по {cut}% проверены", flush=True)
        return records


def run_extension():
    with ProcessPoolExecutor(max_workers=int(os.getenv("TENSILE_JOBS", "6"))) as pool:
        rows = [r for part in pool.map(peak_run, CUTS) for r in part]
        save("peak_scores.csv", rows)
        fractions([c for c in load_data()[0] if c.end > 0.05], pool)


def summarize_extension():
    """Доли и ошибки на целых отложенных источниках, равный вес образцов."""
    rows = read("peak_scores.csv")
    summary = []
    for cut in CUTS:
        part = [r for r in rows if int(r["cut"]) == cut]
        for name, horizon in dict.fromkeys((r["model"], r["horizon"]) for r in part):
            models = [r for r in part if r["model"] == name and r["horizon"] == horizon]
            for group, data in subsets(models):

                def values(k, data=data):
                    return np.array([float(r[k]) for r in data])

                err = values("abs_pp")
                lo, hi = bootstrap(err, [r["source"] for r in data])
                summary.append(
                    {
                        "cut": cut,
                        "model": name,
                        "horizon": horizon,
                        "subset": group,
                        "count": len(data),
                        "mae_pp": err.mean(),
                        "low": lo,
                        "high": hi,
                        "median_pp": np.median(err),
                        "p90_pp": np.percentile(err, 90),
                        "bias_pp": values("bias_pp").mean(),
                        "within2": int((err <= 2).sum()),
                        "height_mae": values("abs_mpa").mean(),
                        "upper": sum(r["at_upper"] == "True" for r in data),
                        "nominal_median": np.median(values("nominal_share")),
                        "q25": np.percentile(values("nominal_share"), 25),
                        "q75": np.percentile(values("nominal_share"), 75),
                        "actual_median": np.median(values("actual_share")),
                    }
                )
    save("peak_summary.csv", summary)
    more = []
    rows = read("fraction_scores.csv")
    for mode in ("actual", "estimated"):
        for share in SHARES:
            for group, data in subsets(
                [r for r in rows if r["mode"] == mode and int(r["share"]) == share]
            ):

                def vals(k, data=data):
                    return np.array([float(r[k]) for r in data])

                hits = vals("relative") <= 5
                low, high = bootstrap(100.0 * hits, [r["source"] for r in data])
                more.append(
                    {
                        "mode": mode,
                        "share": share,
                        "subset": group,
                        "count": len(data),
                        "hits": int(hits.sum()),
                        "rate": hits.mean() * 100,
                        "low": low,
                        "high": high,
                        "mae": vals("mae").mean(),
                        "median_cut": np.median(vals("cut")),
                        "mean_cut": vals("cut").mean(),
                        "median_share": np.median(vals("actual")),
                        "q25": np.percentile(vals("actual"), 25),
                        "q75": np.percentile(vals("actual"), 75),
                    }
                )
    save("fraction_summary.csv", more)


def subsets(rows):
    return [("main", rows), ("confirmed", [r for r in rows if r["terminal"] == "False"])]
